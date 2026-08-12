"""Per-adapter Discord channel policy and channel→credential ownership.

Why this module exists
----------------------
A multiplexing gateway runs several authenticated Discord bot credentials in
ONE process — one ``DiscordAdapter`` per profile, each with its own
``DISCORD_BOT_TOKEN``. The adapter historically read its channel admission
policy (``DISCORD_ALLOWED_CHANNELS`` / ``_IGNORED_CHANNELS`` /
``_FREE_RESPONSE_CHANNELS`` / ``_NO_THREAD_CHANNELS``) from ``os.environ``
during awaited ingress. ``os.environ`` is process-global, so every credential
resolved the SAME admission policy and all of them admitted the same message.
``gateway.profile_routes`` then picked the profile *brain*, but the ingress
adapter stayed the *reply identity* — producing mixed authors in one channel
and several credentials racing to react/claim/answer the same message.

Two mechanisms fix that, and they are deliberately separate:

``resolve_channel_policy``
    Snapshots channel policy from ``PlatformConfig.extra`` at adapter
    construction. A key present in ``extra`` is frozen per adapter and is
    never re-read from the environment again. A key absent from ``extra``
    keeps the legacy ``DISCORD_*`` env bridge, which is what adapters
    constructed without config extras (CLI helpers, older tests) still rely on.

``ChannelOwnershipRegistry``
    Binds each channel to exactly one authenticated credential. Adapters
    declare ``extra.owned_channels``; the registry grants a declaration only
    when no OTHER credential already owns that channel. The grant is resolved
    once, at construction, and handed back as a frozen set — so ingress never
    reads shared mutable state to decide ownership.

``owned_channels`` takes explicit channel ids ONLY. ``"*"`` is a legitimate
value for the admission keys above (``allowed_channels`` and friends), so it is
the obvious thing to copy into ``owned_channels`` — but "I own everything" is
the negation of exclusive ownership, and honouring it would hand every channel
back to every credential that wrote it. The registry therefore refuses a
wildcard ownership declaration and logs it; see :meth:`ChannelOwnershipRegistry.claim`.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from typing import Any, Dict, Iterable, Optional

logger = logging.getLogger(__name__)

WILDCARD = "*"

# Per-adapter ``PlatformConfig.extra`` key → legacy process-global env var.
# The env var is the fallback ONLY when the extra key is absent.
CHANNEL_POLICY_ENV: Dict[str, str] = {
    "allowed_channels": "DISCORD_ALLOWED_CHANNELS",
    "ignored_channels": "DISCORD_IGNORED_CHANNELS",
    "free_response_channels": "DISCORD_FREE_RESPONSE_CHANNELS",
    "no_thread_channels": "DISCORD_NO_THREAD_CHANNELS",
}


def parse_channel_entries(raw: Any) -> frozenset:
    """Normalise a channel list into a set of string keys.

    Accepts a list/tuple/set, a comma-separated string, or a bare scalar.
    YAML parses a single numeric channel id as ``int``, so scalars are
    coerced with ``str()`` before splitting. A lone ``"*"`` survives into the
    returned set so callers can short-circuit on wildcard membership.
    """
    if raw is None:
        return frozenset()
    if isinstance(raw, (list, tuple, set, frozenset)):
        return frozenset(
            str(item).strip() for item in raw if str(item).strip()
        )
    text = str(raw).strip()
    if not text:
        return frozenset()
    return frozenset(part.strip() for part in text.split(",") if part.strip())


def resolve_channel_policy(extra: Any) -> Dict[str, Optional[frozenset]]:
    """Snapshot per-adapter channel policy from ``PlatformConfig.extra``.

    Returns one entry per :data:`CHANNEL_POLICY_ENV` key. The value is a
    frozen set when the adapter configured that key, and ``None`` when it did
    not — ``None`` means "fall back to the legacy env bridge at read time".
    """
    if not isinstance(extra, dict):
        extra = {}
    snapshot: Dict[str, Optional[frozenset]] = {}
    for key in CHANNEL_POLICY_ENV:
        raw = extra.get(key)
        snapshot[key] = None if raw is None else parse_channel_entries(raw)
    return snapshot


def read_channel_policy(
    snapshot: Optional[Dict[str, Optional[frozenset]]], key: str
) -> frozenset:
    """Read one channel-policy list, preferring the construction snapshot.

    The env read below is the legacy bridge and is reached only when this
    adapter was constructed without that key in ``PlatformConfig.extra``.
    """
    if snapshot is not None:
        configured = snapshot.get(key)
        if configured is not None:
            return configured
    return parse_channel_entries(os.getenv(CHANNEL_POLICY_ENV[key], ""))


def credential_fingerprint(token: Any) -> Optional[str]:
    """Return a stable, log-safe fingerprint of a bot credential.

    Mirrors ``GatewayRunner._adapter_credential_fingerprint``: a salted hash,
    never the credential itself, used only to tell two credentials apart.
    """
    if not isinstance(token, str) or not token.strip():
        return None
    digest = hashlib.sha256(f"hermes-credential:{token.strip()}".encode("utf-8"))
    return digest.hexdigest()[:16]


class ChannelOwnershipRegistry:
    """Process-wide channel→credential binding, resolved at construction.

    ``claim`` is called once per adapter, while adapters are being built. It
    returns the subset of the declaration this credential is allowed to own;
    a channel already bound to a DIFFERENT credential is refused and logged.
    Re-claiming with the same fingerprint is idempotent, so the gateway's
    rebuild-on-fatal-error path (a fresh adapter for the same bot token) keeps
    its channels instead of losing them to its own dead predecessor.

    A ``"*"`` entry is refused outright: ownership is exclusive, so there is no
    coherent grant for "every channel", and accepting one would silently
    re-open the identity race for every channel another credential owns.
    """

    def __init__(self) -> None:
        self._owners: Dict[str, str] = {}
        self._lock = threading.Lock()

    def claim(
        self,
        fingerprint: Optional[str],
        channels: Iterable[str],
        *,
        adapter_name: str = "discord",
    ) -> frozenset:
        """Bind *channels* to *fingerprint*; return the channels granted."""
        declared = parse_channel_entries(list(channels))
        if WILDCARD in declared:
            # Refused, not honoured: a wildcard owner owns every channel every
            # other credential owns, which is the race this registry exists to
            # close. The remaining explicit ids are still granted, so a profile
            # written as ["*", <ids>] keeps the ids and loses only the wildcard.
            logger.error(
                "[%s] Ignoring '%s' in platforms.discord.extra.owned_channels: "
                "channel ownership is exclusive and cannot be claimed with a "
                "wildcard. List the channel ids this credential owns, or omit "
                "owned_channels entirely to leave ownership unconfigured.",
                adapter_name,
                WILDCARD,
            )
            declared = frozenset(declared - {WILDCARD})
        if fingerprint is None:
            # No discoverable credential (never happens for a connectable
            # Discord adapter — connect() requires a bot token). Nothing can
            # be told apart, so grant the declaration unchanged rather than
            # silently binding unrelated adapters together.
            return declared
        granted = set()
        with self._lock:
            for channel in declared:
                owner = self._owners.get(channel)
                if owner is None or owner == fingerprint:
                    self._owners[channel] = fingerprint
                    granted.add(channel)
                    continue
                logger.error(
                    "[%s] Discord channel %s is already owned by another "
                    "authenticated credential — refusing the duplicate claim. "
                    "A channel must map to exactly one bot credential; fix "
                    "platforms.discord.extra.owned_channels so the profiles "
                    "partition cleanly.",
                    adapter_name,
                    channel,
                )
        return frozenset(granted)

    def owner_of(self, channel: str) -> Optional[str]:
        """Return the credential fingerprint bound to *channel*, if any."""
        with self._lock:
            return self._owners.get(str(channel))

    def reset(self) -> None:
        """Drop every binding. Test-support only."""
        with self._lock:
            self._owners.clear()


# One registry per gateway process — adapters for every profile register here.
CHANNEL_OWNERSHIP = ChannelOwnershipRegistry()
