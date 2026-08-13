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

Shared channels (the ``#sister-lounge`` exemption)
--------------------------------------------------
One room deliberately answers with TWO personas. Exclusive ownership cannot
express that, so ``extra.shared_channels`` is the narrow escape hatch:
:meth:`ChannelOwnershipRegistry.claim_shared` admits several credentials to the
same channel. It stays an allowlist — only credentials that name the channel are
admitted, never all of them — and it takes explicit ids only, for the same
reason ``owned_channels`` does.

The two modes are mutually exclusive per channel, and mixing them is a
configuration error the registry resolves one way only: **exclusive wins**. A
channel named in one credential's ``owned_channels`` and another's
``shared_channels`` ends up bound to the exclusive owner alone, whichever
adapter was built first, and every step is logged at ERROR. That keeps the
mistake from ever widening who answers, which is the failure mode that matters
here; see :meth:`ChannelOwnershipRegistry._clear_conflicting_shared_grants`
for why the stricter "nobody gets it" reading was rejected.

Revocation is the only path that mutates a grant after it was handed out, and
it runs where every other claim runs — while adapters are being constructed at
gateway start-up (``GatewayRunner._start_one_profile_adapters``), never during
awaited ingress. Adapters keep reading their own frozen attribute.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import weakref
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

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


class _GrantRecord:
    """One credential's live grant, so a conflicted channel can be taken back.

    ``on_revoke`` is held weakly: the gateway discards and rebuilds adapters
    after a fatal websocket error, and a strong reference here would pin every
    dead adapter for the life of the process.
    """

    __slots__ = ("fingerprint", "shared", "channels", "_on_revoke")

    def __init__(
        self,
        fingerprint: str,
        shared: bool,
        channels: Set[str],
        on_revoke: Optional[Callable[[str], None]],
    ) -> None:
        self.fingerprint = fingerprint
        self.shared = shared
        self.channels = channels
        self._on_revoke: Any = None
        if on_revoke is None:
            return
        if hasattr(on_revoke, "__self__"):
            self._on_revoke = weakref.WeakMethod(on_revoke)
        else:
            self._on_revoke = lambda _cb=on_revoke: _cb

    def revoke(self, channel: str) -> bool:
        """Drop *channel* from this grant. False when the holder is gone."""
        self.channels.discard(channel)
        if self._on_revoke is None:
            return True
        callback = self._on_revoke()
        if callback is None:
            return False
        try:
            callback(channel)
        except Exception:  # pragma: no cover - defensive
            logger.debug("Channel grant revocation callback failed", exc_info=True)
        return True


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

    ``claim_shared`` is the deliberate exemption for a channel that answers
    with more than one persona. The two modes never mix on one channel: see
    :meth:`_clear_conflicting_shared_grants` for what happens when a config
    asks them to.
    """

    def __init__(self) -> None:
        self._owners: Dict[str, str] = {}
        # channel → fingerprints admitted by an explicit shared declaration.
        self._sharers: Dict[str, Set[str]] = {}
        self._grants: List[_GrantRecord] = []
        # Re-entrant: conflict handling runs inside a claim that already holds it.
        self._lock = threading.RLock()

    def claim(
        self,
        fingerprint: Optional[str],
        channels: Iterable[str],
        *,
        adapter_name: str = "discord",
        on_revoke: Optional[Callable[[str], None]] = None,
    ) -> frozenset:
        """Bind *channels* to *fingerprint* exclusively; return what was granted."""
        declared = self._strip_wildcard(channels, adapter_name, "owned_channels")
        if fingerprint is None:
            # No discoverable credential (never happens for a connectable
            # Discord adapter — connect() requires a bot token). Nothing can
            # be told apart, so grant the declaration unchanged rather than
            # silently binding unrelated adapters together.
            return declared
        granted = set()
        with self._lock:
            for channel in declared:
                self._clear_conflicting_shared_grants(channel, adapter_name)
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
            return self._record_grant(fingerprint, False, granted, on_revoke)

    def claim_shared(
        self,
        fingerprint: Optional[str],
        channels: Iterable[str],
        *,
        adapter_name: str = "discord",
        on_revoke: Optional[Callable[[str], None]] = None,
    ) -> frozenset:
        """Admit *fingerprint* to channels it shares with other credentials.

        Unlike :meth:`claim`, several credentials may hold the same channel —
        that is the whole point. It is still an allowlist: a credential that
        does not name the channel is not admitted by someone else naming it.
        """
        declared = self._strip_wildcard(channels, adapter_name, "shared_channels")
        if fingerprint is None:
            return declared
        granted = set()
        with self._lock:
            for channel in declared:
                owner = self._owners.get(channel)
                if owner is not None:
                    # An exclusive owner is already bound. Refuse rather than
                    # widen: see _refuse_shared_over_exclusive.
                    self._refuse_shared_over_exclusive(channel, adapter_name)
                    continue
                self._sharers.setdefault(channel, set()).add(fingerprint)
                granted.add(channel)
            return self._record_grant(fingerprint, True, granted, on_revoke)

    def _strip_wildcard(
        self, channels: Iterable[str], adapter_name: str, key: str
    ) -> frozenset:
        """Normalise a declaration, refusing a wildcard claim on either key."""
        declared = parse_channel_entries(list(channels))
        if WILDCARD in declared:
            # Refused, not honoured: a wildcard owner owns every channel every
            # other credential owns, which is the race this registry exists to
            # close. The remaining explicit ids are still granted, so a profile
            # written as ["*", <ids>] keeps the ids and loses only the wildcard.
            # A wildcard SHARE is refused for the same reason — it would admit
            # this credential to every sibling's channel, which is that race
            # with an extra step.
            logger.error(
                "[%s] Ignoring '%s' in platforms.discord.extra.%s: "
                "channel ownership is exclusive and cannot be claimed with a "
                "wildcard. List the channel ids this credential owns, or omit "
                "%s entirely to leave ownership unconfigured.",
                adapter_name,
                WILDCARD,
                key,
                key,
            )
            declared = frozenset(declared - {WILDCARD})
        return declared

    def _clear_conflicting_shared_grants(self, channel: str, adapter_name: str) -> None:
        """Take *channel* back from its shared holders for an exclusive owner.

        Reached when one credential declares a channel ``shared`` and another
        declares the same id ``owned``. That is a configuration mistake either
        way; the question is which way to fail. Exclusive wins, always:

        * It is the narrower outcome. At most one credential can answer in the
          channel afterwards, so the mistake can never produce the duplicate
          reply this module exists to prevent.
        * It is order-independent. Whether the sharer or the owner is built
          first, the channel ends up bound to the exclusive owner alone —
          answering identity never depends on profile start-up order.

        The rejected alternative was retiring the channel for everyone. It is
        marginally "more closed", but it takes a working channel dark over a
        one-line config typo somewhere else, which is a worse production
        failure than the one it prevents.
        """
        if not self._sharers.get(channel):
            return
        logger.error(
            "[%s] Discord channel %s is declared in "
            "platforms.discord.extra.shared_channels by one credential and in "
            "platforms.discord.extra.owned_channels by another. Exclusive "
            "ownership wins: revoking the shared grant so exactly one "
            "credential answers there. Remove one of the two declarations — "
            "a channel is either owned by one credential or shared by the "
            "credentials that name it, never both.",
            adapter_name,
            channel,
        )
        self._sharers.pop(channel, None)
        self._grants = [
            record for record in self._grants if record.revoke(channel)
        ]

    def _refuse_shared_over_exclusive(self, channel: str, adapter_name: str) -> None:
        """Refuse a shared declaration on an exclusively-owned channel.

        The mirror of :meth:`_clear_conflicting_shared_grants` for the opposite build
        order, and the same outcome: the exclusive owner keeps the channel and
        the credential that declared it shared stays silent there.
        """
        logger.error(
            "[%s] Refusing platforms.discord.extra.shared_channels claim on "
            "Discord channel %s: another credential already owns it "
            "exclusively via platforms.discord.extra.owned_channels. Remove "
            "the channel from that owned_channels list if it is meant to "
            "answer with more than one persona.",
            adapter_name,
            channel,
        )

    def _record_grant(
        self,
        fingerprint: str,
        shared: bool,
        granted: Set[str],
        on_revoke: Optional[Callable[[str], None]],
    ) -> frozenset:
        """Remember a grant so a later conflict can revoke it, then return it."""
        self._grants.append(_GrantRecord(fingerprint, shared, set(granted), on_revoke))
        return frozenset(granted)

    def owner_of(self, channel: str) -> Optional[str]:
        """Return the credential fingerprint bound to *channel*, if any."""
        with self._lock:
            return self._owners.get(str(channel))

    def sharers_of(self, channel: str) -> frozenset:
        """Return the fingerprints admitted to *channel* as a shared channel."""
        with self._lock:
            return frozenset(self._sharers.get(str(channel), ()))

    def reset(self) -> None:
        """Drop every binding. Test-support only."""
        with self._lock:
            self._owners.clear()
            self._sharers.clear()
            self._grants.clear()


# One registry per gateway process — adapters for every profile register here.
CHANNEL_OWNERSHIP = ChannelOwnershipRegistry()
