"""Brunel's independent counterexamples against f024ec2a (ELS-1121).

Written without reusing the author's fixtures, because the point is to escape
the config shape those fixtures can express: `build_adapter` always emits an
`owned_channels` key, so a profile that declares ONLY `shared_channels` is
unreachable through it. `raw_adapter` below builds from an exact extra dict.

Drop into `tests/gateway/` on the frozen tree and run:

    HERMES_HOME=$(mktemp -d) PYTHONPATH=. python -m pytest \
        tests/gateway/test_zz_brunel_review.py -q

Against f024ec2a: 8 pass, 4 fail. The four failures are all one defect — the
missed-message backfill scan scope on a shared-only profile (CE-1a..1d). The
eight that pass are blast radius, wildcard refusal in four shapes, the
allowlist property, per-credential dedupe and conflict resolution in four
build orders; they are the regression net for whatever fixes CE-1.

Kept verbatim (this docstring aside) and committed as the reviewer wrote it,
so it stays an independent net rather than something the author's fixtures can
drift into agreement with. All 12 pass on this tree; ``_discord_exclusive_channels``
now separates "ownership unconfigured" from "owns nothing exclusively", and
``evidence/mutation_check.sh`` M18/M18b prove that separation is load-bearing.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig

import plugins.platforms.discord.adapter as discord_platform
from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.discord.channel_policy import (
    CHANNEL_OWNERSHIP,
    credential_fingerprint,
)

discord = discord_platform.discord

LOUNGE = "800000000000000010"
PLANNER = "800000000000000013"
NYXIA_OWN = "800000000000000011"
LILITH_OWN = "800000000000000012"


class FakeDMChannel:
    def __init__(self, channel_id: int = 1, name: str = "dm"):
        self.id = channel_id
        self.name = name


def _empty_history(*_a, **_k):
    async def _iter():
        return
        yield
    return _iter()


class FakeTextChannel:
    def __init__(self, channel_id, name="general"):
        self.id = int(channel_id)
        self.name = name
        self.guild = SimpleNamespace(name="ELSOLVE", id=1)
        self.topic = None
        self.parent_id = None
        self.send = AsyncMock(return_value=SimpleNamespace(id=1))
        self.history = _empty_history


class FakeThread:
    def __init__(self, thread_id, parent):
        self.id = int(thread_id)
        self.name = "task"
        self.parent = parent
        self.parent_id = parent.id
        self.guild = parent.guild
        self.topic = None
        self.send = AsyncMock(return_value=SimpleNamespace(id=2))
        self.history = _empty_history


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    CHANNEL_OWNERSHIP.reset()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(discord_platform.discord, "DMChannel", FakeDMChannel, raising=False)
    monkeypatch.setattr(discord_platform.discord, "Thread", FakeThread, raising=False)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    for var in (
        "DISCORD_ALLOWED_CHANNELS",
        "DISCORD_FREE_RESPONSE_CHANNELS",
        "DISCORD_IGNORED_CHANNELS",
        "DISCORD_NO_THREAD_CHANNELS",
        "DISCORD_REQUIRE_MENTION",
        "DISCORD_AUTO_THREAD",
        "DISCORD_ALLOW_BOTS",
        "DISCORD_ALLOW_ALL_USERS",
        "GATEWAY_ALLOW_ALL_USERS",
        "DISCORD_MISSED_MESSAGE_BACKFILL",
        "DISCORD_MISSED_MESSAGE_BACKFILL_CHANNELS",
    ):
        monkeypatch.delenv(var, raising=False)
    yield
    CHANNEL_OWNERSHIP.reset()


def raw_adapter(profile, extra, bot_id=3000):
    """An adapter built from EXACTLY the extra dict given — no helper defaults."""
    adapter = DiscordAdapter(
        PlatformConfig(enabled=True, token=f"token-{profile}", extra=dict(extra))
    )
    adapter._client = SimpleNamespace(
        user=SimpleNamespace(id=bot_id, name=profile), guilds=[]
    )
    adapter._allowed_user_ids = {"42"}
    adapter._auto_create_thread = AsyncMock(
        side_effect=lambda message: FakeThread(700000 + bot_id, message.channel)
    )
    adapter.handle_message = AsyncMock()
    adapter._text_batch_delay_seconds = 0
    adapter.profile_label = profile
    return adapter


def make_message(channel, content, mentions=(), msg_id=5001):
    return SimpleNamespace(
        id=msg_id,
        content=content,
        mentions=list(mentions),
        attachments=[],
        reference=None,
        created_at=datetime.now(timezone.utc),
        channel=channel,
        author=SimpleNamespace(id=42, name="adrian", display_name="Adrian", bot=False),
        guild=getattr(channel, "guild", None),
        type=discord.MessageType.default,
        message_snapshots=[],
    )


async def dispatched_by(fleet, message):
    reached = []
    for adapter in fleet:
        admitted, role_authorized = adapter._discord_message_admission(message, claim=True)
        if admitted and await adapter._handle_message(message, role_authorized=role_authorized):
            reached.append(adapter.profile_label)
    return reached


# ─────────────────────────────────────────────────────────────────────────
# CE-1: a profile that declares ONLY shared_channels (no owned_channels key)
# ─────────────────────────────────────────────────────────────────────────


def test_ce1_shared_only_profile_backfill_scope_is_ungated():
    """Author's decision #1: 'no credential ever scans a shared room'.

    Two sisters that declare shared_channels but no owned_channels key.
    """
    nyxia = raw_adapter("nyxia", {
        "allowed_channels": [LOUNGE],
        "free_response_channels": [LOUNGE],
        "shared_channels": [LOUNGE],
        "missed_message_backfill": {"enabled": True},
    }, bot_id=3001)
    lilith = raw_adapter("lilith", {
        "allowed_channels": [LOUNGE],
        "free_response_channels": [LOUNGE],
        "shared_channels": [LOUNGE],
        "missed_message_backfill": {"enabled": True},
    }, bot_id=3002)

    # Both are correctly gated at ingress...
    assert nyxia._discord_channel_is_owned({LOUNGE}) is True
    assert lilith._discord_channel_is_owned({LOUNGE}) is True
    assert nyxia._discord_channel_is_owned({PLANNER}) is False

    # ...but what does each one scan for missed messages?
    print("nyxia backfill scope :", nyxia._missed_message_backfill_channels())
    print("lilith backfill scope:", lilith._missed_message_backfill_channels())
    assert LOUNGE not in nyxia._missed_message_backfill_channels()
    assert LOUNGE not in lilith._missed_message_backfill_channels()


def test_ce1b_shared_only_profile_wildcard_backfill_scope():
    nyxia = raw_adapter("nyxia", {
        "allowed_channels": [LOUNGE],
        "shared_channels": [LOUNGE],
        "missed_message_backfill": {"enabled": True, "channels": "*"},
    }, bot_id=3001)
    print("wildcard scope:", nyxia._missed_message_backfill_channels())
    assert nyxia._missed_message_backfill_channels() == set()


def test_ce1c_shared_only_profile_cannot_scan_another_credentials_channel():
    """A shared-only profile with a stale allowed_channels entry."""
    main = raw_adapter("main", {
        "allowed_channels": [PLANNER],
        "owned_channels": [PLANNER],
    }, bot_id=3000)
    guest = raw_adapter("guest", {
        # stale global-era allowlist still naming the planner
        "allowed_channels": [LOUNGE, PLANNER],
        "shared_channels": [LOUNGE],
        "missed_message_backfill": {"enabled": True},
    }, bot_id=3003)
    assert main is not None
    scope = guest._missed_message_backfill_channels()
    print("guest backfill scope:", scope)
    assert PLANNER not in scope, "shared-only profile scans another credential's channel"


@pytest.mark.asyncio
async def test_ce1d_shared_only_backfill_double_dispatch_end_to_end():
    """The end-to-end consequence: both sisters claim the same missed message."""
    fleet = [
        raw_adapter("nyxia", {
            "allowed_channels": [LOUNGE],
            "free_response_channels": [LOUNGE],
            "shared_channels": [LOUNGE],
            "missed_message_backfill": {"enabled": True},
        }, bot_id=3001),
        raw_adapter("lilith", {
            "allowed_channels": [LOUNGE],
            "free_response_channels": [LOUNGE],
            "shared_channels": [LOUNGE],
            "missed_message_backfill": {"enabled": True},
        }, bot_id=3002),
    ]
    scopes = {a.profile_label: a._missed_message_backfill_channels() for a in fleet}
    print("scopes:", scopes)
    scanners = [label for label, scope in scopes.items() if LOUNGE in scope]
    assert scanners == [], f"{scanners} both scan the shared room and replay its backlog"


# ─────────────────────────────────────────────────────────────────────────
# CE-2: blast radius — the Ellis planner under hostile sibling config
# ─────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ce2_planner_survives_sharer_rebuilt_after_owner():
    """Gateway rebuilds the sibling adapter after a fatal websocket error."""
    rogue1 = raw_adapter("nyxia", {
        "allowed_channels": [PLANNER], "free_response_channels": [PLANNER],
        "shared_channels": [PLANNER],
    }, bot_id=3001)
    main = raw_adapter("main", {
        "allowed_channels": [PLANNER], "free_response_channels": [PLANNER],
        "owned_channels": [PLANNER],
    }, bot_id=3000)
    rogue2 = raw_adapter("nyxia", {  # same token, rebuilt
        "allowed_channels": [PLANNER], "free_response_channels": [PLANNER],
        "shared_channels": [PLANNER],
    }, bot_id=3001)

    assert rogue1._shared_channels == frozenset()
    assert rogue2._shared_channels == frozenset(), "rebuild re-acquired a revoked channel"
    planner = FakeTextChannel(PLANNER, "ellis-planner")
    assert await dispatched_by([rogue1, main, rogue2], make_message(planner, "status?")) == ["main"]


@pytest.mark.asyncio
async def test_ce2b_two_rogue_sharers_then_owner():
    a = raw_adapter("nyxia", {"allowed_channels": [PLANNER], "free_response_channels": [PLANNER],
                              "shared_channels": [PLANNER]}, bot_id=3001)
    b = raw_adapter("lilith", {"allowed_channels": [PLANNER], "free_response_channels": [PLANNER],
                               "shared_channels": [PLANNER]}, bot_id=3002)
    main = raw_adapter("main", {"allowed_channels": [PLANNER], "free_response_channels": [PLANNER],
                                "owned_channels": [PLANNER]}, bot_id=3000)
    planner = FakeTextChannel(PLANNER, "ellis-planner")
    assert await dispatched_by([a, b, main], make_message(planner, "status?", msg_id=5002)) == ["main"]
    assert CHANNEL_OWNERSHIP.sharers_of(PLANNER) == frozenset()
    assert CHANNEL_OWNERSHIP.owner_of(PLANNER) == credential_fingerprint("token-main")


@pytest.mark.asyncio
async def test_ce2c_owner_declaring_lounge_owned_does_not_widen():
    """A third credential typo-ing the lounge into owned_channels."""
    nyxia = raw_adapter("nyxia", {"allowed_channels": [LOUNGE], "free_response_channels": [LOUNGE],
                                  "owned_channels": [NYXIA_OWN], "shared_channels": [LOUNGE]}, bot_id=3001)
    lilith = raw_adapter("lilith", {"allowed_channels": [LOUNGE], "free_response_channels": [LOUNGE],
                                    "owned_channels": [LILITH_OWN], "shared_channels": [LOUNGE]}, bot_id=3002)
    typo = raw_adapter("finance", {"allowed_channels": [LOUNGE], "free_response_channels": [LOUNGE],
                                   "owned_channels": [LOUNGE]}, bot_id=3004)
    lounge = FakeTextChannel(LOUNGE, "sister-lounge")
    who = await dispatched_by([nyxia, lilith, typo], make_message(lounge, "hi", msg_id=5003))
    print("after typo, answering:", who)
    assert len(who) <= 1, "a typo widened who answers"


# ─────────────────────────────────────────────────────────────────────────
# CE-3: wildcard cannot come back through the new key
# ─────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ce3_wildcard_shared_in_every_shape():
    main = raw_adapter("main", {"allowed_channels": [PLANNER], "free_response_channels": [PLANNER],
                                "owned_channels": [PLANNER]}, bot_id=3000)
    shapes = {
        "list": ["*"],
        "string": "*",
        "csv": "*,%s" % LOUNGE,
        "both-keys": ["*"],
    }
    planner = FakeTextChannel(PLANNER, "ellis-planner")
    for i, (label, value) in enumerate(shapes.items()):
        extra = {"allowed_channels": "*", "free_response_channels": "*", "shared_channels": value}
        if label == "both-keys":
            extra["owned_channels"] = "*"
        rogue = raw_adapter(f"rogue{i}", extra, bot_id=3100 + i)
        assert PLANNER not in (rogue._discord_owned_channels() or frozenset()), label
        assert rogue._discord_channel_is_owned({PLANNER}) is False, label
        who = await dispatched_by([main, rogue], make_message(planner, "?", msg_id=5100 + i))
        assert who == ["main"], f"{label}: {who}"


def test_ce3b_wildcard_only_shared_is_fail_closed():
    """shared_channels: '*' and nothing else — gated to nothing, not everything."""
    rogue = raw_adapter("rogue", {"allowed_channels": "*", "shared_channels": "*"}, bot_id=3105)
    assert rogue._discord_owned_channels() == frozenset()
    assert rogue._discord_channel_is_owned({PLANNER}) is False
    assert rogue._discord_channel_is_owned({LOUNGE}) is False


# ─────────────────────────────────────────────────────────────────────────
# CE-4: still an allowlist / one reply per credential
# ─────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ce4_undeclared_credential_never_joins_the_lounge():
    fleet = []
    for i, profile in enumerate(("main", "consulting", "finance")):
        fleet.append(raw_adapter(profile, {
            "allowed_channels": [LOUNGE],          # stale global-era allowlist
            "free_response_channels": [LOUNGE],
            "owned_channels": [f"80000000000000002{i}"],
        }, bot_id=3200 + i))
    sisters = [
        raw_adapter("nyxia", {"allowed_channels": [LOUNGE], "free_response_channels": [LOUNGE],
                              "owned_channels": [NYXIA_OWN], "shared_channels": [LOUNGE]}, bot_id=3001),
        raw_adapter("lilith", {"allowed_channels": [LOUNGE], "free_response_channels": [LOUNGE],
                               "owned_channels": [LILITH_OWN], "shared_channels": [LOUNGE]}, bot_id=3002),
    ]
    lounge = FakeTextChannel(LOUNGE, "sister-lounge")
    who = await dispatched_by(fleet + sisters, make_message(lounge, "hello?", msg_id=5300))
    assert who == ["nyxia", "lilith"], who


@pytest.mark.asyncio
async def test_ce4b_one_reply_per_credential_under_repeated_redelivery():
    sisters = [
        raw_adapter("nyxia", {"allowed_channels": [LOUNGE], "free_response_channels": [LOUNGE],
                              "owned_channels": [NYXIA_OWN], "shared_channels": [LOUNGE]}, bot_id=3001),
        raw_adapter("lilith", {"allowed_channels": [LOUNGE], "free_response_channels": [LOUNGE],
                               "owned_channels": [LILITH_OWN], "shared_channels": [LOUNGE]}, bot_id=3002),
    ]
    lounge = FakeTextChannel(LOUNGE, "sister-lounge")
    message = make_message(lounge, "still there?", msg_id=5301)
    rounds = [await dispatched_by(sisters, message) for _ in range(4)]
    assert rounds[0] == ["nyxia", "lilith"]
    assert all(r == [] for r in rounds[1:]), rounds
    for a in sisters:
        assert a.handle_message.await_count == 1, (a.profile_label, a.handle_message.await_count)


@pytest.mark.asyncio
async def test_ce4c_thread_in_a_sibling_channel_is_not_reachable_via_shared():
    """Parent-channel key resolution must not leak a thread under an owned channel."""
    main = raw_adapter("main", {"allowed_channels": [PLANNER], "free_response_channels": [PLANNER],
                                "owned_channels": [PLANNER]}, bot_id=3000)
    sister = raw_adapter("nyxia", {"allowed_channels": [PLANNER, LOUNGE],
                                   "free_response_channels": [PLANNER, LOUNGE],
                                   "owned_channels": [NYXIA_OWN], "shared_channels": [LOUNGE]}, bot_id=3001)
    planner = FakeTextChannel(PLANNER, "ellis-planner")
    thread = FakeThread(960000000000000010, planner)
    who = await dispatched_by([main, sister], make_message(thread, "in-thread", msg_id=5302))
    assert who == ["main"], who
