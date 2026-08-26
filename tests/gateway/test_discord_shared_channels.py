"""The shared-channel exemption: one room, two personas, one reply each.

Exclusive channel→credential ownership (``tests/gateway/test_discord_identity_isolation.py``)
is what stopped five authenticated Discord bots racing to answer the same
message. It cannot express the one room that is *supposed* to answer with two
personas — Nyxia and Lilith both live in ``#sister-lounge``.

``platforms.discord.extra.shared_channels`` is that exemption, and these tests
pin its four edges:

* both declared credentials dispatch, and each dispatches exactly once;
* a credential that does not declare the channel is still refused — shared is
  an allowlist, not an opening;
* the exemption cannot reach a channel someone owns exclusively, in either
  build order;
* explicit channel ids only, exactly like ``owned_channels``.

Synthetic ids throughout; the real guild/channel ids never land in this repo.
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


# ── Channel map ──────────────────────────────────────────────────────────
SISTER_LOUNGE = "900000000000000010"   # the shared room
NYXIA_CHANNEL = "900000000000000011"   # nyxia alone
LILITH_CHANNEL = "900000000000000012"  # lilith alone
ELLIS_PLANNER = "900000000000000013"   # main alone — must stay that way

# Only the two sisters declare the lounge; ``main`` names it in neither key.
OWNED = {
    "main": [ELLIS_PLANNER],
    "nyxia": [NYXIA_CHANNEL],
    "lilith": [LILITH_CHANNEL],
}
SHARED = {
    "nyxia": [SISTER_LOUNGE],
    "lilith": [SISTER_LOUNGE],
}
BOT_IDS = {"main": 2000, "nyxia": 2001, "lilith": 2002}


class FakeDMChannel:
    def __init__(self, channel_id: int = 1, name: str = "dm"):
        self.id = channel_id
        self.name = name


def _empty_history(*_args, **_kwargs):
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
    ):
        monkeypatch.delenv(var, raising=False)
    yield
    CHANNEL_OWNERSHIP.reset()


# ``owned=None`` already means "this profile's default list", so it cannot
# also mean "emit no owned_channels key at all". Without a second sentinel the
# shared-only config shape is unreachable through this helper — which is how
# the backfill defect in ELS-1121 hid behind a test that hand-set the private
# attributes instead of building one.
OMIT = object()


def build_adapter(profile, *, owned=None, shared=None, extra=None):
    """One credential configured the way the deployed profiles are.

    ``allowed_channels`` and ``free_response_channels`` cover everything this
    credential may answer in — owned *and* shared. That is the deployed shape:
    the two keys are orthogonal, so a shared channel has to be admitted by the
    allowlist as well as exempted from exclusivity.

    Pass ``owned=OMIT`` for a profile that declares no ``owned_channels`` key.
    """
    owned = OWNED.get(profile, []) if owned is None else owned
    shared = SHARED.get(profile, []) if shared is None else shared
    reachable = ([] if owned is OMIT else list(owned)) + list(shared)
    adapter_extra = {
        "allowed_channels": reachable,
        "free_response_channels": reachable,
    }
    if owned is not OMIT:
        adapter_extra["owned_channels"] = list(owned)
    if shared:
        adapter_extra["shared_channels"] = list(shared)
    adapter_extra.update(extra or {})
    adapter = DiscordAdapter(
        PlatformConfig(enabled=True, token=f"token-{profile}", extra=adapter_extra)
    )
    adapter._client = SimpleNamespace(
        user=SimpleNamespace(id=BOT_IDS.get(profile, 2099), name=profile), guilds=[]
    )
    adapter._allowed_user_ids = {"42"}
    adapter._auto_create_thread = AsyncMock(
        side_effect=lambda message: FakeThread(700000 + BOT_IDS.get(profile, 2099), message.channel)
    )
    adapter.handle_message = AsyncMock()
    # Dispatch straight to handle_message. With the default batch delay a plain
    # text event is queued for coalescing instead, and "did this credential
    # answer?" would collapse into _handle_message's return value alone.
    adapter._text_batch_delay_seconds = 0
    adapter.profile_label = profile
    return adapter


@pytest.fixture
def sisters():
    """``main`` plus the two credentials that share the lounge."""
    return [build_adapter(profile) for profile in ("main", "nyxia", "lilith")]


def make_message(channel, content, mentions=(), msg_id=1001):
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


def bot_mention(adapter):
    return SimpleNamespace(id=adapter._client.user.id, name="bot", bot=True)


async def dispatched_by(fleet, message):
    """Names of the credentials that reached agent dispatch for *message*."""
    reached = []
    for adapter in fleet:
        admitted, role_authorized = adapter._discord_message_admission(
            message, claim=True
        )
        if admitted and await adapter._handle_message(
            message, role_authorized=role_authorized
        ):
            reached.append(adapter.profile_label)
    return reached


# ── 1. The exemption itself ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_both_sisters_answer_in_the_shared_lounge(sisters):
    """The acceptance case: two personas, one room, both dispatch.

    Fails without the exemption — with ``shared_channels`` ignored, neither
    sister owns the lounge and the room answers with nobody.
    """
    lounge = FakeTextChannel(SISTER_LOUNGE, "sister-lounge")
    message = make_message(lounge, "how was your day?")

    assert await dispatched_by(sisters, message) == ["nyxia", "lilith"]


@pytest.mark.asyncio
async def test_each_sister_dispatches_the_shared_message_exactly_once(sisters):
    """Two personas answering, not one persona answering twice.

    Per-credential dedupe has to hold inside a shared channel: Discord can
    redeliver a gateway event, and each adapter owns its own dedup cache.
    """
    lounge = FakeTextChannel(SISTER_LOUNGE, "sister-lounge")
    message = make_message(lounge, "still here?", msg_id=1002)

    first = await dispatched_by(sisters, message)
    redelivered = await dispatched_by(sisters, message)

    assert first == ["nyxia", "lilith"]
    assert redelivered == [], "a redelivered event was claimed a second time"
    for adapter in sisters:
        expected = 1 if adapter.profile_label in ("nyxia", "lilith") else 0
        assert adapter.handle_message.await_count == expected


@pytest.mark.asyncio
async def test_addressing_one_sister_leaves_the_other_silent(sisters):
    """Shared does not mean "both, always" — @mention still routes."""
    lounge = FakeTextChannel(SISTER_LOUNGE, "sister-lounge")
    nyxia = next(a for a in sisters if a.profile_label == "nyxia")
    message = make_message(
        lounge, f"<@{nyxia._client.user.id}> you around?", [bot_mention(nyxia)], msg_id=1003
    )

    assert await dispatched_by(sisters, message) == ["nyxia"]


@pytest.mark.asyncio
async def test_a_shared_channel_is_still_an_allowlist(sisters):
    """``main`` names the lounge in neither key, so it stays out of it."""
    lounge = FakeTextChannel(SISTER_LOUNGE, "sister-lounge")
    ellis = next(a for a in sisters if a.profile_label == "main")

    assert ellis._discord_channel_is_owned({SISTER_LOUNGE}) is False
    assert "main" not in await dispatched_by(
        sisters, make_message(lounge, "anyone?", msg_id=1004)
    )


@pytest.mark.asyncio
async def test_thread_under_the_shared_channel_reaches_both(sisters):
    lounge = FakeTextChannel(SISTER_LOUNGE, "sister-lounge")
    thread = FakeThread(950000000000000010, lounge)
    message = make_message(thread, "continuing in here", msg_id=1005)

    assert await dispatched_by(sisters, message) == ["nyxia", "lilith"]


@pytest.mark.asyncio
async def test_every_sharer_may_send_into_the_shared_channel(sisters):
    lounge = FakeTextChannel(SISTER_LOUNGE, "sister-lounge")
    for adapter in sisters:
        adapter._client.get_channel = lambda _id, _c=lounge: _c

    results = {
        adapter.profile_label: await adapter.send(SISTER_LOUNGE, "hi")
        for adapter in sisters
    }

    assert results["nyxia"].success is True
    assert results["lilith"].success is True
    assert results["main"].success is False
    assert "owned by another Discord credential" in results["main"].error


@pytest.mark.asyncio
async def test_reactions_in_a_shared_channel_come_from_both_sisters(sisters):
    """Decision, pinned: each declared credential acknowledges for itself.

    A reaction is per-credential feedback that *this* persona picked the
    message up, and both are about to answer. Suppressing one would need a
    tie-break inside a channel that by definition has no single owner, and
    would leave the quieter persona with no visible acknowledgement. Discord
    folds the two identical emoji into one badge, so the cost is a "2".
    """
    lounge = FakeTextChannel(SISTER_LOUNGE, "sister-lounge")
    message = make_message(lounge, "hello", msg_id=1006)
    message.add_reaction = AsyncMock()

    acked = {
        adapter.profile_label: await adapter._add_reaction(message, "👀")
        for adapter in sisters
    }

    assert acked == {"main": False, "nyxia": True, "lilith": True}
    assert message.add_reaction.await_count == 2


def test_slash_authorization_admits_every_sharer(sisters):
    """Discord delivers an interaction only to the invoked application.

    Both sisters authorize in the lounge because each one only ever sees its
    own ``/`` command; a non-sharer is still refused, which is what keeps this
    from being a hole.
    """
    lounge = FakeTextChannel(SISTER_LOUNGE, "sister-lounge")
    interaction = SimpleNamespace(
        channel=lounge,
        channel_id=lounge.id,
        guild=lounge.guild,
        user=SimpleNamespace(id="42", roles=[]),
    )

    verdicts = {
        adapter.profile_label: adapter._evaluate_slash_authorization(interaction)[0]
        for adapter in sisters
    }

    assert verdicts == {"main": False, "nyxia": True, "lilith": True}


@pytest.mark.asyncio
async def test_typing_indicator_runs_for_every_sharer(sisters):
    lounge = FakeTextChannel(SISTER_LOUNGE, "sister-lounge")
    for adapter in sisters:
        adapter._client.get_channel = lambda _id, _c=lounge: _c
        adapter._client.http = SimpleNamespace(request=AsyncMock())

    lilith = next(a for a in sisters if a.profile_label == "lilith")
    ellis = next(a for a in sisters if a.profile_label == "main")
    try:
        await lilith.send_typing(SISTER_LOUNGE)
        await ellis.send_typing(SISTER_LOUNGE)
        assert SISTER_LOUNGE in lilith._typing_tasks
        assert SISTER_LOUNGE not in ellis._typing_tasks
    finally:
        await lilith.stop_typing(SISTER_LOUNGE)


# ── 2. Zero blast radius: the exemption cannot leak ──────────────────────


@pytest.mark.asyncio
async def test_shared_declaration_cannot_take_an_exclusively_owned_channel(caplog):
    """The decisive non-leak case: the planner stays exactly ``main``'s.

    A sibling declaring the Ellis planner shared — without owning it — must
    not join it, and must not cost ``main`` the channel either.
    """
    ellis = build_adapter("main")
    with caplog.at_level("ERROR"):
        rogue = build_adapter("nyxia", owned=[NYXIA_CHANNEL], shared=[ELLIS_PLANNER])

    assert ellis._owned_channels == frozenset({ELLIS_PLANNER})
    assert rogue._shared_channels == frozenset()
    assert CHANNEL_OWNERSHIP.owner_of(ELLIS_PLANNER) == credential_fingerprint("token-main")
    assert CHANNEL_OWNERSHIP.sharers_of(ELLIS_PLANNER) == frozenset()
    assert any(ELLIS_PLANNER in record.getMessage() for record in caplog.records), (
        "a shared claim on an owned channel was refused without an error log"
    )

    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    message = make_message(planner, "status?", msg_id=1007)

    assert await dispatched_by([ellis, rogue], message) == ["main"]


@pytest.mark.asyncio
async def test_exclusive_owner_wins_when_the_sharer_is_built_first(caplog):
    """The same conflict in the other build order, with the same outcome.

    Start-up order must not decide who answers — that is the defect class this
    whole ticket exists to remove — so the sharer built first still loses the
    channel to the exclusive owner built second.
    """
    with caplog.at_level("ERROR"):
        rogue = build_adapter("nyxia", owned=[NYXIA_CHANNEL], shared=[ELLIS_PLANNER])
        ellis = build_adapter("main")

    assert rogue._shared_channels == frozenset(), "revoked grant still held by the sharer"
    assert rogue._discord_channel_is_owned({ELLIS_PLANNER}) is False
    assert ellis._owned_channels == frozenset({ELLIS_PLANNER})
    assert CHANNEL_OWNERSHIP.sharers_of(ELLIS_PLANNER) == frozenset()
    assert any(ELLIS_PLANNER in record.getMessage() for record in caplog.records)

    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    assert await dispatched_by(
        [rogue, ellis], make_message(planner, "status?", msg_id=1008)
    ) == ["main"]


@pytest.mark.asyncio
async def test_revoked_sharer_cannot_send_into_the_reclaimed_channel(caplog):
    """Revocation has to reach the outbound path, not just admission."""
    with caplog.at_level("ERROR"):
        rogue = build_adapter("nyxia", owned=[NYXIA_CHANNEL], shared=[ELLIS_PLANNER])
        ellis = build_adapter("main")

    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    for adapter in (rogue, ellis):
        adapter._client.get_channel = lambda _id, _c=planner: _c

    assert (await rogue.send(ELLIS_PLANNER, "hi")).success is False
    assert (await ellis.send(ELLIS_PLANNER, "hi")).success is True
    assert planner.send.await_count == 1


def test_one_credential_declaring_both_keeps_the_exclusive_grant(caplog):
    """A profile listing the same id in both keys is a config error too."""
    with caplog.at_level("ERROR"):
        confused = build_adapter(
            "lilith", owned=[LILITH_CHANNEL], shared=[LILITH_CHANNEL]
        )

    assert confused._owned_channels == frozenset({LILITH_CHANNEL})
    assert confused._shared_channels == frozenset()
    assert confused._discord_channel_is_owned({LILITH_CHANNEL}) is True
    assert any(LILITH_CHANNEL in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_exclusive_channels_are_untouched_by_the_exemption(sisters):
    """Each sibling keeps answering alone in its own channel."""
    for profile, channel in (
        ("main", ELLIS_PLANNER),
        ("nyxia", NYXIA_CHANNEL),
        ("lilith", LILITH_CHANNEL),
    ):
        own = FakeTextChannel(channel, "own")
        message = make_message(own, "hello there", msg_id=int(channel) % 100000)

        assert await dispatched_by(sisters, message) == [profile]


# ── 3. Explicit ids only ─────────────────────────────────────────────────


def test_wildcard_shared_declaration_is_refused(caplog):
    """``shared_channels: '*'`` is the same defect as the ownership wildcard.

    ``'*'`` is the documented value for ``allowed_channels`` and friends, so it
    is the natural thing to copy here — and it would admit this credential to
    every sibling's channel, which is the production race with an extra step.
    """
    with caplog.at_level("ERROR"):
        rogue = build_adapter("nyxia", owned=[NYXIA_CHANNEL], shared=["*"])

    assert rogue._shared_channels == frozenset()
    assert rogue._discord_owned_channels() == frozenset({NYXIA_CHANNEL})
    assert any("shared_channels" in record.getMessage() for record in caplog.records)


def test_wildcard_beside_an_explicit_shared_id_keeps_the_id(caplog):
    with caplog.at_level("ERROR"):
        sister = build_adapter("nyxia", owned=[NYXIA_CHANNEL], shared=["*", SISTER_LOUNGE])

    assert sister._shared_channels == frozenset({SISTER_LOUNGE})
    assert CHANNEL_OWNERSHIP.sharers_of("*") == frozenset()


@pytest.mark.asyncio
async def test_wildcard_sharer_cannot_answer_in_another_credentials_channel():
    ellis = build_adapter("main")
    rogue = build_adapter("nyxia", owned=[], shared=["*"])
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")

    assert await dispatched_by(
        [ellis, rogue], make_message(planner, "status?", msg_id=1009)
    ) == ["main"]


# ── 4. Backfill stays single-owner ───────────────────────────────────────


def test_shared_channel_is_never_backfilled(sisters):
    """Decision, pinned: missed-message backfill is exclusive-owner only.

    Two credentials scanning one channel would each walk the same history
    window and each write "discovered" into their own per-profile recovery
    ledger — neither can see the other's claim, so the room would replay its
    backlog twice. Live traffic is unaffected: it arrives as a gateway event
    per credential, which is the two answers the exemption is for.
    """
    for adapter in sisters:
        adapter.config.extra["missed_message_backfill"] = {"enabled": True}

    for adapter in sisters:
        assert SISTER_LOUNGE not in adapter._missed_message_backfill_channels()

    nyxia = next(a for a in sisters if a.profile_label == "nyxia")
    assert nyxia._missed_message_backfill_channels() == {NYXIA_CHANNEL}


def test_shared_channel_is_not_pulled_in_by_a_wildcard_backfill_scope(sisters):
    nyxia = next(a for a in sisters if a.profile_label == "nyxia")
    nyxia.config.extra["missed_message_backfill"] = {"enabled": True, "channels": "*"}

    assert nyxia._missed_message_backfill_channels() == {NYXIA_CHANNEL}


def test_shared_channel_is_dropped_from_an_explicit_backfill_list(sisters):
    lilith = next(a for a in sisters if a.profile_label == "lilith")
    lilith.config.extra["missed_message_backfill"] = {
        "enabled": True,
        "channels": [SISTER_LOUNGE, LILITH_CHANNEL],
    }

    assert lilith._missed_message_backfill_channels() == {LILITH_CHANNEL}


# The three above use profiles that own a channel of their own. A profile that
# declares ONLY shared_channels has no exclusive grant at all, and that shape
# is where the scan scope went wrong: an absent grant read as "unrestricted"
# instead of "restricted to nothing" (ELS-1121).


def shared_only(profile, *, allowed=None, backfill=None):
    """A credential whose config names shared_channels and no owned_channels."""
    return build_adapter(
        profile,
        owned=OMIT,
        shared=[SISTER_LOUNGE],
        extra={
            "allowed_channels": list(allowed or [SISTER_LOUNGE]),
            "missed_message_backfill": dict(backfill or {"enabled": True}),
        },
    )


def test_shared_only_profiles_scan_nothing_for_missed_messages():
    """Neither sister may walk the lounge history, so neither replays it.

    Both ledgers are per-profile, so two scanners cannot see each other's
    claim: the room would answer its whole backlog twice, once per persona.
    """
    nyxia = shared_only("nyxia")
    lilith = shared_only("lilith")

    assert nyxia._missed_message_backfill_channels() == set()
    assert lilith._missed_message_backfill_channels() == set()


def test_shared_only_profile_with_a_wildcard_scan_target_scans_nothing():
    """``channels: "*"`` narrows to "everything I own alone" — here, nothing.

    Without the fix this returned the literal ``{"*"}``: not one shared room
    but every channel in the guild, for a credential that owns none of them.
    """
    nyxia = shared_only("nyxia", backfill={"enabled": True, "channels": "*"})

    assert nyxia._missed_message_backfill_channels() == set()


def test_shared_only_profile_cannot_scan_another_credentials_channel():
    """A stale global-era allowlist must not become a scan grant.

    ``allowed_channels`` still naming the planner is exactly the config this
    whole ticket is migrating away from, and it is admission, never ownership.
    """
    main = build_adapter("main")
    guest = shared_only("nyxia", allowed=[SISTER_LOUNGE, ELLIS_PLANNER])

    assert ELLIS_PLANNER not in guest._missed_message_backfill_channels()
    assert main._missed_message_backfill_channels() != set()


@pytest.mark.asyncio
async def test_shared_only_profiles_still_answer_live_traffic_once_each():
    """Scanning nothing must not cost the exemption its point.

    Live traffic arrives as one gateway event per credential, so both personas
    answer; only the REST backfill is single-owner.
    """
    fleet = [shared_only("nyxia"), shared_only("lilith")]
    lounge = FakeTextChannel(SISTER_LOUNGE, "sister-lounge")

    who = await dispatched_by(fleet, make_message(lounge, "hello?", msg_id=1451))

    assert who == ["nyxia", "lilith"]
    assert all(a._missed_message_backfill_channels() == set() for a in fleet)


# ── 5. Configuration and registry surface ────────────────────────────────


def test_a_shared_only_profile_is_still_gated():
    """Declaring only ``shared_channels`` must not leave the adapter ungated.

    Built from config with no ``owned_channels`` key at all — the shape a
    profile takes when it exists only to join a shared room. The earlier
    version of this test set the three private attributes by hand, which
    skipped the code that resolves them and asserted nothing about scan scope;
    that is precisely where the ELS-1121 defect lived. Assert both here.
    """
    guest = build_adapter(
        "lilith",
        owned=OMIT,
        shared=[SISTER_LOUNGE],
        extra={"missed_message_backfill": {"enabled": True}},
    )

    assert "owned_channels" not in guest.config.extra
    assert guest._owned_channels is None
    assert guest._shared_channels == frozenset({SISTER_LOUNGE})

    assert guest._discord_channel_is_owned({SISTER_LOUNGE}) is True
    assert guest._discord_channel_is_owned({ELLIS_PLANNER}) is False

    # Owning nothing exclusively is "restricted to nothing", not "unrestricted".
    assert guest._discord_ownership_configured() is True
    assert guest._discord_exclusive_channels() == frozenset()
    assert guest._missed_message_backfill_channels() == set()


def test_an_adapter_with_neither_key_is_unconfigured():
    """The legacy single-credential deployment is untouched."""
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="token-legacy"))

    assert adapter._discord_owned_channels() is None
    assert adapter._discord_exclusive_channels() is None
    assert adapter._discord_shared_channels() == frozenset()
    assert adapter._discord_channel_is_owned({ELLIS_PLANNER}) is True


def test_registry_reports_both_sisters_as_sharers():
    nyxia = build_adapter("nyxia")
    lilith = build_adapter("lilith")

    assert CHANNEL_OWNERSHIP.sharers_of(SISTER_LOUNGE) == frozenset({
        credential_fingerprint("token-nyxia"),
        credential_fingerprint("token-lilith"),
    })
    assert CHANNEL_OWNERSHIP.owner_of(SISTER_LOUNGE) is None
    assert nyxia._discord_channel_is_owned({SISTER_LOUNGE}) is True
    assert lilith._discord_channel_is_owned({SISTER_LOUNGE}) is True


def test_a_shared_grant_does_not_leak_between_shared_rooms():
    """A credential is admitted to the rooms IT named, not to every shared room.

    Two shared channels in one process must stay independent: declaring the
    lounge cannot hand a credential someone else's shared room.
    """
    council = "900000000000000014"
    ellis = build_adapter("main", owned=[ELLIS_PLANNER], shared=[council])
    nyxia = build_adapter("nyxia")

    assert nyxia._shared_channels == frozenset({SISTER_LOUNGE})
    assert nyxia._discord_channel_is_owned({council}) is False
    assert ellis._discord_channel_is_owned({SISTER_LOUNGE}) is False
    assert ellis._discord_channel_is_owned({council}) is True


def test_shared_claim_without_a_discoverable_credential_is_inert():
    """The tokenless branch mirrors ``claim``: grant, but bind nothing.

    A Discord adapter cannot connect without a bot token, so this is the
    CLI-helper/fixture path. Binding unrelated tokenless adapters together
    would be worse than leaving the declaration ungoverned.
    """
    granted = CHANNEL_OWNERSHIP.claim_shared(None, ["*", SISTER_LOUNGE])

    assert granted == frozenset({SISTER_LOUNGE})
    assert CHANNEL_OWNERSHIP.sharers_of(SISTER_LOUNGE) == frozenset()


def test_shared_grant_survives_an_adapter_rebuild():
    """The gateway rebuilds an adapter for the same token after a fatal error."""
    original = build_adapter("nyxia")
    rebuilt = build_adapter("nyxia")

    assert original._shared_channels == frozenset({SISTER_LOUNGE})
    assert rebuilt._shared_channels == frozenset({SISTER_LOUNGE})
    assert CHANNEL_OWNERSHIP.sharers_of(SISTER_LOUNGE) == frozenset(
        {credential_fingerprint("token-nyxia")}
    )


def test_config_delta_v3_shape_reaches_the_adapter(tmp_path, monkeypatch):
    """The deployed YAML shape must actually land in ``PlatformConfig.extra``."""
    import os
    import yaml
    from gateway.config import Platform, load_gateway_config

    (tmp_path / "config.yaml").write_text(
        yaml.dump({
            "platforms": {
                "discord": {
                    "home_channel": {
                        "platform": "discord", "chat_id": LILITH_CHANNEL, "name": "lilith",
                    },
                    "extra": {
                        "allowed_channels": [LILITH_CHANNEL, SISTER_LOUNGE],
                        "owned_channels": [LILITH_CHANNEL],
                        "shared_channels": [SISTER_LOUNGE],
                    },
                }
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    extra = load_gateway_config().platforms[Platform.DISCORD].extra

    assert extra["shared_channels"] == [SISTER_LOUNGE]
    assert os.getenv("DISCORD_ALLOWED_CHANNELS") is None

    adapter = DiscordAdapter(
        PlatformConfig(enabled=True, token="token-lilith", extra=extra)
    )
    assert adapter._owned_channels == frozenset({LILITH_CHANNEL})
    assert adapter._shared_channels == frozenset({SISTER_LOUNGE})
    assert adapter._discord_owned_channels() == frozenset({LILITH_CHANNEL, SISTER_LOUNGE})


def test_shared_channels_shorthand_seeds_per_adapter_extra_not_the_environment(
    tmp_path, monkeypatch
):
    """The top-level ``discord:`` shorthand must not write process-global state."""
    import os
    import yaml
    from gateway.config import Platform, load_gateway_config

    (tmp_path / "config.yaml").write_text(
        yaml.dump({"discord": {"shared_channels": [SISTER_LOUNGE]}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    extra = load_gateway_config().platforms[Platform.DISCORD].extra

    assert extra.get("shared_channels") == [SISTER_LOUNGE]
    assert os.getenv("DISCORD_SHARED_CHANNELS") is None


@pytest.mark.asyncio
async def test_env_mutation_after_construction_cannot_widen_a_shared_grant(
    sisters, monkeypatch
):
    """Ingress never re-reads process-global state to decide who may answer."""
    monkeypatch.setenv("DISCORD_ALLOWED_CHANNELS", f"{ELLIS_PLANNER},{SISTER_LOUNGE}")
    monkeypatch.setenv("DISCORD_FREE_RESPONSE_CHANNELS", "*")

    ellis = next(a for a in sisters if a.profile_label == "main")
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")

    assert ellis._discord_channel_is_owned({SISTER_LOUNGE}) is False
    assert await dispatched_by(
        sisters, make_message(planner, "status?", msg_id=1010)
    ) == ["main"]
