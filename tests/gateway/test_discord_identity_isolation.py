"""Discord cross-bot identity isolation under multiplexing.

Live shape being defended (socrates-1, gateway.multiplex_profiles: true):
FIVE authenticated Discord bot credentials run in ONE process, one adapter
per profile, each with its own ``DISCORD_BOT_TOKEN``. A systemd drop-in
exported ONE process-global ``DISCORD_ALLOWED_CHANNELS`` listing every
channel, so every credential was admissible in every channel.
``gateway.profile_routes`` picks the profile *brain*, but the ingress adapter
stays the *reply identity* — so whichever credential admitted the event
answered under its own bot name.

Reproduced on the pre-fix base with four fake credentials: ``@Ivy`` inside the
Ellis planner channel is admitted and dispatched by the consulting
credential, and each of the four non-owners does the same for its own
mention. These tests pin the fix: a channel belongs to exactly one credential,
and non-owners reject before reaction, slash handling, backfill claim, session
dispatch or send.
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
    parse_channel_entries,
)

discord = discord_platform.discord


# ── Channel map (synthetic ids; the real guild/channel ids never land here) ──
ELLIS_PLANNER = "900000000000000001"
ELLIS_HOME = "900000000000000002"
IVY_CHANNEL = "900000000000000003"
ROWAN_CHANNEL = "900000000000000004"
QUILL_CHANNEL = "900000000000000005"
NYXIA_CHANNEL = "900000000000000006"

CREDENTIALS = {
    "main": [ELLIS_PLANNER, ELLIS_HOME],
    "consulting": [IVY_CHANNEL, ROWAN_CHANNEL],
    "finance": [QUILL_CHANNEL],
    "nyxia": [NYXIA_CHANNEL],
}
# The process-global drop-in every credential used to read.
SHARED_ALLOWLIST = ",".join(
    channel for channels in CREDENTIALS.values() for channel in channels
)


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
    """Reset shared state and install the pre-fix process-global allowlist."""
    CHANNEL_OWNERSHIP.reset()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(discord_platform.discord, "DMChannel", FakeDMChannel, raising=False)
    monkeypatch.setattr(discord_platform.discord, "Thread", FakeThread, raising=False)
    # The systemd drop-in: one allowlist shared by every credential.
    monkeypatch.setenv("DISCORD_ALLOWED_CHANNELS", SHARED_ALLOWLIST)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    for var in (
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


def build_adapter(profile, *, bot_user_id, own_channels=True, extra=None):
    """One authenticated Discord credential, configured like a live profile."""
    channels = CREDENTIALS[profile]
    adapter_extra = {"free_response_channels": list(channels)}
    if own_channels:
        adapter_extra["owned_channels"] = list(channels)
    adapter_extra.update(extra or {})
    adapter = DiscordAdapter(
        PlatformConfig(enabled=True, token=f"token-{profile}", extra=adapter_extra)
    )
    adapter._client = SimpleNamespace(
        user=SimpleNamespace(id=bot_user_id, name=profile), guilds=[]
    )
    adapter._allowed_user_ids = {"42"}
    adapter._auto_create_thread = AsyncMock(
        side_effect=lambda message: FakeThread(700000 + bot_user_id, message.channel)
    )
    adapter.handle_message = AsyncMock()
    adapter.profile_label = profile
    return adapter


@pytest.fixture
def fleet():
    """Four authenticated credentials in one process, as in production."""
    return [
        build_adapter(profile, bot_user_id=1000 + index)
        for index, profile in enumerate(CREDENTIALS)
    ]


@pytest.fixture
def unowned_fleet():
    """The same fleet with ownership unconfigured — legacy behaviour."""
    return [
        build_adapter(profile, bot_user_id=1000 + index, own_channels=False)
        for index, profile in enumerate(CREDENTIALS)
    ]


def make_message(channel, content, mentions=(), msg_id=777, author_bot=False):
    return SimpleNamespace(
        id=msg_id,
        content=content,
        mentions=list(mentions),
        attachments=[],
        reference=None,
        created_at=datetime.now(timezone.utc),
        channel=channel,
        author=SimpleNamespace(id=42, name="adrian", display_name="Adrian", bot=author_bot),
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
        adapter.handle_message.reset_mock()
        admitted, role_authorized = adapter._discord_message_admission(
            message, claim=True
        )
        if admitted and await adapter._handle_message(
            message, role_authorized=role_authorized
        ):
            reached.append(adapter.profile_label)
    return reached


# ── 1. Mention: exactly the owner answers ────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("addressed", list(CREDENTIALS))
async def test_mention_only_owner_dispatches(fleet, addressed):
    """@mentioning a non-owner in the Ellis planner must not wake it.

    This is the exact live failure: the shared allowlist admitted all four
    credentials in the planner channel, so whichever one was addressed
    answered there under its own bot identity.
    """
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    target = next(a for a in fleet if a.profile_label == addressed)
    message = make_message(
        planner,
        f"<@{target._client.user.id}> take this",
        [bot_mention(target)],
    )

    reached = await dispatched_by(fleet, message)

    assert reached == (["main"] if addressed == "main" else [])


@pytest.mark.asyncio
async def test_mention_race_reproduced_without_ownership(unowned_fleet):
    """Pre-fix behaviour: the addressed non-owner answers in the planner."""
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    ivy = next(a for a in unowned_fleet if a.profile_label == "consulting")
    message = make_message(
        planner, f"<@{ivy._client.user.id}> take this", [bot_mention(ivy)]
    )

    assert await dispatched_by(unowned_fleet, message) == ["consulting"]


# ── 2. Free response: exactly the owner answers ──────────────────────────


@pytest.mark.asyncio
async def test_free_response_only_owner_dispatches(fleet):
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    message = make_message(planner, "status update please")

    assert await dispatched_by(fleet, message) == ["main"]


# ── 3. Slash: non-owners reject before the command runs ──────────────────


def make_interaction(channel, user_id="42"):
    return SimpleNamespace(
        channel=channel,
        channel_id=channel.id,
        guild=getattr(channel, "guild", None),
        user=SimpleNamespace(id=user_id, roles=[]),
    )


def test_slash_only_owner_authorized(fleet):
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    interaction = make_interaction(planner)

    verdicts = {
        adapter.profile_label: adapter._evaluate_slash_authorization(interaction)[0]
        for adapter in fleet
    }

    assert verdicts == {"main": True, "consulting": False, "finance": False, "nyxia": False}


def test_slash_rejection_names_ownership(fleet):
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    ivy = next(a for a in fleet if a.profile_label == "consulting")

    allowed, reason = ivy._evaluate_slash_authorization(make_interaction(planner))

    assert allowed is False
    assert "owned by another Discord credential" in reason


def test_slash_fails_closed_without_resolvable_channel(fleet):
    """Ownership configured + no channel id ⇒ reject, never fall through."""
    ivy = next(a for a in fleet if a.profile_label == "consulting")
    blank = SimpleNamespace(id=None, name="", guild=None, parent_id=None)
    interaction = SimpleNamespace(
        channel=blank, channel_id=None, guild=None,
        user=SimpleNamespace(id="42", roles=[]),
    )

    assert ivy._evaluate_slash_authorization(interaction)[0] is False


# ── 4. Threads: ownership follows the parent channel ─────────────────────


@pytest.mark.asyncio
async def test_thread_under_owned_channel_reaches_owner_only(fleet):
    ivy_channel = FakeTextChannel(IVY_CHANNEL, "ivy")
    thread = FakeThread(950000000000000001, ivy_channel)
    message = make_message(thread, "and then?", msg_id=778)

    assert await dispatched_by(fleet, message) == ["consulting"]


@pytest.mark.asyncio
async def test_thread_mention_does_not_pull_in_a_sibling(fleet):
    """A sibling @mentioned inside another credential's thread stays silent."""
    ivy_channel = FakeTextChannel(IVY_CHANNEL, "ivy")
    thread = FakeThread(950000000000000002, ivy_channel)
    ellis = next(a for a in fleet if a.profile_label == "main")
    message = make_message(
        thread,
        f"<@{ellis._client.user.id}> look at this",
        [bot_mention(ellis)],
        msg_id=779,
    )

    assert await dispatched_by(fleet, message) == []


# ── 5. Missed-message backfill: only the owner scans and claims ──────────


def test_backfill_scan_is_restricted_to_owned_channels(fleet):
    for adapter in fleet:
        adapter.config.extra["missed_message_backfill"] = {"enabled": True}

    for adapter in fleet:
        assert adapter._missed_message_backfill_channels() == set(
            CREDENTIALS[adapter.profile_label]
        )


def test_backfill_wildcard_scan_collapses_to_owned_channels(fleet):
    ivy = next(a for a in fleet if a.profile_label == "consulting")
    ivy.config.extra["missed_message_backfill"] = {"enabled": True, "channels": "*"}

    assert ivy._missed_message_backfill_channels() == set(CREDENTIALS["consulting"])


@pytest.mark.asyncio
async def test_backfill_claim_is_refused_before_the_ledger_write(fleet):
    """A non-owner must not record 'discovered' — that write IS the claim.

    Scan scope alone is not enough: ``_iter_missed_message_backfill_candidates``
    walks thread history under a scanned channel and can surface a message from
    a channel this credential does not own. The gate has to sit inside the loop,
    ahead of the durable ledger write, or two credentials both claim the message
    and only the dedup store decides who answers.
    """
    ivy = next(a for a in fleet if a.profile_label == "consulting")
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    foreign = make_message(planner, "missed while offline", msg_id=7801)

    recorded = []
    ivy._record_discord_message_seen = lambda message, *, status: recorded.append(status)
    ivy._missed_message_backfill_enabled = lambda: True
    ivy._missed_message_backfill_channels = lambda: {ELLIS_PLANNER}
    ivy._record_recovery_scan_start = lambda channels: "scan-1"
    ivy._record_recovery_scan_complete = lambda *args, **kwargs: None
    ivy._record_recovery_attempt = lambda *args, **kwargs: None
    ivy._with_discord_recovery_db_async = AsyncMock(return_value=True)
    ivy._dispatch_recovered_message = AsyncMock(return_value=True)

    async def _candidates(_channels):
        yield foreign

    ivy._iter_missed_message_backfill_candidates = _candidates

    await ivy._run_missed_message_backfill()

    assert recorded == [], f"a non-owner claimed the message in the ledger: {recorded}"
    ivy._dispatch_recovered_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_backfill_owner_still_claims_and_dispatches(fleet):
    """The mirror of the test above: the gate must not silence the owner."""
    ellis = next(a for a in fleet if a.profile_label == "main")
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    mine = make_message(planner, "missed while offline", msg_id=7802)

    recorded = []
    ellis._record_discord_message_seen = lambda message, *, status: recorded.append(status)
    ellis._missed_message_backfill_enabled = lambda: True
    ellis._missed_message_backfill_channels = lambda: {ELLIS_PLANNER}
    ellis._record_recovery_scan_start = lambda channels: "scan-1"
    ellis._record_recovery_scan_complete = lambda *args, **kwargs: None
    ellis._record_recovery_attempt = lambda *args, **kwargs: None
    ellis._with_discord_recovery_db_async = AsyncMock(return_value=True)
    ellis._should_backfill_discord_message = AsyncMock(return_value=True)
    ellis._dispatch_recovered_message = AsyncMock(return_value=True)

    async def _candidates(_channels):
        yield mine

    ellis._iter_missed_message_backfill_candidates = _candidates

    await ellis._run_missed_message_backfill()

    assert recorded == ["discovered"]
    ellis._dispatch_recovered_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_backfill_dispatch_only_by_owner(fleet):
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    message = make_message(planner, "did anyone see this?", msg_id=781)

    reached = []
    for adapter in fleet:
        if await adapter._dispatch_recovered_message(message):
            reached.append(adapter.profile_label)

    assert reached == ["main"]


# ── 6. Reactions: only the owner marks the message ───────────────────────


@pytest.mark.asyncio
async def test_reaction_only_from_owner(fleet):
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    message = make_message(planner, "hello")
    message.add_reaction = AsyncMock()

    acked = {
        adapter.profile_label: await adapter._add_reaction(message, "👀")
        for adapter in fleet
    }

    assert acked == {"main": True, "consulting": False, "finance": False, "nyxia": False}
    assert message.add_reaction.await_count == 1


# ── 7. Send: a non-owner cannot speak in someone else's channel ──────────


@pytest.mark.asyncio
async def test_send_rejected_for_non_owner(fleet):
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    for adapter in fleet:
        adapter._client.get_channel = lambda _id, _c=planner: _c

    results = {
        adapter.profile_label: await adapter.send(ELLIS_PLANNER, "hi")
        for adapter in fleet
    }

    assert results["main"].success is True
    for profile in ("consulting", "finance", "nyxia"):
        assert results[profile].success is False
        assert "owned by another Discord credential" in results[profile].error
    assert planner.send.await_count == 1


@pytest.mark.asyncio
async def test_send_into_thread_follows_parent_ownership(fleet):
    ivy_channel = FakeTextChannel(IVY_CHANNEL, "ivy")
    thread = FakeThread(950000000000000003, ivy_channel)
    for adapter in fleet:
        adapter._client.get_channel = lambda _id, _t=thread: _t

    ivy = next(a for a in fleet if a.profile_label == "consulting")
    ellis = next(a for a in fleet if a.profile_label == "main")

    assert (await ivy.send(IVY_CHANNEL, "ok", metadata={"thread_id": thread.id})).success
    assert not (
        await ellis.send(IVY_CHANNEL, "ok", metadata={"thread_id": thread.id})
    ).success


# ── 8. Siblings keep working in their own channels ───────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("profile,channel", [
    ("main", ELLIS_HOME),
    ("consulting", IVY_CHANNEL),
    ("consulting", ROWAN_CHANNEL),
    ("finance", QUILL_CHANNEL),
    ("nyxia", NYXIA_CHANNEL),
])
async def test_each_sibling_still_answers_in_its_own_channel(fleet, profile, channel):
    own_channel = FakeTextChannel(channel, "own")
    message = make_message(own_channel, "hello there", msg_id=int(channel) % 100000)

    assert await dispatched_by(fleet, message) == [profile]


@pytest.mark.asyncio
async def test_dm_is_not_channel_gated(fleet):
    """DMs reach only the bot they were sent to; ownership must not block them."""
    dm = FakeDMChannel(channel_id=555, name="dm")
    message = make_message(dm, "hello in private", msg_id=782)

    for adapter in fleet:
        assert adapter._discord_message_admission(message, claim=False)[0] is True


# ── 9. Construction snapshot: ingress never re-reads the process env ─────


@pytest.mark.asyncio
async def test_env_mutation_after_construction_does_not_change_admission(
    fleet, monkeypatch
):
    """The pre-fix bug in one assertion: a process-global write must be inert."""
    ivy = build_adapter(
        "consulting",
        bot_user_id=1001,
        extra={
            "allowed_channels": list(CREDENTIALS["consulting"]),
            "ignored_channels": [],
        },
    )

    monkeypatch.setenv("DISCORD_ALLOWED_CHANNELS", SHARED_ALLOWLIST + ",999")
    monkeypatch.setenv("DISCORD_FREE_RESPONSE_CHANNELS", "*")
    monkeypatch.setenv("DISCORD_IGNORED_CHANNELS", "*")

    assert ivy._channel_policy("allowed_channels") == parse_channel_entries(
        CREDENTIALS["consulting"]
    )
    assert ivy._discord_free_response_channels() == set(CREDENTIALS["consulting"])
    assert ivy._channel_policy("ignored_channels") == frozenset()


def test_unconfigured_keys_keep_the_legacy_env_bridge(monkeypatch):
    """Adapters built with no channel extras still read the env, as before."""
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="token-legacy"))

    monkeypatch.setenv("DISCORD_ALLOWED_CHANNELS", "111,222")
    monkeypatch.setenv("DISCORD_IGNORED_CHANNELS", "333")

    assert adapter._channel_policy("allowed_channels") == frozenset({"111", "222"})
    assert adapter._channel_policy("ignored_channels") == frozenset({"333"})
    assert adapter._discord_owned_channels() is None


# ── 10. Exclusivity: one channel, one credential ─────────────────────────


def test_second_credential_cannot_claim_an_owned_channel(caplog):
    first = DiscordAdapter(
        PlatformConfig(enabled=True, token="token-a", extra={"owned_channels": [ELLIS_PLANNER]})
    )
    with caplog.at_level("ERROR"):
        second = DiscordAdapter(
            PlatformConfig(
                enabled=True, token="token-b",
                extra={"owned_channels": [ELLIS_PLANNER, IVY_CHANNEL]},
            )
        )

    assert first._owned_channels == frozenset({ELLIS_PLANNER})
    assert second._owned_channels == frozenset({IVY_CHANNEL})
    assert any(ELLIS_PLANNER in record.getMessage() for record in caplog.records)


def test_same_credential_reclaim_is_idempotent():
    """Preserves main/default same-credential dedupe and adapter rebuilds.

    The gateway rebuilds a fresh adapter for the same bot token after a fatal
    websocket error; it must not lose its channels to its own predecessor.
    """
    extra = {"owned_channels": [ELLIS_PLANNER, ELLIS_HOME]}
    original = DiscordAdapter(PlatformConfig(enabled=True, token="token-a", extra=dict(extra)))
    rebuilt = DiscordAdapter(PlatformConfig(enabled=True, token="token-a", extra=dict(extra)))

    assert original._owned_channels == rebuilt._owned_channels
    assert rebuilt._owned_channels == frozenset({ELLIS_PLANNER, ELLIS_HOME})


def test_credential_fingerprint_never_contains_the_token():
    fingerprint = credential_fingerprint("super-secret-bot-token")

    assert fingerprint is not None
    assert "super-secret-bot-token" not in fingerprint
    assert credential_fingerprint("super-secret-bot-token") == fingerprint
    assert credential_fingerprint("other-token") != fingerprint
    assert credential_fingerprint("") is None


def test_config_delta_shape_reaches_the_adapter(tmp_path, monkeypatch):
    """The deployed config shape must actually land in PlatformConfig.extra.

    Mirrors the ELS-1063 configuration delta: channel policy lives under
    ``platforms.discord.extra`` per profile, and nothing is written to the
    process environment.
    """
    import os
    import yaml
    from gateway.config import Platform, load_gateway_config

    (tmp_path / "config.yaml").write_text(
        yaml.dump({
            "platforms": {
                "discord": {
                    "home_channel": {
                        "platform": "discord", "chat_id": ELLIS_HOME, "name": "ellis",
                    },
                    "extra": {
                        "free_response_channels": CREDENTIALS["main"],
                        "allowed_channels": CREDENTIALS["main"],
                        "owned_channels": CREDENTIALS["main"],
                    },
                }
            },
            "discord": {"approval_mentions": True},
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("DISCORD_ALLOWED_CHANNELS", raising=False)

    extra = load_gateway_config().platforms[Platform.DISCORD].extra

    assert extra["allowed_channels"] == CREDENTIALS["main"]
    assert extra["owned_channels"] == CREDENTIALS["main"]
    assert os.getenv("DISCORD_ALLOWED_CHANNELS") is None

    adapter = DiscordAdapter(
        PlatformConfig(enabled=True, token="token-main", extra=extra)
    )
    assert adapter._owned_channels == frozenset(CREDENTIALS["main"])
    assert adapter._channel_policy("allowed_channels") == frozenset(CREDENTIALS["main"])


def test_ownership_registry_records_a_single_owner():
    DiscordAdapter(
        PlatformConfig(enabled=True, token="token-a", extra={"owned_channels": [ELLIS_PLANNER]})
    )

    assert CHANNEL_OWNERSHIP.owner_of(ELLIS_PLANNER) == credential_fingerprint("token-a")
    assert CHANNEL_OWNERSHIP.owner_of(IVY_CHANNEL) is None


# ── 11. A wildcard cannot own a channel ──────────────────────────────────
#
# ``"*"`` is the documented value for every OTHER channel key
# (allowed/free_response/no_thread), so copying it into ``owned_channels`` is
# the natural mistake to make on a new profile. Honouring it would grant one
# credential every channel every sibling owns — the exact production race,
# re-opened by a single character of config.


@pytest.mark.asyncio
async def test_wildcard_declaration_cannot_take_an_owned_channel(caplog):
    """The decisive case: a wildcard sibling must not answer in Ellis planner."""
    ellis = build_adapter("main", bot_user_id=1000)
    with caplog.at_level("ERROR"):
        rogue = build_adapter(
            "nyxia", bot_user_id=1003, extra={"owned_channels": ["*"]}
        )

    assert ellis._owned_channels == frozenset(CREDENTIALS["main"])
    assert rogue._owned_channels == frozenset()
    assert any("owned_channels" in record.getMessage() for record in caplog.records), (
        "a wildcard ownership claim was accepted without an error log"
    )

    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    message = make_message(planner, "status?", msg_id=880)

    assert await dispatched_by([ellis, rogue], message) == ["main"]


def test_wildcard_declaration_never_reaches_the_owned_set():
    """No path may leave ``"*"`` in the granted set, whatever else is declared."""
    mixed = DiscordAdapter(
        PlatformConfig(
            enabled=True, token="token-mixed",
            extra={"owned_channels": ["*", IVY_CHANNEL]},
        )
    )

    assert mixed._owned_channels == frozenset({IVY_CHANNEL})
    assert CHANNEL_OWNERSHIP.owner_of("*") is None


def test_wildcard_owner_does_not_widen_the_backfill_scan():
    """Scan scope follows the granted set, so a wildcard scans nothing."""
    rogue = build_adapter("nyxia", bot_user_id=1003, extra={"owned_channels": ["*"]})
    rogue.config.extra["missed_message_backfill"] = {"enabled": True, "channels": "*"}

    assert rogue._missed_message_backfill_channels() == set()


@pytest.mark.asyncio
async def test_wildcard_owner_cannot_send_into_another_credentials_channel():
    ellis = build_adapter("main", bot_user_id=1000)
    rogue = build_adapter("nyxia", bot_user_id=1003, extra={"owned_channels": ["*"]})
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    for adapter in (ellis, rogue):
        adapter._client.get_channel = lambda _id, _c=planner: _c

    assert (await ellis.send(ELLIS_PLANNER, "hi")).success is True
    assert (await rogue.send(ELLIS_PLANNER, "hi")).success is False
    assert planner.send.await_count == 1


def test_registry_owner_agrees_with_what_the_adapter_admits():
    """``owner_of()`` and adapter admission must never disagree.

    A registry that reports Ellis as the owner while the adapter admits a
    sibling is worse than no registry: it makes the defect invisible to
    operators reading the binding.
    """
    build_adapter("main", bot_user_id=1000)
    rogue = build_adapter("nyxia", bot_user_id=1003, extra={"owned_channels": ["*"]})

    assert CHANNEL_OWNERSHIP.owner_of(ELLIS_PLANNER) == credential_fingerprint("token-main")
    assert rogue._discord_channel_is_owned({ELLIS_PLANNER}) is False


def test_wildcard_is_refused_even_without_a_discoverable_credential(caplog):
    """The tokenless branch of ``claim`` must strip the wildcard too."""
    with caplog.at_level("ERROR"):
        granted = CHANNEL_OWNERSHIP.claim(None, ["*", ELLIS_PLANNER])

    assert granted == frozenset({ELLIS_PLANNER})
    assert caplog.records


# ── 12. The typing indicator carries identity too ────────────────────────


@pytest.mark.asyncio
async def test_typing_indicator_suppressed_in_another_credentials_channel(fleet):
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    for adapter in fleet:
        adapter._client.get_channel = lambda _id, _c=planner: _c
        adapter._client.http = SimpleNamespace(request=AsyncMock())

    ivy = next(a for a in fleet if a.profile_label == "consulting")
    await ivy.send_typing(ELLIS_PLANNER)

    assert ELLIS_PLANNER not in ivy._typing_tasks


@pytest.mark.asyncio
async def test_typing_indicator_still_runs_for_the_owner(fleet):
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    for adapter in fleet:
        adapter._client.get_channel = lambda _id, _c=planner: _c
        adapter._client.http = SimpleNamespace(request=AsyncMock())

    ellis = next(a for a in fleet if a.profile_label == "main")
    try:
        await ellis.send_typing(ELLIS_PLANNER)
        assert ELLIS_PLANNER in ellis._typing_tasks
    finally:
        await ellis.stop_typing(ELLIS_PLANNER)


@pytest.mark.asyncio
async def test_typing_indicator_unaffected_when_ownership_is_unconfigured(
    unowned_fleet,
):
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    for adapter in unowned_fleet:
        adapter._client.get_channel = lambda _id, _c=planner: _c
        adapter._client.http = SimpleNamespace(request=AsyncMock())

    ivy = next(a for a in unowned_fleet if a.profile_label == "consulting")
    try:
        await ivy.send_typing(ELLIS_PLANNER)
        assert ELLIS_PLANNER in ivy._typing_tasks
    finally:
        await ivy.stop_typing(ELLIS_PLANNER)
