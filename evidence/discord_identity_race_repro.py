#!/usr/bin/env python3
"""Standalone reproduction of the Discord cross-bot identity race.

Deliberately self-contained: it imports nothing that the fix added, so the
SAME file runs against the pre-fix base commit and against the fixed tree.

    cd <checkout> && HERMES_HOME=$(mktemp -d) PYTHONPATH=. python evidence/discord_identity_race_repro.py

    pre-fix base  -> exits 1, prints every event answered by a non-owner
    fixed tree    -> exits 0

Live shape being modelled (socrates-1, gateway.multiplex_profiles: true):
four authenticated Discord bot credentials in ONE process, one adapter per
profile, each with its own DISCORD_BOT_TOKEN, all reading ONE process-global
DISCORD_ALLOWED_CHANNELS exported by the systemd drop-in. Channel ids here are
synthetic — the real guild/channel ids are never committed.
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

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
OWNER_OF = {
    channel: profile
    for profile, channels in CREDENTIALS.items()
    for channel in channels
}

# The systemd drop-in: one allowlist shared by every credential.
os.environ["DISCORD_ALLOWED_CHANNELS"] = ",".join(OWNER_OF)
os.environ["DISCORD_ALLOWED_USERS"] = "42"
for _var in (
    "DISCORD_FREE_RESPONSE_CHANNELS",
    "DISCORD_IGNORED_CHANNELS",
    "DISCORD_NO_THREAD_CHANNELS",
    "DISCORD_REQUIRE_MENTION",
    "DISCORD_AUTO_THREAD",
    "DISCORD_ALLOW_BOTS",
):
    os.environ.pop(_var, None)

import discord  # noqa: E402
import plugins.platforms.discord.adapter as discord_platform  # noqa: E402
from gateway.config import PlatformConfig  # noqa: E402
from plugins.platforms.discord.adapter import DiscordAdapter  # noqa: E402


def _empty_history(*_args, **_kwargs):
    async def _iter():
        return
        yield
    return _iter()


class FakeDMChannel:
    def __init__(self, channel_id=1, name="dm"):
        self.id = channel_id
        self.name = name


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


discord_platform.discord.DMChannel = FakeDMChannel
discord_platform.discord.Thread = FakeThread


def build(profile, bot_user_id):
    channels = CREDENTIALS[profile]
    adapter = DiscordAdapter(
        PlatformConfig(
            enabled=True,
            token=f"token-{profile}",
            extra={
                "free_response_channels": list(channels),
                # Ignored by the pre-fix base; consumed by the fix.
                "owned_channels": list(channels),
            },
        )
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


def make_message(channel, content, mentions=(), msg_id=777):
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


async def main() -> int:
    fleet = [build(p, 1000 + i) for i, p in enumerate(CREDENTIALS)]
    failures = []

    def check(label, expected, actual):
        status = "ok " if actual == expected else "RACE"
        print(f"  [{status}] {label:44s} expected={expected} actual={actual}")
        if actual != expected:
            failures.append(label)

    async def message_dispatchers(message):
        reached = []
        for adapter in fleet:
            adapter.handle_message.reset_mock()
            adapter._dedup = type(adapter._dedup)()
            admitted, role_authorized = adapter._discord_message_admission(
                message, claim=True
            )
            if admitted and await adapter._handle_message(
                message, role_authorized=role_authorized
            ):
                reached.append(adapter.profile_label)
        return reached

    print("mention — exactly the owning credential may answer")
    planner = FakeTextChannel(ELLIS_PLANNER, "ellis-planner")
    for adapter in fleet:
        message = make_message(
            planner,
            f"<@{adapter._client.user.id}> take this",
            [SimpleNamespace(id=adapter._client.user.id, name="bot", bot=True)],
            msg_id=800 + adapter._client.user.id,
        )
        check(
            f"@{adapter.profile_label} in ellis-planner",
            ["main"] if adapter.profile_label == "main" else [],
            await message_dispatchers(message),
        )

    print("free response — exactly the owning credential may answer")
    check(
        "plain message in ellis-planner",
        ["main"],
        await message_dispatchers(make_message(planner, "status please", msg_id=810)),
    )

    print("thread — ownership follows the parent channel")
    ivy_channel = FakeTextChannel(IVY_CHANNEL, "ivy")
    thread = FakeThread(950000000000000001, ivy_channel)
    check(
        "plain message in a thread under #ivy",
        ["consulting"],
        await message_dispatchers(make_message(thread, "and then?", msg_id=820)),
    )
    ellis = fleet[0]
    check(
        "@main inside a thread under #ivy",
        [],
        await message_dispatchers(
            make_message(
                thread,
                f"<@{ellis._client.user.id}> look",
                [SimpleNamespace(id=ellis._client.user.id, name="bot", bot=True)],
                msg_id=821,
            )
        ),
    )

    print("slash — non-owners reject before the command runs")
    interaction = SimpleNamespace(
        channel=planner,
        channel_id=planner.id,
        guild=planner.guild,
        user=SimpleNamespace(id="42", roles=[]),
    )
    check(
        "/command in ellis-planner",
        ["main"],
        [
            a.profile_label
            for a in fleet
            if a._evaluate_slash_authorization(interaction)[0]
        ],
    )

    print("missed-message backfill — only the owner scans and claims")
    for adapter in fleet:
        adapter.config.extra["missed_message_backfill"] = {"enabled": True}
        check(
            f"{adapter.profile_label} backfill scan scope",
            sorted(CREDENTIALS[adapter.profile_label]),
            sorted(adapter._missed_message_backfill_channels()),
        )
    ivy = fleet[1]
    recovered = make_message(
        planner,
        f"<@{ivy._client.user.id}> did you see this?",
        [SimpleNamespace(id=ivy._client.user.id, name="bot", bot=True)],
        msg_id=830,
    )
    for adapter in fleet:
        adapter._dedup = type(adapter._dedup)()
    check(
        "recovered @consulting message in ellis-planner",
        [],
        [
            a.profile_label
            for a in fleet
            if await a._dispatch_recovered_message(recovered)
        ],
    )

    print("reaction — only the owner marks the message")
    reacted = make_message(planner, "hello", msg_id=840)
    reacted.add_reaction = AsyncMock()
    check(
        "👀 on a message in ellis-planner",
        ["main"],
        [a.profile_label for a in fleet if await a._add_reaction(reacted, "👀")],
    )

    print("siblings must keep working in their own channels")
    for channel_id, profile in OWNER_OF.items():
        own = FakeTextChannel(channel_id, "own")
        check(
            f"plain message in {profile}'s own channel",
            [profile],
            await message_dispatchers(
                make_message(own, "hello", msg_id=int(channel_id) % 90000)
            ),
        )

    print()
    if failures:
        print(f"FAIL — {len(failures)} event(s) handled by the wrong credential:")
        for label in failures:
            print(f"  - {label}")
        return 1
    print("PASS — every event was handled by exactly its owning credential")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
