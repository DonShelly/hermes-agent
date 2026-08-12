"""Regression tests for ELS-1086 — Discord clarify prompts must @mention the
user who triggered the turn.

"❓ Hermes needs your input" prompts render as a normal channel message, so in
a busy channel they scroll past unread and the agent blocks until the clarify
times out.  The fix carries the gateway's own view of the triggering user
(``source.user_id``) into the clarify send metadata and lets the Discord
adapter prefix the plain content with ``<@id>``.

Two properties matter beyond "a mention appears":

  · the id must come from gateway-owned metadata, never from model-authored
    text — the prompt question is LLM output and may contain arbitrary
    ``<@…>`` tokens, so ``allowed_mentions`` is pinned to the one trusted id;
  · the triggering user is mentioned exactly once, so a question that already
    quotes the mention does not ping twice.
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

# Repo root importable
_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)

# Triggers the shared discord mock from tests/gateway/conftest.py before
# importing the production module.
from plugins.platforms.discord.adapter import (  # noqa: E402
    ClarifyChoiceView,
    DiscordAdapter,
)
from gateway.config import Platform, PlatformConfig  # noqa: E402
from gateway.session import SessionSource  # noqa: E402

# The Discord account that reported the bug — the mention has to resolve to
# this exact snowflake, not to "some user".
TRIGGER_USER_ID = "266208171054333952"
TRIGGER_MENTION = f"<@{TRIGGER_USER_ID}>"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_adapter(*, allowed_users=None, allowed_roles=None):
    config = PlatformConfig(enabled=True, token="test-token", extra={})
    adapter = DiscordAdapter(config)
    adapter._client = MagicMock()
    adapter._allowed_user_ids = set(allowed_users or [])
    adapter._allowed_role_ids = set(allowed_roles or [])
    return adapter


def _make_channel(adapter, message_id=4242):
    channel = MagicMock()
    sent_msg = MagicMock()
    sent_msg.id = message_id
    channel.send = AsyncMock(return_value=sent_msg)
    adapter._client.get_channel = MagicMock(return_value=channel)
    return channel


async def _send_clarify(adapter, channel, **overrides):
    kwargs = {
        "chat_id": "9001",
        "question": "Ship it or hold?",
        "choices": ["ship", "hold"],
        "clarify_id": "cid1086",
        "session_key": "sk-1086",
        "metadata": {"trigger_user_id": TRIGGER_USER_ID},
    }
    kwargs.update(overrides)
    result = await adapter.send_clarify(**kwargs)
    assert result.success is True
    channel.send.assert_called_once()
    return channel.send.call_args.kwargs


# ===========================================================================
# gateway → adapter: carrying the trusted triggering user id
# ===========================================================================

class TestClarifyPromptMetadata:
    """``_clarify_prompt_metadata`` stamps the trusted id, Discord only."""

    def _source(self, platform=Platform.DISCORD, user_id=TRIGGER_USER_ID):
        return SessionSource(
            platform=platform,
            chat_id="9001",
            chat_type="channel",
            user_id=user_id,
            user_name="adrian",
        )

    def test_adds_trigger_user_id_to_existing_thread_metadata(self):
        from gateway.run import _clarify_prompt_metadata

        base = {"thread_id": "77"}
        enriched = _clarify_prompt_metadata(base, self._source())

        assert enriched["trigger_user_id"] == TRIGGER_USER_ID
        # Thread routing must survive — the prompt still belongs in its thread.
        assert enriched["thread_id"] == "77"
        # Caller's dict is shared with every other send in the turn.
        assert base == {"thread_id": "77"}

    def test_adds_trigger_user_id_when_there_is_no_thread_metadata(self):
        # Discord channel turns with no thread carry metadata=None today; the
        # reported bug happens there, so a None base must still be stamped.
        from gateway.run import _clarify_prompt_metadata

        enriched = _clarify_prompt_metadata(None, self._source())

        assert enriched == {"trigger_user_id": TRIGGER_USER_ID}

    def test_unknown_user_leaves_metadata_untouched(self):
        from gateway.run import _clarify_prompt_metadata

        assert _clarify_prompt_metadata(None, self._source(user_id=None)) is None
        base = {"thread_id": "77"}
        assert _clarify_prompt_metadata(base, self._source(user_id="")) is base

    def test_non_discord_platforms_are_untouched(self):
        from gateway.run import _clarify_prompt_metadata

        base = {"thread_id": "77"}
        for platform in (Platform.TELEGRAM, Platform.SLACK):
            assert (
                _clarify_prompt_metadata(base, self._source(platform=platform))
                is base
            )
            assert _clarify_prompt_metadata(None, self._source(platform=platform)) is None


# ===========================================================================
# DiscordAdapter.send_clarify rendering
# ===========================================================================

class TestDiscordClarifyMention:

    @pytest.mark.asyncio
    async def test_mentions_triggering_user_exactly_once(self):
        adapter = _make_adapter(allowed_users={TRIGGER_USER_ID})
        channel = _make_channel(adapter)

        kwargs = await _send_clarify(adapter, channel)

        content = kwargs["content"]
        assert content.startswith(TRIGGER_MENTION), content
        assert content.count(TRIGGER_MENTION) == 1, content
        # The question still has to be readable next to the mention.
        assert "Ship it or hold?" in content
        assert "Hermes needs your input" in content

    @pytest.mark.asyncio
    async def test_embed_and_buttons_are_retained(self):
        adapter = _make_adapter()
        channel = _make_channel(adapter)

        kwargs = await _send_clarify(adapter, channel)

        assert "embed" in kwargs
        assert isinstance(kwargs["view"], ClarifyChoiceView)
        # 2 choice buttons + Other
        assert len(kwargs["view"].children) == 3

    @pytest.mark.asyncio
    async def test_open_ended_prompt_mentions_and_omits_view(self):
        adapter = _make_adapter()
        channel = _make_channel(adapter)

        kwargs = await _send_clarify(adapter, channel, choices=None)

        assert kwargs["content"].startswith(TRIGGER_MENTION)
        assert "embed" in kwargs
        assert "view" not in kwargs

    @pytest.mark.asyncio
    async def test_pings_are_pinned_when_the_question_is_model_output(self):
        # The question is model output. Without a pinned allowed_mentions,
        # an `<@…>` the model invented would ping a real, uninvolved user.
        adapter = _make_adapter()
        channel = _make_channel(adapter)

        kwargs = await _send_clarify(
            adapter,
            channel,
            question="Should I ask <@999999999999999999> and @everyone first?",
        )

        assert "allowed_mentions" in kwargs

    @pytest.mark.asyncio
    async def test_allowed_mentions_lists_only_the_trusted_user(self):
        import plugins.platforms.discord.adapter as discord_adapter

        captured = {}

        def _fake_allowed_mentions(**kw):
            captured.update(kw)
            return SimpleNamespace(**kw)

        adapter = _make_adapter()
        channel = _make_channel(adapter)
        original = discord_adapter.discord.AllowedMentions
        discord_adapter.discord.AllowedMentions = _fake_allowed_mentions
        try:
            await _send_clarify(
                adapter,
                channel,
                question="Ask <@999999999999999999>?",
            )
        finally:
            discord_adapter.discord.AllowedMentions = original

        assert captured["everyone"] is False
        assert captured["roles"] is False
        assert captured["replied_user"] is False
        mentioned = [str(getattr(u, "id", u)) for u in captured["users"]]
        assert mentioned == [TRIGGER_USER_ID], captured["users"]

    @pytest.mark.asyncio
    async def test_question_that_already_quotes_the_mention_pings_once(self):
        adapter = _make_adapter()
        channel = _make_channel(adapter)

        kwargs = await _send_clarify(
            adapter,
            channel,
            question=f"{TRIGGER_MENTION} asked for a decision — ship or hold?",
        )

        assert kwargs["content"].count(TRIGGER_MENTION) == 1, kwargs["content"]

    @pytest.mark.asyncio
    async def test_no_trusted_metadata_keeps_current_behaviour(self):
        adapter = _make_adapter()
        channel = _make_channel(adapter)

        kwargs = await _send_clarify(adapter, channel, metadata=None)

        assert "<@" not in kwargs["content"]
        assert "allowed_mentions" not in kwargs
        assert "embed" in kwargs
        assert isinstance(kwargs["view"], ClarifyChoiceView)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bogus",
        [
            "everyone",
            "<@266208171054333952>",   # already-formatted: would nest as <@<@…>>
            "266208171054333952 <@1>",
            "12345",                    # too short to be a snowflake
            "abc266208171054333952",
            None,
        ],
    )
    async def test_untrusted_shaped_ids_are_not_mentioned(self, bogus):
        adapter = _make_adapter()
        channel = _make_channel(adapter)

        kwargs = await _send_clarify(
            adapter, channel, metadata={"trigger_user_id": bogus}
        )

        assert "<@" not in kwargs["content"], kwargs["content"]
        assert "allowed_mentions" not in kwargs

    @pytest.mark.asyncio
    async def test_thread_routing_still_wins_over_chat_id(self):
        adapter = _make_adapter()
        channel = _make_channel(adapter)

        await _send_clarify(
            adapter,
            channel,
            metadata={"thread_id": "77", "trigger_user_id": TRIGGER_USER_ID},
        )

        adapter._client.get_channel.assert_called_once_with(77)
