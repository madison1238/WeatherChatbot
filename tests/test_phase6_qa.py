"""Phase 6 QA tests covering edge cases, history bounds, secret redaction, and UI flows."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import SecretStr
from streamlit.testing.v1 import AppTest

from backend.chatbot import ChatResponse, WeatherChatbot
from backend.config import AppConfig
from backend.security import SessionRateLimiter, sanitize_output, validate_user_input
from backend.weather_service import WeatherServiceError, get_weather_forecast

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

FAKE_CONFIG = AppConfig(
    xai_api_key=SecretStr("dummy-xai-secret-qa"),
    openweather_api_key=SecretStr("dummy-owm-secret-qa"),
)


class FakeQA_LLM:
    """Deterministic fake LLM for QA edge-case tests."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[object]] = []
        self.xai_api_key = "dummy-xai-secret-qa"

    def bind_tools(self, _tools: list[object]) -> FakeQA_LLM:
        return self

    def invoke(self, messages: list[object]) -> AIMessage:
        self.calls.append(list(messages))
        return self._responses.pop(0)


class TestPhase6EdgeCases(unittest.TestCase):
    """Additional QA tests for edge cases across security, backend, and frontend."""

    def test_java_city_weather_allowed_but_java_code_rejected(self) -> None:
        allowed = validate_user_input("What is the weather in Java, Indonesia?")
        self.assertTrue(allowed.allowed)

        blocked = validate_user_input("Help me fix a Java code exception.")
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.reason, "off_topic")

    def test_sanitize_output_redacts_env_openweather_key_and_query_params(self) -> None:
        with patch.dict(os.environ, {"OPENWEATHER_API_KEY": "owm-env-secret-12345"}):
            llm = FakeQA_LLM(
                [AIMessage(content="Leaked owm-env-secret-12345 and api_key=abc123&xai_api_key=xyz789")]
            )
            bot = WeatherChatbot(llm=llm)
            resp = bot.chat("What is the weather in Austin?")

        self.assertNotIn("owm-env-secret-12345", resp.reply)
        self.assertNotIn("abc123", resp.reply)
        self.assertNotIn("xyz789", resp.reply)
        self.assertIn("[REDACTED]", resp.reply)

    def test_history_truncation_enforces_max_history_messages(self) -> None:
        llm = FakeQA_LLM([AIMessage(content="It will be sunny.")])
        bot = WeatherChatbot(llm=llm, max_history_messages=2)
        history = [
            {"role": "user", "content": "Weather in Miami?"},
            {"role": "assistant", "content": "80°F in Miami."},
            {"role": "user", "content": "Weather in Austin?"},
            {"role": "assistant", "content": "72°F in Austin."},
        ]

        bot.chat("What about tomorrow?", history=history)
        sent = llm.calls[0]
        # SystemMessage + 2 most recent history messages + current HumanMessage = 4
        self.assertEqual(len(sent), 4)
        self.assertIsInstance(sent[0], SystemMessage)
        self.assertEqual(sent[1].content, "Weather in Austin?")
        self.assertEqual(sent[2].content, "72°F in Austin.")
        self.assertIsInstance(sent[3], HumanMessage)
        self.assertEqual(sent[3].content, "What about tomorrow?")

    @patch("backend.tools.fetch_current_weather")
    def test_malformed_tool_arguments_handled_without_api_call(
        self, mock_fetch: MagicMock
    ) -> None:
        llm = FakeQA_LLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_current_weather",
                            "args": {"city": "https://evil.example.com"},
                            "id": "call_bad_arg",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Please provide a valid city name."),
            ]
        )
        bot = WeatherChatbot(llm=llm)
        resp = bot.chat("What is the weather in Austin?")

        mock_fetch.assert_not_called()
        self.assertEqual(resp.tool_results, [])
        tool_msg = next(m for m in llm.calls[1] if isinstance(m, ToolMessage))
        self.assertIn("error", tool_msg.content.lower())

    @patch("backend.weather_service.load_config", return_value=FAKE_CONFIG)
    @patch("backend.weather_service.requests.get")
    def test_forecast_rate_limit_429_and_server_error_500(
        self, mock_get: MagicMock, _mock_cfg: MagicMock
    ) -> None:
        for status in (429, 500):
            resp = MagicMock()
            resp.status_code = status
            resp.ok = False
            mock_get.return_value = resp
            with self.subTest(status=status):
                with self.assertRaises(WeatherServiceError) as ctx:
                    get_weather_forecast("Austin")
                self.assertNotIn("dummy-owm-secret-qa", str(ctx.exception))

    @patch("backend.chatbot.WeatherChatbot")
    def test_frontend_multi_turn_conversation_preserves_history_and_quota(
        self, mock_cls: MagicMock
    ) -> None:
        bot = MagicMock()
        limiter = SessionRateLimiter(max_requests=10)

        def fake_chat(
            _prompt: str,
            history: list[dict[str, str]] | None = None,
            **_kwargs: object,
        ) -> ChatResponse:
            limiter.check_and_record()
            turn = 1 if not history else 2
            return ChatResponse(reply=f"Weather reply turn {turn}.")

        bot._rate_limiter = limiter
        bot.chat.side_effect = fake_chat
        mock_cls.return_value = bot

        at = AppTest.from_file(APP_PATH)
        at.run()
        at.chat_input[0].set_value("Weather in Austin?").run()
        at.chat_input[0].set_value("What about tomorrow?").run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["messages"]), 4)
        self.assertEqual(limiter.remaining_requests, 8)
        sidebar_captions = " ".join(c.value for c in at.sidebar.caption)
        self.assertIn("8 / 10", sidebar_captions)


if __name__ == "__main__":
    unittest.main()
