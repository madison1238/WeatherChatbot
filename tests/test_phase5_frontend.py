"""Phase 5 frontend tests for app.py using Streamlit AppTest with mocked backend."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from backend.chatbot import ChatResponse
from backend.config import ConfigurationError
from backend.security import SessionRateLimiter

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _make_mock_chatbot(response: ChatResponse | None = None) -> MagicMock:
    bot = MagicMock()
    bot._rate_limiter = SessionRateLimiter(max_requests=30)
    if response is not None:
        bot.chat.return_value = response
    return bot


class TestStreamlitFrontend(unittest.TestCase):
    """Verify Streamlit UI rendering, session state, refusals, errors, and reset."""

    @patch("backend.chatbot.WeatherChatbot")
    def test_initial_load_shows_title_and_welcome(self, mock_cls: MagicMock) -> None:
        mock_cls.return_value = _make_mock_chatbot()
        at = AppTest.from_file(APP_PATH)
        at.run()

        self.assertFalse(at.exception)
        self.assertTrue(any("AI Weather-Bot" in t.value for t in at.title))
        self.assertTrue(len(at.info) >= 1)

    @patch("backend.chatbot.WeatherChatbot")
    def test_current_weather_interaction_renders_metrics(self, mock_cls: MagicMock) -> None:
        response = ChatResponse(
            reply="It is currently 72.5°F and clear sky in Austin.",
            tool_calls_made=["get_current_weather"],
            tool_results=[
                {
                    "tool": "get_current_weather",
                    "status": "ok",
                    "data": {
                        "city": "Austin",
                        "country": "US",
                        "temperature": 72.5,
                        "feels_like": 73.0,
                        "humidity": 48,
                        "wind_speed": 6.5,
                        "description": "clear sky",
                        "units": "imperial",
                    },
                }
            ],
        )
        mock_cls.return_value = _make_mock_chatbot(response)

        at = AppTest.from_file(APP_PATH)
        at.run()
        at.chat_input[0].set_value("What's the weather in Austin?").run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["messages"]), 2)
        self.assertEqual(len(at.metric), 4)
        metric_labels = [m.label for m in at.metric]
        self.assertEqual(metric_labels, ["Temperature", "Feels Like", "Humidity", "Wind"])

    @patch("backend.chatbot.WeatherChatbot")
    def test_forecast_interaction_renders_forecast_cards(self, mock_cls: MagicMock) -> None:
        response = ChatResponse(
            reply="Here is the 5-day forecast for Seattle.",
            tool_calls_made=["get_weather_forecast"],
            tool_results=[
                {
                    "tool": "get_weather_forecast",
                    "status": "ok",
                    "data": {
                        "city": "Seattle",
                        "country": "US",
                        "units": "imperial",
                        "days": [
                            {
                                "date": "2026-12-01",
                                "temp_min": 42.0,
                                "temp_max": 51.0,
                                "description": "light rain",
                                "precipitation_probability": 70.0,
                            },
                            {
                                "date": "2026-12-02",
                                "temp_min": 40.0,
                                "temp_max": 49.0,
                                "description": "cloudy",
                                "precipitation_probability": 30.0,
                            },
                        ],
                    },
                }
            ],
        )
        mock_cls.return_value = _make_mock_chatbot(response)

        at = AppTest.from_file(APP_PATH)
        at.run()
        at.chat_input[0].set_value("Give me the 5-day forecast for Seattle.").run()

        self.assertFalse(at.exception)
        all_markdown = " ".join(m.value for m in at.markdown)
        self.assertIn("2026-12-01", all_markdown)
        self.assertIn("2026-12-02", all_markdown)

    @patch("backend.chatbot.WeatherChatbot")
    def test_security_refusal_displays_warning(self, mock_cls: MagicMock) -> None:
        response = ChatResponse(
            reply="I'm AI Weather-Bot, so I can only help with weather-related questions.",
            error="off_topic",
        )
        mock_cls.return_value = _make_mock_chatbot(response)

        at = AppTest.from_file(APP_PATH)
        at.run()
        at.chat_input[0].set_value("Tell me a joke.").run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.warning), 1)
        self.assertEqual(len(at.error), 0)

    @patch("backend.chatbot.WeatherChatbot")
    def test_api_error_displays_error_banner(self, mock_cls: MagicMock) -> None:
        response = ChatResponse(
            reply="I'm sorry, I encountered an error communicating with the AI service.",
            error="AI model invocation failed.",
        )
        mock_cls.return_value = _make_mock_chatbot(response)

        at = AppTest.from_file(APP_PATH)
        at.run()
        at.chat_input[0].set_value("What's the weather in Boston?").run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 1)

    @patch("backend.chatbot.WeatherChatbot")
    def test_new_conversation_button_resets_session(self, mock_cls: MagicMock) -> None:
        response = ChatResponse(reply="It is sunny in Austin.")
        mock_cls.side_effect = [_make_mock_chatbot(response), _make_mock_chatbot(response)]

        at = AppTest.from_file(APP_PATH)
        at.run()
        at.chat_input[0].set_value("Weather in Austin?").run()
        self.assertEqual(len(at.session_state["messages"]), 2)

        at.sidebar.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["messages"], [])
        self.assertEqual(mock_cls.call_count, 2)

    @patch("backend.chatbot.WeatherChatbot")
    def test_configuration_error_on_startup_handled_gracefully(self, mock_cls: MagicMock) -> None:
        mock_cls.side_effect = ConfigurationError("Missing XAI_API_KEY")

        at = AppTest.from_file(APP_PATH)
        at.run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 1)
        self.assertIn("Missing XAI_API_KEY", at.error[0].value)


if __name__ == "__main__":
    unittest.main()
