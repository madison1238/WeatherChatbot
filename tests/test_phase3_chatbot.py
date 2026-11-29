"""Phase 3 unit tests for LangChain tools and Grok 4.7 orchestration."""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_xai import ChatXAI
from pydantic import SecretStr, ValidationError

from backend.chatbot import (
    MODEL_NAME,
    SYSTEM_PROMPT,
    ChatResponse,
    WeatherChatbot,
    create_grok_model,
)
from backend.config import AppConfig
from backend.tools import (
    AUTHORIZED_TOOLS,
    TOOL_REGISTRY,
    get_current_weather,
    get_weather_forecast,
)
from backend.weather_service import (
    CityNotFoundError,
    CurrentWeather,
    DailyForecast,
    WeatherForecast,
)

FAKE_CONFIG = AppConfig(
    xai_api_key=SecretStr("dummy-xai-key-never-exposed"),
    openweather_api_key=SecretStr("dummy-openweather-key-never-exposed"),
)


class FakeBoundLLM:
    """Deterministic fake LLM for testing the LangChain tool-calling loop."""

    def __init__(self, responses: list[AIMessage] | Exception) -> None:
        self._responses = responses
        self.calls: list[list[object]] = []
        self.bound_tools: list[object] = []

    def bind_tools(self, tools: list[object]) -> FakeBoundLLM:
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[object]) -> AIMessage:
        self.calls.append(list(messages))
        if isinstance(self._responses, Exception):
            raise self._responses
        return self._responses.pop(0)


class TestGrokModelInitialization(unittest.TestCase):
    """Verify Grok 4.7 model initialization via backend.config."""

    @patch("backend.chatbot.load_config", return_value=FAKE_CONFIG)
    def test_create_grok_model_uses_grok_4_7_and_config_key(
        self, mock_load_config: MagicMock
    ) -> None:
        model = create_grok_model()
        mock_load_config.assert_called_once()
        self.assertIsInstance(model, ChatXAI)
        self.assertEqual(model.model_name, MODEL_NAME)
        self.assertEqual(MODEL_NAME, "grok-4.7")


class TestWeatherTools(unittest.TestCase):
    """Verify authorized LangChain tools independently."""

    def test_only_two_authorized_tools_registered(self) -> None:
        names = [t.name for t in AUTHORIZED_TOOLS]
        self.assertEqual(names, ["get_current_weather", "get_weather_forecast"])
        self.assertEqual(set(TOOL_REGISTRY.keys()), set(names))

    @patch("backend.tools.fetch_current_weather")
    def test_get_current_weather_tool_success(self, mock_fetch: MagicMock) -> None:
        mock_fetch.return_value = CurrentWeather(
            city="Austin",
            country="US",
            temperature=72.5,
            feels_like=73.0,
            humidity=50,
            wind_speed=6.2,
            description="clear sky",
            units="imperial",
        )

        raw = get_current_weather.invoke({"city": "  Austin  "})
        payload = json.loads(raw)

        mock_fetch.assert_called_once_with("Austin")
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["data"]["city"], "Austin")
        self.assertEqual(payload["data"]["temperature"], 72.5)

    @patch("backend.tools.fetch_weather_forecast")
    def test_get_weather_forecast_tool_success(self, mock_fetch: MagicMock) -> None:
        mock_fetch.return_value = WeatherForecast(
            city="Seattle",
            country="US",
            units="imperial",
            days=[
                DailyForecast(
                    date="2026-12-01",
                    temp_min=42.0,
                    temp_max=51.0,
                    description="light rain",
                    precipitation_probability=70.0,
                )
            ],
        )

        raw = get_weather_forecast.invoke({"city": "Seattle"})
        payload = json.loads(raw)

        mock_fetch.assert_called_once_with("Seattle")
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["data"]["city"], "Seattle")
        self.assertEqual(len(payload["data"]["days"]), 1)

    @patch("backend.tools.fetch_current_weather")
    def test_tool_handles_weather_service_error(self, mock_fetch: MagicMock) -> None:
        mock_fetch.side_effect = CityNotFoundError("City 'Nowhere' was not found.")
        raw = get_current_weather.invoke({"city": "Nowhere"})
        payload = json.loads(raw)

        self.assertEqual(payload["status"], "error")
        self.assertIn("Nowhere", payload["error"])

    def test_tool_rejects_empty_city_argument(self) -> None:
        with self.assertRaises(ValidationError):
            get_current_weather.invoke({"city": "   "})


class TestWeatherChatbotOrchestration(unittest.TestCase):
    """Verify WeatherChatbot tool calling, follow-up context, and error handling."""

    @patch("backend.tools.fetch_current_weather")
    def test_current_weather_tool_workflow(self, mock_fetch: MagicMock) -> None:
        mock_fetch.return_value = CurrentWeather(
            city="Austin",
            country="US",
            temperature=70.0,
            feels_like=69.5,
            humidity=45,
            wind_speed=5.0,
            description="sunny",
            units="imperial",
        )

        fake_llm = FakeBoundLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_current_weather",
                            "args": {"city": "Austin"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="It is currently 70.0°F and sunny in Austin."),
            ]
        )

        bot = WeatherChatbot(llm=fake_llm)
        response = bot.chat("What's the weather in Austin right now?")

        self.assertIsInstance(response, ChatResponse)
        self.assertEqual(len(fake_llm.bound_tools), 2)
        self.assertEqual(response.tool_calls_made, ["get_current_weather"])
        self.assertEqual(len(response.tool_results), 1)
        self.assertEqual(response.tool_results[0]["status"], "ok")
        self.assertIn("70.0°F", response.reply)
        self.assertIsNone(response.error)

        # Verify ToolMessage was passed back to the model on the second call
        second_call_msgs = fake_llm.calls[1]
        self.assertIsInstance(second_call_msgs[0], SystemMessage)
        self.assertEqual(second_call_msgs[0].content, SYSTEM_PROMPT)
        self.assertTrue(any(isinstance(m, ToolMessage) for m in second_call_msgs))

    @patch("backend.tools.fetch_weather_forecast")
    def test_forecast_tool_workflow(self, mock_fetch: MagicMock) -> None:
        mock_fetch.return_value = WeatherForecast(
            city="Chicago",
            country="US",
            units="imperial",
            days=[
                DailyForecast(
                    date="2026-12-01",
                    temp_min=30.0,
                    temp_max=39.0,
                    description="cloudy",
                    precipitation_probability=20.0,
                )
            ],
        )

        fake_llm = FakeBoundLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_weather_forecast",
                            "args": {"city": "Chicago"},
                            "id": "call_2",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Chicago's 5-day forecast starts cloudy with a high of 39°F."),
            ]
        )

        bot = WeatherChatbot(llm=fake_llm)
        response = bot.chat("Give me the 5-day forecast for Chicago.")

        self.assertEqual(response.tool_calls_made, ["get_weather_forecast"])
        self.assertIn("Chicago", response.reply)
        self.assertIsNone(response.error)

    def test_follow_up_conversation_context_preserved(self) -> None:
        fake_llm = FakeBoundLLM(
            [AIMessage(content="Yes, you should bring an umbrella for Seattle tomorrow.")]
        )
        history = [
            {"role": "user", "content": "What is the forecast for Seattle?"},
            {"role": "assistant", "content": "Seattle will have light rain tomorrow."},
        ]

        bot = WeatherChatbot(llm=fake_llm)
        response = bot.chat("Should I bring an umbrella?", history=history)

        self.assertIn("umbrella", response.reply)
        sent_messages = fake_llm.calls[0]
        self.assertIsInstance(sent_messages[0], SystemMessage)
        self.assertIsInstance(sent_messages[1], HumanMessage)
        self.assertEqual(sent_messages[1].content, "What is the forecast for Seattle?")
        self.assertIsInstance(sent_messages[2], AIMessage)
        self.assertIsInstance(sent_messages[3], HumanMessage)
        self.assertEqual(sent_messages[3].content, "Should I bring an umbrella?")

    def test_unauthorized_tool_call_is_rejected(self) -> None:
        fake_llm = FakeBoundLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "run_shell_command",
                            "args": {"cmd": "ls"},
                            "id": "call_bad",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="I can only help with weather information."),
            ]
        )

        bot = WeatherChatbot(llm=fake_llm)
        response = bot.chat("What is the weather in Austin?")

        self.assertEqual(response.tool_calls_made, ["run_shell_command"])
        self.assertEqual(response.tool_results, [])
        tool_msg = next(m for m in fake_llm.calls[1] if isinstance(m, ToolMessage))
        self.assertIn("not authorized", tool_msg.content)

    def test_llm_failure_is_handled_gracefully(self) -> None:
        fake_llm = FakeBoundLLM(RuntimeError("xAI service unavailable"))
        bot = WeatherChatbot(llm=fake_llm)

        response = bot.chat("What's the weather in Boston?")

        self.assertIsNotNone(response.error)
        self.assertIn("error", response.reply.lower())

    @patch("backend.tools.fetch_current_weather")
    def test_tool_execution_limit_enforced(self, mock_fetch: MagicMock) -> None:
        mock_fetch.return_value = CurrentWeather(
            city="Austin",
            country="US",
            temperature=70.0,
            feels_like=70.0,
            humidity=40,
            wind_speed=4.0,
            description="clear sky",
            units="imperial",
        )
        cities = ["Austin", "Dallas", "Houston", "Denver"]
        infinite_tool_calls = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_current_weather",
                        "args": {"city": city},
                        "id": f"call_{i}",
                        "type": "tool_call",
                    }
                ],
            )
            for i, city in enumerate(cities)
        ]

        bot = WeatherChatbot(llm=FakeBoundLLM(infinite_tool_calls), max_tool_calls=2)
        response = bot.chat("Compare weather in Austin, Dallas, Houston, and Denver")

        self.assertEqual(len(response.tool_calls_made), 2)
        self.assertEqual(response.error, "Tool execution limit reached.")


if __name__ == "__main__":
    unittest.main()
