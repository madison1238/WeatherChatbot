"""Tests for Fahrenheit/Celsius unit selection and 5-day forecast temperature charts."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, SystemMessage
from streamlit.testing.v1 import AppTest

from app import _build_forecast_chart_df
from backend.chatbot import ChatResponse, WeatherChatbot
from backend.security import SessionRateLimiter
from backend.weather_service import CurrentWeather, DailyForecast, WeatherForecast

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class FakeUnitsLLM:
    """Deterministic fake LLM capturing SystemMessage and driving tool calls."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[object]] = []

    def bind_tools(self, _tools: list[object]) -> FakeUnitsLLM:
        return self

    def invoke(self, messages: list[object]) -> AIMessage:
        self.calls.append(list(messages))
        return self._responses.pop(0)


class TestBackendUnitPropagation(unittest.TestCase):
    """Verify selected units flow reliably from WeatherChatbot to weather_service."""

    @patch("backend.tools.fetch_current_weather")
    def test_current_weather_uses_imperial_by_default(self, mock_fetch: MagicMock) -> None:
        mock_fetch.return_value = CurrentWeather(
            city="Austin",
            country="US",
            temperature=75.0,
            feels_like=76.0,
            humidity=45,
            wind_speed=8.0,
            description="clear sky",
            units="imperial",
        )
        llm = FakeUnitsLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_current_weather",
                            "args": {"city": "Austin"},
                            "id": "c1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="75.0°F in Austin."),
            ]
        )

        bot = WeatherChatbot(llm=llm)
        resp = bot.chat("What's the weather in Austin?", units="imperial")

        mock_fetch.assert_called_once_with("Austin")
        self.assertEqual(resp.tool_results[0]["data"]["units"], "imperial")

    @patch("backend.tools.fetch_current_weather")
    def test_current_weather_uses_metric_when_selected(self, mock_fetch: MagicMock) -> None:
        mock_fetch.return_value = CurrentWeather(
            city="Austin",
            country="US",
            temperature=23.9,
            feels_like=24.4,
            humidity=45,
            wind_speed=3.6,
            description="clear sky",
            units="metric",
        )
        llm = FakeUnitsLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_current_weather",
                            "args": {"city": "Austin"},
                            "id": "c2",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="23.9°C in Austin."),
            ]
        )

        bot = WeatherChatbot(llm=llm)
        resp = bot.chat("What's the weather in Austin?", units="metric")

        mock_fetch.assert_called_once_with("Austin", units="metric")
        self.assertEqual(resp.tool_results[0]["data"]["units"], "metric")
        sys_msg = llm.calls[0][0]
        self.assertIsInstance(sys_msg, SystemMessage)
        self.assertIn("Celsius", sys_msg.content)

    @patch("backend.tools.fetch_weather_forecast")
    def test_forecast_uses_metric_when_selected(self, mock_fetch: MagicMock) -> None:
        mock_fetch.return_value = WeatherForecast(
            city="Seattle",
            country="US",
            units="metric",
            days=[
                DailyForecast(
                    date="2026-12-01",
                    temp_min=5.5,
                    temp_max=10.5,
                    description="light rain",
                    precipitation_probability=70.0,
                )
            ],
        )
        llm = FakeUnitsLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_weather_forecast",
                            "args": {"city": "Seattle"},
                            "id": "c3",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Seattle forecast: 5.5°C to 10.5°C."),
            ]
        )

        bot = WeatherChatbot(llm=llm)
        resp = bot.chat("5-day forecast for Seattle", units="metric")

        mock_fetch.assert_called_once_with("Seattle", units="metric")
        self.assertEqual(resp.tool_results[0]["data"]["units"], "metric")


class TestForecastChartAndFrontendUnits(unittest.TestCase):
    """Verify chart data construction and Streamlit unit selector behavior."""

    def test_build_forecast_chart_df_reflects_high_and_low_temps(self) -> None:
        days = [
            {"date": "2026-12-01", "temp_min": 40.0, "temp_max": 55.0},
            {"date": "2026-12-02", "temp_min": 42.5, "temp_max": 58.0},
        ]
        df = _build_forecast_chart_df(days)

        self.assertEqual(list(df.columns), ["Date", "Series", "Temperature"])
        self.assertEqual(len(df), 4)
        highs = df[df["Series"] == "High"]["Temperature"].tolist()
        lows = df[df["Series"] == "Low"]["Temperature"].tolist()
        self.assertEqual(highs, [55.0, 58.0])
        self.assertEqual(lows, [40.0, 42.5])

    @patch("backend.chatbot.WeatherChatbot")
    def test_unit_selector_defaults_to_fahrenheit_and_preserves_history(
        self, mock_cls: MagicMock
    ) -> None:
        bot = MagicMock()
        bot._rate_limiter = SessionRateLimiter(max_requests=20)
        bot.chat.side_effect = [
            ChatResponse(
                reply="It is 75.0°F in Austin.",
                tool_calls_made=["get_current_weather"],
                tool_results=[
                    {
                        "tool": "get_current_weather",
                        "status": "ok",
                        "data": {
                            "city": "Austin",
                            "country": "US",
                            "temperature": 75.0,
                            "feels_like": 75.5,
                            "humidity": 40,
                            "wind_speed": 7.0,
                            "description": "clear sky",
                            "units": "imperial",
                        },
                    }
                ],
            ),
            ChatResponse(
                reply="It is 23.9°C in Austin.",
                tool_calls_made=["get_current_weather"],
                tool_results=[
                    {
                        "tool": "get_current_weather",
                        "status": "ok",
                        "data": {
                            "city": "Austin",
                            "country": "US",
                            "temperature": 23.9,
                            "feels_like": 24.2,
                            "humidity": 40,
                            "wind_speed": 3.1,
                            "description": "clear sky",
                            "units": "metric",
                        },
                    }
                ],
            ),
        ]
        mock_cls.return_value = bot

        at = AppTest.from_file(APP_PATH)
        at.run()

        self.assertEqual(at.sidebar.radio[0].value, "Fahrenheit (°F)")

        at.chat_input[0].set_value("Weather in Austin?").run()
        self.assertEqual(len(at.session_state["messages"]), 2)
        self.assertEqual(bot.chat.call_args.kwargs["units"], "imperial")
        self.assertIn("°F", at.metric[0].value)

        # Switch to Celsius and confirm history is preserved
        at.sidebar.radio[0].set_value("Celsius (°C)").run()
        self.assertEqual(len(at.session_state["messages"]), 2)

        at.chat_input[0].set_value("What about now?").run()
        self.assertEqual(len(at.session_state["messages"]), 4)
        self.assertEqual(bot.chat.call_args.kwargs["units"], "metric")
        self.assertIn("°C", at.metric[-4].value)
        self.assertIn("m/s", at.metric[-1].value)

    @patch("streamlit.altair_chart")
    @patch("backend.chatbot.WeatherChatbot")
    def test_forecast_renders_temperature_trend_chart(
        self, mock_cls: MagicMock, mock_altair_chart: MagicMock
    ) -> None:
        bot = MagicMock()
        bot._rate_limiter = SessionRateLimiter(max_requests=20)
        bot.chat.return_value = ChatResponse(
            reply="Here is the 5-day forecast for Seattle.",
            tool_calls_made=["get_weather_forecast"],
            tool_results=[
                {
                    "tool": "get_weather_forecast",
                    "status": "ok",
                    "data": {
                        "city": "Seattle",
                        "country": "US",
                        "units": "metric",
                        "days": [
                            {
                                "date": f"2026-12-0{i}",
                                "temp_min": 5.0 + i,
                                "temp_max": 10.0 + i,
                                "description": "cloudy",
                                "precipitation_probability": 30.0,
                            }
                            for i in range(1, 6)
                        ],
                    },
                }
            ],
        )
        mock_cls.return_value = bot

        at = AppTest.from_file(APP_PATH)
        at.run()
        at.sidebar.radio[0].set_value("Celsius (°C)").run()
        at.chat_input[0].set_value("5-day forecast for Seattle").run()

        self.assertFalse(at.exception)
        self.assertGreaterEqual(mock_altair_chart.call_count, 1)
        chart_obj = mock_altair_chart.call_args.args[0]
        chart_dict = chart_obj.to_dict()
        self.assertEqual(chart_dict["title"], "5-Day Temperature Trend (°C)")
        all_markdown = " ".join(m.value for m in at.markdown)
        self.assertIn("°C", all_markdown)


if __name__ == "__main__":
    unittest.main()
