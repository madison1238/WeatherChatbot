"""Phase 2 unit tests for backend/weather_service.py using mocked HTTP responses."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import requests
from pydantic import SecretStr

from backend.config import AppConfig
from backend.weather_service import (
    CityNotFoundError,
    CurrentWeather,
    WeatherAPIAuthError,
    WeatherForecast,
    WeatherNetworkError,
    WeatherResponseError,
    get_current_weather,
    get_weather_forecast,
)

FAKE_CONFIG = AppConfig(
    xai_api_key=SecretStr("dummy-xai-key-never-exposed"),
    openweather_api_key=SecretStr("dummy-openweather-key-never-exposed"),
)


def _mock_response(
    status_code: int = 200,
    json_data: object = None,
    json_error: Exception | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    if json_error is not None:
        resp.json.side_effect = json_error
    else:
        resp.json.return_value = json_data
    return resp


class TestCurrentWeather(unittest.TestCase):
    """Tests for get_current_weather."""

    @patch("backend.weather_service.load_config", return_value=FAKE_CONFIG)
    @patch("backend.weather_service.requests.get")
    def test_get_current_weather_success(
        self, mock_get: MagicMock, _mock_cfg: MagicMock
    ) -> None:
        mock_get.return_value = _mock_response(
            200,
            {
                "name": "Austin",
                "sys": {"country": "US"},
                "main": {
                    "temp": 74.26,
                    "feels_like": 75.04,
                    "humidity": 55,
                },
                "wind": {"speed": 8.47},
                "weather": [{"description": "clear sky", "main": "Clear"}],
            },
        )

        result = get_current_weather("Austin")

        self.assertIsInstance(result, CurrentWeather)
        self.assertEqual(result.city, "Austin")
        self.assertEqual(result.country, "US")
        self.assertEqual(result.temperature, 74.3)
        self.assertEqual(result.feels_like, 75.0)
        self.assertEqual(result.humidity, 55)
        self.assertEqual(result.wind_speed, 8.5)
        self.assertEqual(result.description, "clear sky")
        self.assertEqual(result.units, "imperial")

        _, kwargs = mock_get.call_args
        self.assertEqual(kwargs["params"]["q"], "Austin")
        self.assertEqual(kwargs["params"]["units"], "imperial")

    @patch("backend.weather_service.load_config", return_value=FAKE_CONFIG)
    @patch("backend.weather_service.requests.get")
    def test_invalid_city_404(
        self, mock_get: MagicMock, _mock_cfg: MagicMock
    ) -> None:
        mock_get.return_value = _mock_response(404, {"cod": "404", "message": "city not found"})

        with self.assertRaises(CityNotFoundError) as ctx:
            get_current_weather("NoSuchCityXYZ")

        self.assertIn("NoSuchCityXYZ", str(ctx.exception))
        self.assertNotIn("dummy-openweather-key-never-exposed", str(ctx.exception))

    def test_empty_city_raises_city_not_found(self) -> None:
        with self.assertRaises(CityNotFoundError):
            get_current_weather("   ")

    @patch("backend.weather_service.load_config", return_value=FAKE_CONFIG)
    @patch("backend.weather_service.requests.get")
    def test_api_auth_failure_does_not_leak_key(
        self, mock_get: MagicMock, _mock_cfg: MagicMock
    ) -> None:
        mock_get.return_value = _mock_response(401, {"cod": 401, "message": "Invalid API key"})

        with self.assertRaises(WeatherAPIAuthError) as ctx:
            get_current_weather("Austin")

        self.assertNotIn("dummy-openweather-key-never-exposed", str(ctx.exception))

    @patch("backend.weather_service.load_config", return_value=FAKE_CONFIG)
    @patch("backend.weather_service.requests.get")
    def test_timeout_raises_network_error_without_leaking_key(
        self, mock_get: MagicMock, _mock_cfg: MagicMock
    ) -> None:
        mock_get.side_effect = requests.Timeout(
            "Timeout for url https://api.openweathermap.org/data/2.5/weather?appid=dummy-openweather-key-never-exposed"
        )

        with self.assertRaises(WeatherNetworkError) as ctx:
            get_current_weather("Austin")

        self.assertIn("timed out", str(ctx.exception).lower())
        self.assertNotIn("dummy-openweather-key-never-exposed", str(ctx.exception))

    @patch("backend.weather_service.load_config", return_value=FAKE_CONFIG)
    @patch("backend.weather_service.requests.get")
    def test_connection_error_raises_network_error(
        self, mock_get: MagicMock, _mock_cfg: MagicMock
    ) -> None:
        mock_get.side_effect = requests.ConnectionError("Connection refused")

        with self.assertRaises(WeatherNetworkError) as ctx:
            get_current_weather("Austin")

        self.assertNotIn("dummy-openweather-key-never-exposed", str(ctx.exception))

    @patch("backend.weather_service.load_config", return_value=FAKE_CONFIG)
    @patch("backend.weather_service.requests.get")
    def test_malformed_json_raises_response_error(
        self, mock_get: MagicMock, _mock_cfg: MagicMock
    ) -> None:
        mock_get.return_value = _mock_response(200, json_error=ValueError("No JSON"))

        with self.assertRaises(WeatherResponseError):
            get_current_weather("Austin")

    @patch("backend.weather_service.load_config", return_value=FAKE_CONFIG)
    @patch("backend.weather_service.requests.get")
    def test_missing_fields_raises_response_error(
        self, mock_get: MagicMock, _mock_cfg: MagicMock
    ) -> None:
        mock_get.return_value = _mock_response(200, {"name": "Austin", "main": {}})

        with self.assertRaises(WeatherResponseError):
            get_current_weather("Austin")


class TestWeatherForecast(unittest.TestCase):
    """Tests for get_weather_forecast and daily aggregation."""

    @patch("backend.weather_service.load_config", return_value=FAKE_CONFIG)
    @patch("backend.weather_service.requests.get")
    def test_get_weather_forecast_aggregates_five_days(
        self, mock_get: MagicMock, _mock_cfg: MagicMock
    ) -> None:
        base_dt = int(datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc).timestamp())
        entries = []
        # Create 6 days of 3-hour entries (2 entries per day) to verify 5-day cap and aggregation
        for day_idx in range(6):
            day_ts = base_dt + day_idx * 86400
            entries.append(
                {
                    "dt": day_ts,
                    "main": {"temp": 60.0 + day_idx, "temp_min": 55.0 + day_idx, "temp_max": 64.0 + day_idx},
                    "weather": [{"description": "light rain" if day_idx == 1 else "clear sky"}],
                    "pop": 0.2 if day_idx == 1 else 0.0,
                }
            )
            entries.append(
                {
                    "dt": day_ts + 10800,
                    "main": {"temp": 68.0 + day_idx, "temp_min": 62.0 + day_idx, "temp_max": 72.0 + day_idx},
                    "weather": [{"description": "light rain" if day_idx == 1 else "few clouds"}],
                    "pop": 0.65 if day_idx == 1 else 0.1,
                }
            )

        mock_get.return_value = _mock_response(
            200,
            {
                "city": {"name": "Seattle", "country": "US", "timezone": 0},
                "list": entries,
            },
        )

        forecast = get_weather_forecast("Seattle")

        self.assertIsInstance(forecast, WeatherForecast)
        self.assertEqual(forecast.city, "Seattle")
        self.assertEqual(forecast.country, "US")
        self.assertEqual(forecast.units, "imperial")
        self.assertEqual(len(forecast.days), 5)

        day_0 = forecast.days[0]
        self.assertEqual(day_0.date, "2026-12-01")
        self.assertEqual(day_0.temp_min, 55.0)
        self.assertEqual(day_0.temp_max, 72.0)
        self.assertEqual(day_0.precipitation_probability, 10.0)

        day_1 = forecast.days[1]
        self.assertEqual(day_1.date, "2026-12-02")
        self.assertEqual(day_1.description, "light rain")
        self.assertEqual(day_1.precipitation_probability, 65.0)

    @patch("backend.weather_service.load_config", return_value=FAKE_CONFIG)
    @patch("backend.weather_service.requests.get")
    def test_forecast_without_pop_field(
        self, mock_get: MagicMock, _mock_cfg: MagicMock
    ) -> None:
        base_dt = int(datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc).timestamp())
        mock_get.return_value = _mock_response(
            200,
            {
                "city": {"name": "Denver", "country": "US", "timezone": 0},
                "list": [
                    {
                        "dt": base_dt,
                        "main": {"temp": 45.0, "temp_min": 40.0, "temp_max": 50.0},
                        "weather": [{"description": "clear sky"}],
                    }
                ],
            },
        )

        forecast = get_weather_forecast("Denver")
        self.assertEqual(len(forecast.days), 1)
        self.assertIsNone(forecast.days[0].precipitation_probability)

    @patch("backend.weather_service.load_config", return_value=FAKE_CONFIG)
    @patch("backend.weather_service.requests.get")
    def test_forecast_empty_list_raises_response_error(
        self, mock_get: MagicMock, _mock_cfg: MagicMock
    ) -> None:
        mock_get.return_value = _mock_response(
            200,
            {"city": {"name": "Austin", "country": "US"}, "list": []},
        )

        with self.assertRaises(WeatherResponseError):
            get_weather_forecast("Austin")


if __name__ == "__main__":
    unittest.main()
