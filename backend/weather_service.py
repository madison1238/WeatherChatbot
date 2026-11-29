"""OpenWeather API integration for current weather and 5-day forecasts.

Keeps HTTP communication, response normalization, and error handling separate
from LangChain orchestration and Streamlit UI code.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

import requests
from pydantic import BaseModel, ConfigDict

from backend.config import load_config

OPENWEATHER_CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
OPENWEATHER_FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"
DEFAULT_UNITS = "imperial"
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_FORECAST_DAYS = 5


class WeatherServiceError(Exception):
    """Base exception for OpenWeather API and response processing errors."""


class CityNotFoundError(WeatherServiceError):
    """Raised when the requested city is invalid or cannot be found."""


class WeatherAPIAuthError(WeatherServiceError):
    """Raised when OpenWeather API authentication fails."""


class WeatherNetworkError(WeatherServiceError):
    """Raised on network failures, timeouts, or connection errors."""


class WeatherResponseError(WeatherServiceError):
    """Raised when the OpenWeather API returns malformed or incomplete data."""


class CurrentWeather(BaseModel):
    """Normalized current weather conditions for a city."""

    model_config = ConfigDict(frozen=True)

    city: str
    country: str | None = None
    temperature: float
    feels_like: float
    humidity: int
    wind_speed: float
    description: str
    units: str = DEFAULT_UNITS


class DailyForecast(BaseModel):
    """Normalized daily weather summary aggregated from 3-hour forecast intervals."""

    model_config = ConfigDict(frozen=True)

    date: str
    temp_min: float
    temp_max: float
    description: str
    precipitation_probability: float | None = None


class WeatherForecast(BaseModel):
    """Normalized 5-day weather forecast for a city."""

    model_config = ConfigDict(frozen=True)

    city: str
    country: str | None = None
    units: str = DEFAULT_UNITS
    days: list[DailyForecast]


def _validate_city_name(city: str) -> str:
    """Validate and normalize a city name before sending an API request."""
    if not isinstance(city, str):
        raise CityNotFoundError("City name must be a text string.")
    cleaned = city.strip()
    if not cleaned:
        raise CityNotFoundError("City name must not be empty.")
    if len(cleaned) > 100:
        raise CityNotFoundError("City name is too long.")
    if any(ch in cleaned for ch in ("\n", "\r", "\x00")):
        raise CityNotFoundError("City name contains invalid characters.")
    return cleaned


def _get_openweather_api_key() -> str:
    """Retrieve the OpenWeather API key from validated application configuration."""
    config = load_config()
    return config.openweather_api_key.get_secret_value()


def _request_openweather(
    url: str,
    city: str,
    units: str = DEFAULT_UNITS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Perform a GET request to OpenWeather and return parsed JSON.

    Ensures API keys are never exposed in exception messages.
    """
    cleaned_city = _validate_city_name(city)
    api_key = _get_openweather_api_key()

    params = {
        "q": cleaned_city,
        "appid": api_key,
        "units": units,
    }

    try:
        response = requests.get(url, params=params, timeout=timeout)
    except requests.Timeout:
        raise WeatherNetworkError(
            "Weather service request timed out. Please try again."
        ) from None
    except requests.ConnectionError:
        raise WeatherNetworkError(
            "Unable to connect to the weather service. Please check your network connection."
        ) from None
    except requests.RequestException:
        raise WeatherNetworkError(
            "A network error occurred while contacting the weather service."
        ) from None

    if response.status_code == 404:
        raise CityNotFoundError(
            f"City '{cleaned_city}' was not found. Please check the city name and try again."
        )
    if response.status_code in (401, 403):
        raise WeatherAPIAuthError(
            "Weather service authentication failed. Please check the API configuration."
        )
    if response.status_code == 429:
        raise WeatherServiceError(
            "Weather service rate limit exceeded. Please try again shortly."
        )
    if not response.ok:
        raise WeatherServiceError(
            f"Weather service returned an unexpected error (HTTP {response.status_code})."
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise WeatherResponseError(
            "Weather service returned invalid JSON data."
        ) from exc

    if not isinstance(payload, dict):
        raise WeatherResponseError(
            "Weather service returned an unexpected response format."
        )

    return payload


def _extract_weather_description(weather_list: Any) -> str:
    """Extract a readable weather description from an OpenWeather weather array."""
    if not isinstance(weather_list, list) or not weather_list:
        raise WeatherResponseError("Weather description data is missing from the response.")
    first = weather_list[0]
    if not isinstance(first, dict):
        raise WeatherResponseError("Weather description entry has an invalid format.")
    description = first.get("description") or first.get("main")
    if not isinstance(description, str) or not description.strip():
        raise WeatherResponseError("Weather description is empty or invalid.")
    return description.strip()


def get_current_weather(
    city: str,
    *,
    units: str = DEFAULT_UNITS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> CurrentWeather:
    """Retrieve and normalize current weather conditions for a city.

    Args:
        city: City or location name (e.g., "Austin" or "London,UK").
        units: OpenWeather unit system ("imperial" by default for Fahrenheit and mph).
        timeout: HTTP request timeout in seconds.

    Returns:
        CurrentWeather with temperature, feels-like, humidity, wind speed, and description.
    """
    payload = _request_openweather(
        OPENWEATHER_CURRENT_URL,
        city=city,
        units=units,
        timeout=timeout,
    )

    try:
        main = payload["main"]
        wind = payload["wind"]
        if not isinstance(main, dict) or not isinstance(wind, dict):
            raise TypeError("Invalid nested structure")

        city_name = payload.get("name")
        if not isinstance(city_name, str) or not city_name.strip():
            raise WeatherResponseError("City name is missing from the weather response.")

        sys_info = payload.get("sys")
        country = (
            sys_info.get("country")
            if isinstance(sys_info, dict) and isinstance(sys_info.get("country"), str)
            else None
        )

        temperature = float(main["temp"])
        feels_like = float(main["feels_like"])
        humidity = int(main["humidity"])
        wind_speed = float(wind["speed"])
        description = _extract_weather_description(payload.get("weather"))
    except WeatherResponseError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise WeatherResponseError(
            "Current weather response is missing required fields or has invalid values."
        ) from exc

    return CurrentWeather(
        city=city_name.strip(),
        country=country,
        temperature=round(temperature, 1),
        feels_like=round(feels_like, 1),
        humidity=humidity,
        wind_speed=round(wind_speed, 1),
        description=description,
        units=units,
    )


def _entry_local_date(entry: dict[str, Any], timezone_offset: int) -> str:
    """Determine the local YYYY-MM-DD date string for a 3-hour forecast entry."""
    dt_val = entry.get("dt")
    if isinstance(dt_val, (int, float)):
        local_dt = datetime.fromtimestamp(float(dt_val) + timezone_offset, tz=timezone.utc)
        return local_dt.strftime("%Y-%m-%d")

    dt_txt = entry.get("dt_txt")
    if isinstance(dt_txt, str) and len(dt_txt) >= 10:
        return dt_txt[:10]

    raise WeatherResponseError("Forecast entry is missing timestamp information.")


def _aggregate_daily_forecasts(
    entries: list[dict[str, Any]],
    timezone_offset: int = 0,
    max_days: int = MAX_FORECAST_DAYS,
) -> list[DailyForecast]:
    """Aggregate 3-hour OpenWeather forecast entries into daily summaries."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for entry in entries:
        if not isinstance(entry, dict):
            raise WeatherResponseError("Forecast list contains an invalid entry.")
        date_str = _entry_local_date(entry, timezone_offset)
        grouped[date_str].append(entry)

    daily_summaries: list[DailyForecast] = []
    for date_str in sorted(grouped.keys())[:max_days]:
        day_entries = grouped[date_str]
        temp_mins: list[float] = []
        temp_maxs: list[float] = []
        descriptions: list[str] = []
        pops: list[float] = []

        for item in day_entries:
            try:
                main = item["main"]
                if not isinstance(main, dict):
                    raise TypeError("Invalid main block")
                t_min = float(main.get("temp_min", main["temp"]))
                t_max = float(main.get("temp_max", main["temp"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise WeatherResponseError(
                    "Forecast entry is missing temperature data."
                ) from exc

            temp_mins.append(t_min)
            temp_maxs.append(t_max)
            descriptions.append(_extract_weather_description(item.get("weather")))

            if "pop" in item and item["pop"] is not None:
                try:
                    pops.append(float(item["pop"]))
                except (TypeError, ValueError) as exc:
                    raise WeatherResponseError(
                        "Forecast entry has an invalid precipitation probability."
                    ) from exc

        representative_description = Counter(descriptions).most_common(1)[0][0]
        precip_pct = round(max(pops) * 100, 1) if pops else None

        daily_summaries.append(
            DailyForecast(
                date=date_str,
                temp_min=round(min(temp_mins), 1),
                temp_max=round(max(temp_maxs), 1),
                description=representative_description,
                precipitation_probability=precip_pct,
            )
        )

    return daily_summaries


def get_weather_forecast(
    city: str,
    *,
    units: str = DEFAULT_UNITS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> WeatherForecast:
    """Retrieve and aggregate a 5-day weather forecast for a city.

    Args:
        city: City or location name (e.g., "Austin" or "London,UK").
        units: OpenWeather unit system ("imperial" by default for Fahrenheit and mph).
        timeout: HTTP request timeout in seconds.

    Returns:
        WeatherForecast containing up to 5 daily forecast summaries.
    """
    payload = _request_openweather(
        OPENWEATHER_FORECAST_URL,
        city=city,
        units=units,
        timeout=timeout,
    )

    entries = payload.get("list")
    if not isinstance(entries, list) or not entries:
        raise WeatherResponseError(
            "Forecast data is missing or empty in the weather service response."
        )

    city_info = payload.get("city")
    if not isinstance(city_info, dict):
        raise WeatherResponseError("City metadata is missing from the forecast response.")

    city_name = city_info.get("name")
    if not isinstance(city_name, str) or not city_name.strip():
        raise WeatherResponseError("City name is missing from the forecast response.")

    country = (
        city_info.get("country")
        if isinstance(city_info.get("country"), str)
        else None
    )

    raw_tz = city_info.get("timezone", 0)
    try:
        timezone_offset = int(raw_tz) if raw_tz is not None else 0
    except (TypeError, ValueError):
        timezone_offset = 0

    days = _aggregate_daily_forecasts(entries, timezone_offset=timezone_offset)

    return WeatherForecast(
        city=city_name.strip(),
        country=country,
        units=units,
        days=days,
    )
