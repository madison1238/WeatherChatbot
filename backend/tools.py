"""Authorized LangChain weather tools for the AI Weather-Bot.

Exposes only the two authorized weather operations (`get_current_weather` and
`get_weather_forecast`), delegating all OpenWeather API communication to
`backend.weather_service`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import json

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, field_validator

from backend.weather_service import (
    DEFAULT_UNITS,
    WeatherServiceError,
    get_current_weather as fetch_current_weather,
    get_weather_forecast as fetch_weather_forecast,
)

_weather_units_var: ContextVar[str] = ContextVar("weather_units", default=DEFAULT_UNITS)


def normalize_units(units: str | None) -> str:
    """Normalize a requested unit system to 'imperial' or 'metric'."""
    if isinstance(units, str) and units.strip().lower() == "metric":
        return "metric"
    return "imperial"


def get_weather_units() -> str:
    """Return the active unit system for weather tool calls."""
    return _weather_units_var.get()


@contextmanager
def weather_units_context(units: str | None) -> Iterator[str]:
    """Temporarily set the unit system used by weather tools in the current context."""
    normalized = normalize_units(units)
    token = _weather_units_var.set(normalized)
    try:
        yield normalized
    finally:
        _weather_units_var.reset(token)


class CityWeatherInput(BaseModel):
    """Validated input schema for weather tool calls."""

    city: str = Field(
        ...,
        description="City or location name, e.g., 'Austin' or 'London,UK'.",
    )

    @field_validator("city")
    @classmethod
    def validate_city(cls, value: str) -> str:
        """Ensure city is a clean, non-empty location string."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("City name must not be empty.")
        if len(cleaned) > 100:
            raise ValueError("City name must be 100 characters or fewer.")
        if any(ch in cleaned for ch in ("\n", "\r", "\x00")):
            raise ValueError("City name contains invalid characters.")
        return cleaned


@tool("get_current_weather", args_schema=CityWeatherInput)
def get_current_weather(city: str) -> str:
    """Retrieve live current weather conditions for a given city."""
    units = get_weather_units()
    try:
        weather = (
            fetch_current_weather(city)
            if units == DEFAULT_UNITS
            else fetch_current_weather(city, units=units)
        )
        return json.dumps(
            {"status": "ok", "data": weather.model_dump()},
            indent=2,
        )
    except WeatherServiceError as exc:
        return json.dumps(
            {"status": "error", "error": str(exc)},
            indent=2,
        )


@tool("get_weather_forecast", args_schema=CityWeatherInput)
def get_weather_forecast(city: str) -> str:
    """Retrieve a 5-day daily weather forecast summary for a given city."""
    units = get_weather_units()
    try:
        forecast = (
            fetch_weather_forecast(city)
            if units == DEFAULT_UNITS
            else fetch_weather_forecast(city, units=units)
        )
        return json.dumps(
            {"status": "ok", "data": forecast.model_dump()},
            indent=2,
        )
    except WeatherServiceError as exc:
        return json.dumps(
            {"status": "error", "error": str(exc)},
            indent=2,
        )


AUTHORIZED_TOOLS: list[BaseTool] = [
    get_current_weather,
    get_weather_forecast,
]

TOOL_REGISTRY: dict[str, BaseTool] = {
    weather_tool.name: weather_tool for weather_tool in AUTHORIZED_TOOLS
}
