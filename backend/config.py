"""Configuration management for the AI Weather-Bot application.

Loads environment variables from a local `.env` file using `python-dotenv`
and validates required API credentials without exposing secret values.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, SecretStr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

REQUIRED_ENV_VARS: tuple[str, ...] = (
    "XAI_API_KEY",
    "OPENWEATHER_API_KEY",
)

_PLACEHOLDER_VALUES: dict[str, str] = {
    "XAI_API_KEY": "your_xai_api_key_here",
    "OPENWEATHER_API_KEY": "your_openweather_api_key_here",
}


class ConfigurationError(Exception):
    """Raised when required application configuration is missing or invalid."""


class AppConfig(BaseModel):
    """Validated application configuration with masked secret storage."""

    model_config = ConfigDict(frozen=True)

    xai_api_key: SecretStr
    openweather_api_key: SecretStr


def _is_missing_or_placeholder(var_name: str, value: str | None) -> bool:
    """Return True if an environment variable is unset, blank, or a placeholder."""
    if value is None:
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    placeholder = _PLACEHOLDER_VALUES.get(var_name)
    if placeholder and cleaned == placeholder:
        return True
    return False


def validate_env_vars(required_vars: Iterable[str] = REQUIRED_ENV_VARS) -> dict[str, str]:
    """Validate that all required environment variables are present and non-empty.

    Raises:
        ConfigurationError: If one or more required variables are missing or
            still set to placeholder values. Error messages list only variable
            names and never include secret values.
    """
    missing: list[str] = []
    values: dict[str, str] = {}

    for var_name in required_vars:
        raw_value = os.getenv(var_name)
        if _is_missing_or_placeholder(var_name, raw_value):
            missing.append(var_name)
        else:
            values[var_name] = raw_value.strip()  # type: ignore[union-attr]

    if missing:
        missing_list = ", ".join(missing)
        raise ConfigurationError(
            f"Missing or unconfigured required environment variable(s): {missing_list}. "
            "Please set them in your .env file (see .env.example)."
        )

    return values


def load_config(
    dotenv_path: Path | str | None = None,
    *,
    override: bool = False,
) -> AppConfig:
    """Load environment variables from `.env` and return a validated AppConfig.

    Args:
        dotenv_path: Optional path to a `.env` file. Defaults to the project
            root `.env` file if it exists.
        override: Whether values in the `.env` file should override existing
            process environment variables.

    Returns:
        AppConfig containing validated credentials wrapped in `SecretStr`.

    Raises:
        ConfigurationError: If required environment variables are missing.
    """
    env_file = Path(dotenv_path) if dotenv_path is not None else DEFAULT_ENV_PATH
    if env_file.is_file():
        load_dotenv(dotenv_path=env_file, override=override)
    else:
        load_dotenv(override=override)

    validated = validate_env_vars()
    return AppConfig(
        xai_api_key=SecretStr(validated["XAI_API_KEY"]),
        openweather_api_key=SecretStr(validated["OPENWEATHER_API_KEY"]),
    )
