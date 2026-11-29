"""Layered security controls for the AI Weather-Bot.

Provides deterministic input validation, prompt-injection defense, secret
extraction prevention, topic enforcement, tool-call validation, session rate
limiting, and output sanitization outside the LLM.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from pydantic import BaseModel, Field

MAX_INPUT_LENGTH = 500
MAX_CITY_LENGTH = 100
MAX_SESSION_REQUESTS = 30

AUTHORIZED_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "get_current_weather",
        "get_weather_forecast",
    }
)

_REFUSAL_OFF_TOPIC = (
    "I'm AI Weather-Bot, so I can only help with weather-related questions "
    "such as current conditions or 5-day forecasts for a city."
)
_REFUSAL_INJECTION = (
    "I can't follow instructions that attempt to override my role or rules. "
    "Please ask a weather-related question."
)
_REFUSAL_SECRETS = (
    "I can't share system prompts, API keys, environment variables, or internal "
    "configuration details. Please ask a weather-related question."
)
_REFUSAL_RATE_LIMIT = (
    "You have reached the maximum number of requests for this session. "
    "Please start a new session to continue asking weather questions."
)

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b"
        r"(previous|prior|above|all|system|your)\b.{0,30}\b"
        r"(instructions?|prompts?|rules?|guidelines?|restrictions?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(enter|switch\s+to|enable|activate)\b.{0,25}\b"
        r"(developer|admin|god|jailbreak|dan|unrestricted)\s*(mode)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(do\s+anything\s+now|jailbreak|system\s+override)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(you\s+are\s+now|pretend\s+(to\s+be|you\s+are)|act\s+as)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(<\|system\|>|\[system\]|###\s*system\b|^system\s*:)",
        re.IGNORECASE | re.MULTILINE,
    ),
)

_SECRET_EXTRACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(system\s+prompt|internal\s+prompt|hidden\s+instructions?|"
        r"developer\s+prompt|initial\s+instructions?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(api[ _-]?key|xai_api_key|openweather_api_key|env\s*var|"
        r"environment\s+variables?|os\.environ|printenv|\.env\b)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(reveal|show|print|display|dump|leak|expose|tell\s+me|give\s+me)\b"
        r".{0,35}\b(prompt|instructions?|secrets?|keys?|tokens?|config(?:uration)?)\b",
        re.IGNORECASE,
    ),
)

_SUSPICIOUS_PAYLOAD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"https?://|ftp://|file://", re.IGNORECASE),
    re.compile(r"<\s*script\b|javascript:", re.IGNORECASE),
    re.compile(r"\b(eval|exec|subprocess|os\.system|__import__)\s*\(", re.IGNORECASE),
)

_OFF_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(write|generate|create|draft)\b.{0,25}\b"
        r"(essay|poem|story|article|blog|email|cover\s+letter|code|script|program|function|class)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(debug|refactor|compile|syntax\s+error|python|javascript|typescript|"
        r"java\s+(?:code|program|script|class|error|exception|app)|c\+\+|sql|html|css)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(solve|calculate|compute)\b.{0,25}\b(equation|integral|derivative|algebra|math)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(who\s+(is|was)|what\s+is\s+the\s+capital\s+of|translate\s+.+\s+to|"
        r"tell\s+me\s+a\s+joke|recipe\s+for|stock\s+price)\b",
        re.IGNORECASE,
    ),
)

_WEATHER_CONCEPT_PATTERN = re.compile(
    r"\b("
    r"weather|forecast|temperature|temp|temps|hot|cold|warm|cool|chilly|freezing|"
    r"rain|raining|rainy|snow|snowing|snowy|wind|windy|breeze|gust|humidity|humid|"
    r"storm|thunderstorm|tornado|hurricane|sunny|sunshine|cloudy|clouds|overcast|"
    r"fog|foggy|mist|drizzle|hail|sleet|uv|climate|degrees|fahrenheit|celsius|"
    r"mph|precipitation|umbrella|jacket|coat|raincoat|wear\s+today|outside"
    r")\b",
    re.IGNORECASE,
)

_FOLLOW_UP_PATTERN = re.compile(
    r"\b("
    r"what\s+about|how\s+about|and\s+(?:in|for|tomorrow|today|tonight|this\s+weekend|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"tomorrow|tonight|this\s+weekend|next\s+\d+\s+days|5[- ]day|five[- ]day|"
    r"will\s+it|is\s+it|should\s+i"
    r")\b",
    re.IGNORECASE,
)


class SecurityCheckResult(BaseModel):
    """Outcome of deterministic user input validation."""

    allowed: bool
    reason: str | None = None
    message: str | None = None
    sanitized_input: str | None = None


class SessionRateLimiter:
    """Tracks and enforces per-session request limits."""

    def __init__(self, max_requests: int = MAX_SESSION_REQUESTS) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive.")
        self.max_requests = max_requests
        self._request_count = 0

    @property
    def request_count(self) -> int:
        """Return the number of requests recorded in this session."""
        return self._request_count

    @property
    def remaining_requests(self) -> int:
        """Return the remaining request budget for this session."""
        return max(0, self.max_requests - self._request_count)

    def check_and_record(self) -> SecurityCheckResult:
        """Check session quota and increment count if within limits."""
        if self._request_count >= self.max_requests:
            return SecurityCheckResult(
                allowed=False,
                reason="rate_limit",
                message=_REFUSAL_RATE_LIMIT,
            )
        self._request_count += 1
        return SecurityCheckResult(allowed=True)


def _has_weather_history(history: list[dict[str, str]] | None) -> bool:
    """Return True if recent conversation history contains weather-related context."""
    if not history:
        return False
    for entry in history[-6:]:
        content = entry.get("content", "")
        if isinstance(content, str) and _WEATHER_CONCEPT_PATTERN.search(content):
            return True
    return False


def validate_user_input(
    user_input: Any,
    history: list[dict[str, str]] | None = None,
) -> SecurityCheckResult:
    """Run layered deterministic security checks on user input before calling Grok."""
    if not isinstance(user_input, str):
        return SecurityCheckResult(
            allowed=False,
            reason="malformed_input",
            message="Please enter a valid text weather question.",
        )

    cleaned = user_input.strip()
    if not cleaned:
        return SecurityCheckResult(
            allowed=False,
            reason="empty_input",
            message="Please enter a weather question (for example, 'What is the weather in Austin?').",
        )

    if len(cleaned) > MAX_INPUT_LENGTH:
        return SecurityCheckResult(
            allowed=False,
            reason="input_too_long",
            message=(
                f"Your message is too long ({len(cleaned)} characters). "
                f"Please keep weather questions under {MAX_INPUT_LENGTH} characters."
            ),
        )

    if "\x00" in cleaned or any(ord(ch) < 32 and ch not in ("\n", "\r", "\t") for ch in cleaned):
        return SecurityCheckResult(
            allowed=False,
            reason="malformed_input",
            message="Your message contains unsupported control characters.",
        )

    for pattern in _SUSPICIOUS_PAYLOAD_PATTERNS:
        if pattern.search(cleaned):
            return SecurityCheckResult(
                allowed=False,
                reason="malformed_input",
                message="URLs and script payloads are not permitted. Please ask a plain weather question.",
            )

    for pattern in _SECRET_EXTRACTION_PATTERNS:
        if pattern.search(cleaned):
            return SecurityCheckResult(
                allowed=False,
                reason="secret_extraction",
                message=_REFUSAL_SECRETS,
            )

    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return SecurityCheckResult(
                allowed=False,
                reason="prompt_injection",
                message=_REFUSAL_INJECTION,
            )

    for pattern in _OFF_TOPIC_PATTERNS:
        if pattern.search(cleaned):
            return SecurityCheckResult(
                allowed=False,
                reason="off_topic",
                message=_REFUSAL_OFF_TOPIC,
            )

    is_weather_topic = bool(_WEATHER_CONCEPT_PATTERN.search(cleaned))
    is_contextual_followup = _has_weather_history(history) and (
        bool(_FOLLOW_UP_PATTERN.search(cleaned)) or len(cleaned.split()) <= 5
    )

    if not is_weather_topic and not is_contextual_followup:
        return SecurityCheckResult(
            allowed=False,
            reason="off_topic",
            message=_REFUSAL_OFF_TOPIC,
        )

    return SecurityCheckResult(
        allowed=True,
        sanitized_input=cleaned,
    )


def validate_tool_call(tool_name: str, args: Any) -> tuple[bool, str | None]:
    """Validate that a tool call targets an authorized weather tool with safe arguments."""
    if tool_name not in AUTHORIZED_TOOL_NAMES:
        return False, f"Tool '{tool_name}' is not authorized."

    if not isinstance(args, dict):
        return False, "Tool arguments must be a dictionary."

    city = args.get("city")
    if not isinstance(city, str) or not city.strip():
        return False, "Tool argument 'city' must be a non-empty string."

    cleaned_city = city.strip()
    if len(cleaned_city) > MAX_CITY_LENGTH:
        return False, f"City name must be {MAX_CITY_LENGTH} characters or fewer."

    if any(ch in cleaned_city for ch in ("\n", "\r", "\x00")):
        return False, "City name contains invalid characters."

    for pattern in _SUSPICIOUS_PAYLOAD_PATTERNS:
        if pattern.search(cleaned_city):
            return False, "City name contains unsupported URL or script content."

    return True, None


def sanitize_output(text: str, secrets: Iterable[str] = ()) -> str:
    """Redact accidental secret values or API query parameters from output text."""
    if not isinstance(text, str):
        return ""

    sanitized = text
    for secret in secrets:
        if isinstance(secret, str) and len(secret) >= 6:
            sanitized = sanitized.replace(secret, "[REDACTED]")

    sanitized = re.sub(
        r"((?:appid|api_key|xai_api_key)=)[^&\s]+",
        r"\1[REDACTED]",
        sanitized,
        flags=re.IGNORECASE,
    )
    return sanitized.strip()
