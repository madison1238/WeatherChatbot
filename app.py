"""Streamlit frontend for the AI Weather-Bot application."""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from backend.chatbot import ChatResponse, WeatherChatbot
from backend.config import ConfigurationError

UNIT_OPTIONS: dict[str, str] = {
    "Fahrenheit (°F)": "imperial",
    "Celsius (°C)": "metric",
}

SECURITY_REFUSAL_REASONS = frozenset(
    {
        "empty_input",
        "input_too_long",
        "malformed_input",
        "prompt_injection",
        "secret_extraction",
        "off_topic",
        "rate_limit",
    }
)


def _create_chatbot() -> tuple[WeatherChatbot | None, str | None]:
    """Initialize WeatherChatbot safely without exposing sensitive details."""
    try:
        bot = WeatherChatbot()
        if not _chatbot_supports_units(bot):
            import backend.chatbot as chatbot_mod
            import backend.tools as tools_mod

            importlib.reload(tools_mod)
            importlib.reload(chatbot_mod)
            bot = chatbot_mod.WeatherChatbot()
        return bot, None
    except ConfigurationError as exc:
        return None, str(exc)
    except Exception:
        return (
            None,
            "Unable to initialize AI Weather-Bot. Please verify your environment configuration.",
        )


def _chatbot_supports_units(bot: Any) -> bool:
    """Return True if the cached chatbot instance supports the `units` keyword argument."""
    chat_fn = getattr(bot, "chat", None)
    if chat_fn is None:
        return False
    try:
        params = inspect.signature(chat_fn).parameters
    except (TypeError, ValueError):
        return False
    return "units" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _init_session_state() -> None:
    """Initialize Streamlit session state keys on first load."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    cached_bot = st.session_state.get("chatbot")
    needs_refresh = (
        "chatbot" not in st.session_state
        or "init_error" not in st.session_state
        or (cached_bot is not None and not _chatbot_supports_units(cached_bot))
    )
    if needs_refresh:
        bot, err = _create_chatbot()
        st.session_state.chatbot = bot
        st.session_state.init_error = err


def _reset_conversation() -> None:
    """Reset chat history and create a fresh WeatherChatbot session."""
    st.session_state.messages = []
    bot, err = _create_chatbot()
    st.session_state.chatbot = bot
    st.session_state.init_error = err


def _unit_symbols(units: str | None) -> tuple[str, str]:
    """Return (temperature_unit, wind_speed_unit) for the given unit system."""
    if units == "metric":
        return "°C", "m/s"
    return "°F", "mph"


def _build_forecast_chart_df(days: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a long-format DataFrame with daily High and Low temperatures."""
    rows: list[dict[str, Any]] = []
    for day in days[:5]:
        date_str = str(day.get("date", ""))
        t_max = day.get("temp_max")
        t_min = day.get("temp_min")
        if t_max is not None:
            rows.append({"Date": date_str, "Series": "High", "Temperature": float(t_max)})
        if t_min is not None:
            rows.append({"Date": date_str, "Series": "Low", "Temperature": float(t_min)})
    return pd.DataFrame(rows, columns=["Date", "Series", "Temperature"])


def _render_current_weather_card(data: dict[str, Any]) -> None:
    """Render structured current weather metrics."""
    city = data.get("city", "Unknown")
    country = data.get("country")
    location = f"{city}, {country}" if country else str(city)
    description = str(data.get("description", "")).capitalize()
    temp_unit, wind_unit = _unit_symbols(data.get("units"))

    st.caption(f"📍 **Current Conditions — {location}** ({description})")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Temperature", f"{data.get('temperature', '--')} {temp_unit}")
    col2.metric("Feels Like", f"{data.get('feels_like', '--')} {temp_unit}")
    col3.metric("Humidity", f"{data.get('humidity', '--')}%")
    col4.metric("Wind", f"{data.get('wind_speed', '--')} {wind_unit}")


def _render_forecast_chart(days: list[dict[str, Any]], temp_unit: str) -> None:
    """Render a dual-line temperature trend chart for daily high and low temperatures."""
    chart_df = _build_forecast_chart_df(days)
    if chart_df.empty:
        return

    chart = (
        alt.Chart(chart_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("Date:N", sort=None, title="Date"),
            y=alt.Y("Temperature:Q", title=f"Temperature ({temp_unit})"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=["High", "Low"], range=["#E05A47", "#3B82F6"]),
                legend=alt.Legend(title=""),
            ),
            tooltip=[
                alt.Tooltip("Date:N", title="Date"),
                alt.Tooltip("Series:N", title="Type"),
                alt.Tooltip("Temperature:Q", title=f"Temp ({temp_unit})", format=".1f"),
            ],
        )
        .properties(title=f"5-Day Temperature Trend ({temp_unit})", height=240)
    )
    st.altair_chart(chart, width="stretch")


def _render_forecast_cards(data: dict[str, Any]) -> None:
    """Render structured 5-day forecast trend chart and daily summary cards."""
    city = data.get("city", "Unknown")
    country = data.get("country")
    location = f"{city}, {country}" if country else str(city)
    days = data.get("days", [])
    if not isinstance(days, list) or not days:
        return

    temp_unit, _ = _unit_symbols(data.get("units"))
    st.caption(f"📅 **5-Day Forecast — {location}** ({temp_unit})")
    _render_forecast_chart(days, temp_unit)

    cols = st.columns(min(len(days), 5))
    for col, day in zip(cols, days[:5]):
        with col:
            date_str = str(day.get("date", ""))
            t_max = day.get("temp_max", "--")
            t_min = day.get("temp_min", "--")
            desc = str(day.get("description", "")).capitalize()
            pop = day.get("precipitation_probability")

            st.markdown(f"**{date_str}**")
            st.markdown(f"High: **{t_max} {temp_unit}**  \nLow: **{t_min} {temp_unit}**")
            st.caption(desc)
            if pop is not None:
                st.caption(f"💧 Precip: {pop}%")


def _render_tool_results(tool_results: list[dict[str, Any]]) -> None:
    """Render structured weather cards for successful weather tool outputs."""
    for result in tool_results:
        if result.get("status") != "ok":
            continue
        data = result.get("data")
        if not isinstance(data, dict):
            continue
        tool_name = result.get("tool")
        if tool_name == "get_current_weather":
            _render_current_weather_card(data)
        elif tool_name == "get_weather_forecast":
            _render_forecast_cards(data)


def _render_assistant_message(message: dict[str, Any]) -> None:
    """Render an assistant message, distinguishing normal replies, refusals, and errors."""
    content = str(message.get("content", ""))
    error = message.get("error")
    tool_results = message.get("tool_results") or []

    if error in SECURITY_REFUSAL_REASONS:
        st.warning(content)
    elif error:
        st.error(content)
    else:
        st.markdown(content)
        if isinstance(tool_results, list) and tool_results:
            _render_tool_results(tool_results)


def _render_sidebar() -> str:
    """Render the sidebar with unit selector, scope info, examples, quota, and reset control."""
    with st.sidebar:
        st.header("🌤️ AI Weather-Bot")
        st.markdown(
            "Ask natural-language questions about **current weather** and "
            "**5-day forecasts** for cities worldwide."
        )

        selected_label = st.radio(
            "Temperature Units",
            options=list(UNIT_OPTIONS.keys()),
            index=0,
            key="unit_preference",
        )
        selected_units = UNIT_OPTIONS[selected_label]

        st.info(
            "**Scope:** This assistant only handles weather-related questions "
            "and weather follow-ups."
        )

        st.subheader("Example Questions")
        st.markdown(
            "- *What is the current weather in Austin?*\n"
            "- *Give me the 5-day forecast for Seattle.*\n"
            "- *Will I need an umbrella in Chicago tomorrow?*"
        )

        bot: WeatherChatbot | None = st.session_state.get("chatbot")
        if bot is not None and hasattr(bot, "_rate_limiter"):
            limiter = bot._rate_limiter
            st.caption(
                f"Session requests remaining: **{limiter.remaining_requests} / {limiter.max_requests}**"
            )

        if st.button("🔄 New Conversation", width="stretch"):
            _reset_conversation()
            st.rerun()

    return selected_units


def main() -> None:
    """Run the Streamlit AI Weather-Bot interface."""
    st.set_page_config(
        page_title="AI Weather-Bot",
        page_icon="🌤️",
        layout="centered",
    )

    _init_session_state()
    selected_units = _render_sidebar()

    st.title("🌤️ AI Weather-Bot")
    st.markdown(
        "Your dedicated weather assistant powered by **Grok 4.7** and **OpenWeather**. "
        "Ask about current conditions, temperatures, or 5-day forecasts."
    )

    if st.session_state.init_error:
        st.error(st.session_state.init_error)
        return

    if not st.session_state.messages:
        st.info(
            "👋 Welcome! Ask me about the current weather or 5-day forecast for any city "
            "(e.g., *'What's the weather in Austin?'*)."
        )

    for message in st.session_state.messages:
        role = message.get("role", "assistant")
        with st.chat_message(role):
            if role == "user":
                st.markdown(str(message.get("content", "")))
            else:
                _render_assistant_message(message)

    prompt = st.chat_input("Ask about current weather or a 5-day forecast...")
    if prompt:
        history = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in st.session_state.messages
            if m.get("role") in ("user", "assistant")
        ]

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Checking weather data and generating response..."):
                bot: WeatherChatbot = st.session_state.chatbot
                response: ChatResponse = bot.chat(
                    prompt,
                    history=history,
                    units=selected_units,
                )

            assistant_entry = {
                "role": "assistant",
                "content": response.reply,
                "tool_results": response.tool_results,
                "error": response.error,
            }
            _render_assistant_message(assistant_entry)

        st.session_state.messages.append(assistant_entry)
        st.rerun()


if __name__ == "__main__":
    main()
