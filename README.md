# AI Weather-Bot

An interactive, security-hardened AI weather assistant built with **Python**, **Streamlit**, **LangChain**, **xAI Grok 4.7**, and the **OpenWeather API**.

AI Weather-Bot answers natural-language questions about current weather conditions and 5-day forecasts while enforcing strict weather-only topic boundaries, tool restrictions, and layered prompt-injection defenses.

---

## Key Features

- **Natural-Language Weather Chat**: Ask about current weather or multi-day forecasts in plain English, including conversational follow-up questions.
- **Current Weather Conditions**: Retrieves live temperature (°F), feels-like temperature (°F), humidity (%), wind speed (mph), and weather descriptions via the OpenWeather Current Weather API.
- **5-Day Forecast Summaries**: Aggregates 3-hour OpenWeather forecast intervals by local date into daily summaries with high/low temperatures, representative conditions, and precipitation probability (%).
- **Structured UI Presentation**: Displays current weather metrics and 5-day forecast cards in Streamlit alongside natural-language responses, clearly distinguishing normal replies, security refusals, and API errors.
- **Layered Security Controls**: Enforces deterministic input validation, topic filtering, prompt-injection/secret-extraction detection, strict 2-tool authorization, per-turn tool limits, and per-session rate limiting before and during LLM execution.

---

## Technology Stack

- **Language**: Python 3.12
- **Frontend**: Streamlit (`streamlit`)
- **AI Orchestration**: LangChain (`langchain`, `langchain-core`, `langchain-xai`)
- **LLM**: xAI `grok-4.7`
- **Weather Data**: OpenWeather Current Weather & 5-Day/3-Hour Forecast APIs (`requests`)
- **Configuration & Validation**: `python-dotenv`, `pydantic`

---

## Architecture Overview

The application separates UI, orchestration, tool definitions, weather API calls, configuration, and security into dedicated modules:

```
User (Streamlit UI: app.py)
  │
  ▼
WeatherChatbot (backend/chatbot.py)
  ├─► 1. validate_user_input() & SessionRateLimiter (backend/security.py)
  │      └─ Rejects empty/oversized/malformed inputs, off-topic queries,
  │         prompt injections, and secret-extraction attempts BEFORE calling Grok.
  ├─► 2. ChatXAI (grok-4.7) with bound AUTHORIZED_TOOLS (backend/tools.py)
  │      └─ Only `get_current_weather` and `get_weather_forecast` are exposed.
  ├─► 3. validate_tool_call() & WeatherService (backend/weather_service.py)
  │      └─ Validates arguments, deduplicates same-turn lookups, and queries OpenWeather.
  └─► 4. sanitize_output() (backend/security.py)
         └─ Redacts any accidental key/query-param leakage before rendering in app.py.
```

### LangChain Tool-Calling Workflow

1. `WeatherChatbot.chat()` validates the user prompt and session quota via `backend/security.py`.
2. Validated messages, along with a bounded conversation history (`MAX_HISTORY_MESSAGES = 20`) and `SYSTEM_PROMPT`, are sent to `ChatXAI(model="grok-4.7")` bound to `AUTHORIZED_TOOLS`.
3. When Grok requests a tool call, `WeatherChatbot` verifies the tool name against `TOOL_REGISTRY` and validates arguments via `validate_tool_call()` and Pydantic (`CityWeatherInput`).
4. The authorized tool calls `backend/weather_service.py`, returns structured JSON (`ToolMessage`) to Grok, and repeats up to `MAX_TOOL_CALLS_PER_TURN = 5` times.
5. Grok generates the final natural-language answer, which is sanitized and returned with structured `tool_results` for Streamlit metric/card rendering.

---

## Project Structure

```text
WeatherChatbot/
├── app.py                      # Streamlit frontend interface
├── backend/
│   ├── __init__.py
│   ├── config.py               # .env loading and Pydantic SecretStr validation
│   ├── weather_service.py      # OpenWeather Current & 5-Day Forecast API client
│   ├── tools.py                # Authorized LangChain tools & input schemas
│   ├── security.py             # Input validation, injection defense, rate limiter, redaction
│   └── chatbot.py              # Grok 4.7 LangChain orchestration & bounded tool loop
├── tests/
│   ├── __init__.py
│   ├── test_phase1_config.py   # Structure, imports, .env loading, secret masking
│   ├── test_phase2_weather.py  # Mocked OpenWeather API & error-handling tests
│   ├── test_phase3_chatbot.py  # Grok initialization, tool calling, context tests
│   ├── test_phase4_security.py # Input validation, injection, rate limit, redaction tests
│   ├── test_phase5_frontend.py # Streamlit AppTest UI, metrics, warnings, reset tests
│   └── test_phase6_qa.py       # QA edge-case tests
├── AGENTS.md                   # Project architecture & development guidelines
├── FRs.md                      # Functional requirements
├── NFRs.md                     # Non-functional requirements
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable placeholder template
├── .gitignore                  # Excludes .env, venv/, __pycache__/
└── README.md                   # Project documentation
```

---

## Prerequisites & Installation

- Python 3.10+ (developed and tested on Python 3.12.3)
- An **xAI API key** (`XAI_API_KEY`)
- An **OpenWeather API key** (`OPENWEATHER_API_KEY`)

### 1. Create and Activate a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and replace the placeholders with your actual API keys:

```bash
cp .env.example .env
```

```env
XAI_API_KEY=your_xai_api_key_here
OPENWEATHER_API_KEY=your_openweather_api_key_here
```

> **Note:** `.env` is listed in `.gitignore` and must never be committed to version control.

---

## Launching the Application

With your virtual environment activated and `.env` configured:

```bash
streamlit run app.py
```

Then open the local URL displayed in your terminal (typically `http://localhost:8501`).

---

## Running the Automated Test Suite

All unit, security, and Streamlit UI tests use mocked LLM and HTTP responses so they run fast and without consuming external API quota:

```bash
python -m unittest discover -s tests -v
```

_(If running without activating `venv`, use `venv/bin/python -m unittest discover -s tests -v`.)_

---

## Security Protections

- **Credential Protection:** API keys are loaded from `.env` using `python-dotenv`, stored using Pydantic's `SecretStr`, and excluded from version control through `.gitignore`. Sensitive values are excluded from error messages and tracebacks. `sanitize_output()` redacts known credentials and common API-key query parameters.

- **Deterministic Pre-LLM Filtering:** `validate_user_input()` validates requests before they reach Grok. It rejects empty or oversized inputs (over 500 characters), malformed or suspicious inputs, URL/script payloads, common prompt-injection attempts, secret-extraction requests, and unrelated questions.

- **Restricted Tool Access:** The chatbot is limited to two authorized LangChain tools: `get_current_weather` and `get_weather_forecast`. Tool arguments are validated using Pydantic and `validate_tool_call()`. Unauthorized tool calls are rejected, and duplicate lookups within a single turn are prevented.

- **Resource Protection:** `SessionRateLimiter` limits requests to 30 per Streamlit session. `MAX_TOOL_CALLS_PER_TURN = 5` bounds tool execution, while `MAX_HISTORY_MESSAGES = 20` limits the conversation history sent to Grok.

- **Safe Error Handling & Output Sanitization:** API and model failures produce user-friendly error messages rather than exposing credentials, internal configuration, or stack traces. Model-generated responses are passed through output sanitization before being displayed.
