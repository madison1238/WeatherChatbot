NFR-1 Security: API keys shall be stored in environment variables using a local .env file and shall never be hardcoded into source files.
NFR-2 Security: The .env file shall be excluded from Git version control.
NFR-3 Security: The system shall use layered security controls rather than relying exclusively on the LLM system prompt.
NFR-4 Security: User input and external API responses shall be treated as untrusted data.
NFR-5 Reliability: The application shall handle API failures, network errors, invalid responses, and missing data without crashing.
NFR-6 Reliability: The application shall provide meaningful error messages when weather information cannot be retrieved.
NFR-7 Performance: Weather requests and chatbot responses shall complete within a reasonable amount of time under normal network conditions.
NFR-8 Usability: The interface shall be intuitive, visually organized, and easy to navigate.
NFR-9 Usability: Weather information shall be presented in a readable format with clearly labeled metrics and forecast periods.
NFR-10 Maintainability: The application shall use modular architecture to separate frontend, AI orchestration, weather services, and security logic.
NFR-11 Maintainability: Functions, modules, and complex logic shall include appropriate documentation.
NFR-12 Compatibility: The application shall run locally using Python and its documented dependencies.
NFR-13 Scalability: The application shall enforce reasonable request and conversation-history limits to prevent unnecessary API consumption.
