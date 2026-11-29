import os
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

st.set_page_config(
    page_title="Agentic AI Assistant",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ==========================================
# CUSTOM STYLES
# ==========================================

st.markdown(
    """
    <style>
        .block-container {
            max-width: 850px;
            padding-top: 2rem;
            padding-bottom: 6rem;
        }

        .app-subtitle {
            color: #6b7280;
            margin-top: -12px;
            margin-bottom: 25px;
        }

        .status-card {
            padding: 0.8rem;
            margin-bottom: 0.6rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 0.75rem;
        }

        .stChatMessage {
            border-radius: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! I can search the web and retrieve current weather "
                "information. How can I help you?"
            ),
        }
    ]


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.header("⚙️ Assistant settings")

    st.markdown("#### Service status")

    services = {
        "Google Gemini": GOOGLE_API_KEY,
        "Tavily Search": TAVILY_API_KEY,
        "Weatherstack": WEATHERSTACK_API_KEY,
    }

    for service, api_key in services.items():
        status = "✅ Connected" if api_key else "❌ Missing key"

        st.markdown(
            f"""
            <div class="status-card">
                <strong>{service}</strong><br>
                <small>{status}</small>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    st.markdown(
        """
        **Available capabilities**

        - General questions
        - Live web search
        - Current weather
        - Combined search and weather queries
        """
    )

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Conversation cleared. What would you like to know?",
            }
        ]
        st.rerun()


# ==========================================
# VALIDATE CONFIGURATION
# ==========================================

missing_keys = [
    name
    for name, value in {
        "GOOGLE_API_KEY": GOOGLE_API_KEY,
        "TAVILY_API_KEY": TAVILY_API_KEY,
        "WEATHERSTACK_API_KEY": WEATHERSTACK_API_KEY,
    }.items()
    if not value
]

if missing_keys:
    st.error(
        "Missing environment variables: "
        + ", ".join(missing_keys)
        + ". Add them to your `.env` file."
    )
    st.stop()


# ==========================================
# WEATHER TOOL
# ==========================================

@tool
def get_weather_data(city: str) -> str:
    """Fetch the current weather conditions for a city."""

    city = city.strip()

    if not city:
        return "Please provide a valid city name."

    try:
        response = requests.get(
            "https://api.weatherstack.com/current",
            params={
                "access_key": WEATHERSTACK_API_KEY,
                "query": city,
                "units": "m",
            },
            timeout=15,
        )

        response.raise_for_status()
        data = response.json()

    except requests.Timeout:
        return "The weather service timed out. Please try again."

    except requests.RequestException as error:
        return f"Weather service request failed: {error}"

    except ValueError:
        return "The weather service returned an invalid response."

    if "error" in data:
        error_info = data["error"].get(
            "info",
            "The weather service could not process the request.",
        )
        return f"Weather service error: {error_info}"

    current = data.get("current")
    location = data.get("location", {})

    if not current:
        return f"Could not find current weather data for {city}."

    descriptions = current.get("weather_descriptions") or ["Unavailable"]

    return (
        f"Location: {location.get('name', city)}, "
        f"{location.get('country', 'Unknown')}\n"
        f"Temperature: {current.get('temperature', 'N/A')}°C\n"
        f"Feels like: {current.get('feelslike', 'N/A')}°C\n"
        f"Condition: {descriptions[0]}\n"
        f"Humidity: {current.get('humidity', 'N/A')}%\n"
        f"Wind speed: {current.get('wind_speed', 'N/A')} km/h"
    )


# ==========================================
# PROMPT
# ==========================================

REACT_PROMPT = PromptTemplate.from_template(
    """
You are a reliable and concise AI assistant.

You can answer directly when the question does not require current information.
Use a tool whenever the user asks for current weather, recent information,
news, live data, or web research.

Available tools:

{tools}

Previous conversation:

{chat_history}

Use exactly one of the following formats.

To use a tool:

Thought: briefly explain why the tool is required
Action: one of [{tool_names}]
Action Input: the exact input for the tool

After Action Input, stop immediately. Do not create your own Observation.
The application will execute the tool and return the Observation.

When you can answer the user:

Thought: I now know the final answer
Final Answer: provide a clear, helpful and well-formatted answer

Important rules:

1. Never invent weather or search results.
2. Use get_weather_data for current weather.
3. Use tavily_search_results_json for current web information.
4. If a tool fails, explain the failure clearly.
5. Keep the final answer focused on the user's request.
6. Do not expose private API keys or internal configuration.

Question: {input}
Thought:{agent_scratchpad}
"""
)


# ==========================================
# CREATE AGENT
# ==========================================

@st.cache_resource
def create_agent_executor() -> AgentExecutor:
    """Create and cache the LangChain agent."""

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        temperature=0,
        api_key=GOOGLE_API_KEY,
    )

    search_tool = TavilySearchResults(
        max_results=3,
        api_key=TAVILY_API_KEY,
    )

    tools = [
        search_tool,
        get_weather_data,
    ]

    agent = create_react_agent(
        llm=llm,
        tools=tools,
        prompt=REACT_PROMPT,
    )

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        handle_parsing_errors=(
            "Your response did not follow the required format. "
            "Return either a valid Action or a Final Answer."
        ),
        max_iterations=6,
        max_execution_time=60,
        return_intermediate_steps=True,
    )


def format_chat_history(messages: list[dict[str, str]]) -> str:
    """Convert Streamlit messages into compact prompt history."""

    relevant_messages = messages[-8:]

    return "\n".join(
        f"{message['role'].capitalize()}: {message['content']}"
        for message in relevant_messages
    )


def display_tool_activity(intermediate_steps: list[Any]) -> None:
    """Display tool activity without exposing hidden model reasoning."""

    if not intermediate_steps:
        return

    with st.expander("🔧 Tools used"):
        for number, step in enumerate(intermediate_steps, start=1):
            action, observation = step

            st.markdown(f"**{number}. {action.tool}**")
            st.code(str(action.tool_input), language="text")

            observation_text = str(observation)

            if len(observation_text) > 1_500:
                observation_text = observation_text[:1_500] + "…"

            st.caption(observation_text)


# ==========================================
# MAIN INTERFACE
# ==========================================

st.title("🤖 Agentic AI Assistant")
st.markdown(
    '<p class="app-subtitle">'
    "Powered by Gemini, LangChain, Tavily and Weatherstack"
    "</p>",
    unsafe_allow_html=True,
)

suggestion_columns = st.columns(3)

suggestions = [
    "Weather in Bengaluru",
    "Latest AI developments",
    "Weather and attractions in Tokyo",
]

selected_suggestion = None

for column, suggestion in zip(suggestion_columns, suggestions):
    with column:
        if st.button(suggestion, use_container_width=True):
            selected_suggestion = suggestion


# Display existing conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Accept a typed message or a suggestion
typed_query = st.chat_input(
    "Ask about weather, current events or anything else..."
)

user_query = typed_query or selected_suggestion


# ==========================================
# RUN AGENT
# ==========================================

if user_query:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking and checking the available tools..."):
            try:
                executor = create_agent_executor()

                response = executor.invoke(
                    {
                        "input": user_query,
                        "chat_history": format_chat_history(
                            st.session_state.messages[:-1]
                        ),
                    }
                )

                final_answer = response.get(
                    "output",
                    "I could not generate a response.",
                )

                st.markdown(final_answer)

                display_tool_activity(
                    response.get("intermediate_steps", [])
                )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": final_answer,
                    }
                )

            except Exception as error:
                error_message = (
                    "I encountered an error while processing your request. "
                    f"Details: `{error}`"
                )

                st.error(error_message)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                    }
                )