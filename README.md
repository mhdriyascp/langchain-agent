# LangChain Agent

A notebook-based ReAct agent built with LangChain. It uses Google Gemini as the
chat model, Tavily for web search, and Weatherstack for current weather data.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- VS Code with the Python and Jupyter extensions, or another Jupyter client

The project is pinned to Python 3.12 because its LangChain 0.1 dependency stack
is not compatible with Python 3.14.

## Setup

From the project directory, install Python 3.12 and create the environment:

```bash
uv python install 3.12
uv sync
```

`uv sync` creates `.venv` automatically and installs the versions recorded in
`uv.lock`. To activate the environment in a terminal:

```bash
source .venv/bin/activate
```

Confirm the selected Python version:

```bash
python --version
```

It should report Python 3.12. To leave the environment, run `deactivate`.

## Environment variables

Create `.env` in the project root:

```dotenv
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
WEATHERSTACK_API_KEY=your_weatherstack_api_key

# Optional: only needed when using ChatOpenAI
OPENAI_API_KEY=your_openai_api_key
```

Do not commit `.env` or real API keys to source control.

## Jupyter kernel

Register the project environment as a notebook kernel:

```bash
uv run python -m ipykernel install --user \
  --name langchain-agent \
  --display-name "Python (langchain-agent)"
```

Open [research/langchain-agent.ipynb](research/langchain-agent.ipynb), choose
`Python (langchain-agent)` as the kernel, restart it, and run the cells in
order.

Verify that the notebook is using this project's environment:

```python
import sys
print(sys.executable)
```

The path should end with `langchain-agent/.venv/bin/python`.

## Updating dependencies

Install dependencies from `requirements.txt` and update the lockfile with:

```bash
uv add -r requirements.txt
```

Keep the pinned LangChain, Google GenAI, and Streamlit versions together. Newer
`langchain-google-genai` releases require a newer and incompatible generation
of `langchain-core`.

## Troubleshooting

- `No module named langchain...`: select `Python (langchain-agent)` and restart
  the notebook kernel.
- `credit_balance_exhausted`: OpenAI API billing is separate from a ChatGPT
  subscription. Add API credits or use the configured Gemini model.
- ReAct output parsing errors: create `AgentExecutor` with
  `handle_parsing_errors=True` and instruct the model to stop immediately after
  `Action Input` so the tool can supply the observation.
