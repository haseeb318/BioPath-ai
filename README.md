# BioPath

BioPath is the foundation for an AI-powered adaptive biology learning platform. This phase provides a runnable API, a minimal Streamlit landing page, and a reusable SQLite connection. AI learning workflows are intentionally not included yet.

## Technology stack

- Python 3.11+
- FastAPI and Uvicorn
- Streamlit
- LangChain, LangGraph, and Google Gemini integration
- SQLite and SQLAlchemy
- `python-dotenv`
- pytest

Tavily and LangSmith configuration variables are reserved for later phases; neither service is required to run this foundation.

## Prerequisites

- Python 3.11 or newer
- pip

## Set up the in-project virtual environment

The virtual environment lives in the project root as `.venv/` and is excluded from version control.

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## Install dependencies

With the virtual environment activated:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configure environment variables

Copy `.env.example` to `.env` and set any keys needed by features you use.

### Windows PowerShell

```powershell
Copy-Item .env.example .env
```

### Linux/macOS

```bash
cp .env.example .env
```

The API and frontend start without API keys. `GEMINI_API_KEY` is checked only when the Gemini model factory is used. `GEMINI_MODEL` optionally selects the model and defaults to `gemini-2.5-flash`. The database defaults to `sqlite:///./biopath.db`.

## Run FastAPI

From the project root, with `.venv` activated:

```bash
python -m uvicorn app.main:app --reload
```

The API is available at <http://localhost:8000>, health at <http://localhost:8000/health>, and interactive Swagger documentation at <http://localhost:8000/docs>. Startup verifies the configured database connection.

## Run Streamlit

In another terminal, with `.venv` activated:

```bash
python -m streamlit run app/frontend/streamlit_app.py
```

The landing page is available at <http://localhost:8501>. It checks the API at `http://localhost:8000/health`; set `BIOPATH_API_URL` if the backend is hosted elsewhere.

## Run tests

```bash
python -m pytest
```

The tests use a temporary SQLite database and do not require Gemini or Tavily API keys.
