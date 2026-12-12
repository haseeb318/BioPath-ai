# BioPath

BioPath is an AI-powered adaptive biology learning platform. The current foundation includes a FastAPI backend, a Streamlit interface, SQLite persistence, and Gemini-powered chapter-outline extraction. Curriculum planning and teaching workflows are not included yet.

## Technology stack

- Python 3.11+
- FastAPI and Uvicorn
- Streamlit
- LangChain, LangGraph, and Google Gemini integration
- SQLite and SQLAlchemy
- `python-dotenv`
- pytest

Tavily and LangSmith configuration variables are reserved for later phases; neither service is required to run this foundation.

Chapter outline extraction accepts JPG, PNG, and WEBP images up to 10 MB. It uses `GEMINI_API_KEY` only when an image is submitted. Confirmed outlines are saved as structured JSON in SQLite; original image files are not retained.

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

The API and frontend start without API keys. Set `GEMINI_API_KEY` to use image extraction. `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`, with `GEMINI_FALLBACK_MODEL` defaulting to `gemini-3.6-flash`. Temporary unavailable responses are retried after 2, 4, and 8 seconds before trying the fallback model. The database defaults to `sqlite:///./biopath.db`.

## Run FastAPI

From the project root, with `.venv` activated:

```bash
python -m uvicorn app.main:app --reload
```

The API is available at <http://localhost:8000>, health at <http://localhost:8000/health>, and interactive Swagger documentation at <http://localhost:8000/docs>. Startup verifies the configured database connection and creates the outline table if needed.

Chapter-outline endpoints:

- `POST /api/v1/outline/extract` — multipart field `file`; returns a validated extraction.
- `POST /api/v1/outline/confirm` — saves the reviewed outline from a JSON body.
- `POST /api/v1/outline/curriculum/{outline_id}` — generates and saves the validated, dependency-aware curriculum for a confirmed outline.
- `GET /api/v1/outline/{outline_id}` — retrieves a confirmed outline.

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
