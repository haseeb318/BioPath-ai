# BioPath

BioPath is an AI-powered adaptive biology learning platform. It includes a FastAPI backend, Streamlit interface, SQLite persistence, Gemini-powered chapter-outline extraction and curriculum planning, and verified learning-resource research.

## Technology stack

- Python 3.11+
- FastAPI and Uvicorn
- Streamlit
- LangChain, LangGraph, and Google Gemini integration
- SQLite and SQLAlchemy
- `python-dotenv`
- pytest

Tavily and Gemini keys are only needed when the corresponding research or AI feature is used. LangSmith remains optional.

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

The API and frontend start without API keys. Set `GEMINI_API_KEY` for image extraction, curriculum planning, and resource evaluation; set `TAVILY_API_KEY` for web search. `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`, with `GEMINI_FALLBACK_MODEL` defaulting to `gemini-3.6-flash`. Temporary unavailable responses during outline extraction are retried after 2, 4, and 8 seconds before trying the fallback model. The database defaults to `sqlite:///./biopath.db`.

Resource research prefers domains in `BIOPATH_TRUSTED_DOMAINS` while still allowing other search results; the default list includes Khan Academy, NCBI, BioInteractive, Nature, OpenStax, and Scitable. This is a source signal, not proof that each page is reliable. Search results are cached for 24 hours by default. `RESOURCE_SEARCH_CACHE_TTL_HOURS`, `TAVILY_MAX_RESULTS`, `RESOURCE_MIN_RELEVANCE_SCORE`, `RESOURCE_MAX_RECOMMENDATIONS`, and the `RESOURCE_*_BONUS` settings control cache age, result counts, and deterministic ranking. Original images and fetched page contents are not stored.

## Run FastAPI

From the project root, with `.venv` activated:

```bash
python -m uvicorn app.main:app --reload
```

The API is available at <http://localhost:8000>, health at <http://localhost:8000/health>, and interactive Swagger documentation at <http://localhost:8000/docs>. Startup verifies the configured database connection and creates the outline table if needed.

Chapter-outline and curriculum endpoints:

- `POST /api/v1/outline/extract` — multipart field `file`; returns a validated extraction.
- `POST /api/v1/outline/confirm` — saves the reviewed outline from a JSON body.
- `POST /api/v1/outline/curriculum/{outline_id}` — generates and saves the validated, dependency-aware curriculum for a confirmed outline.
- `GET /api/v1/outline/{outline_id}` — retrieves a confirmed outline.

Learning-resource endpoints:

- `POST /api/v1/resources/research/{curriculum_id}` — research all topics in a confirmed, generated curriculum.
- `POST /api/v1/resources/refresh/{curriculum_id}` — bypass search and evaluation caches and refresh results.
- `GET /api/v1/resources/curriculum/{curriculum_id}` — retrieve saved resource results for a curriculum.
- `GET /api/v1/resources/topic/{topic_id}` — retrieve one topic's resources. Topic IDs are returned by the research endpoints.

Phase 3 stores a curriculum inside its confirmed outline record; for Phase 4, that confirmed outline's integer ID is the `curriculum_id`. Generate the curriculum using the Phase 3 endpoint before researching resources. Search results are URL-checked with bounded HTTP requests; blocked or inconclusive checks are not marked verified. Accessible page text is extracted without scripts/navigation and evaluated by Gemini. Relevance ratings are estimates, not scientific fact-checks. Automated checks may be unable to assess some pages, especially sites requiring JavaScript or restricting automated access.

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

The tests use temporary SQLite databases and mock Gemini, Tavily, and external page requests; no API keys are required.
