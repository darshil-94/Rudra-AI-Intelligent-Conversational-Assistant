# Rudra AI — Intelligent Conversational Assistant

A **Perplexity-style conversational AI assistant** that performs real-time web searches and generates contextual, citation-rich answers (`[1]`, `[2]`) using **LangGraph** orchestration, **LangChain NVIDIA (`ChatNVIDIA`)**, **DuckDuckGo** free web search, **SQLite** checkpoint memory, and **FastAPI** — ready for local development and **Vercel** serverless deployment.

---

## Architecture

```mermaid
flowchart TD
    User["User Query (Web UI / API)"] --> API["FastAPI (/api/chat)"]
    API --> Service["ChatService (Validation & Thread Mgmt)"]
    Service --> Graph["LangGraph StateGraph + SqliteSaver"]
    Graph --> Planner["query_planner_node (Search vs Direct)"]
    Planner -->|Needs Web Search| Search["web_search_node (DuckDuckGo max_results=5)"]
    Planner -->|Follow-up / Chat| Synth["synthesize_node (ChatNVIDIA + Citations)"]
    Search --> Synth
    Synth --> Output["AssistantResponse (Answer + Citations)"]
```

---

## Project Structure

```text
├── api/
│   └── index.py               # Vercel Python serverless entrypoint
├── app/
│   ├── agent/
│   │   ├── graph.py           # Compiled LangGraph workflow + SqliteSaver
│   │   ├── nodes.py           # Single-responsibility planner, search & synth nodes
│   │   └── state.py           # TypedDict AgentState
│   ├── api/
│   │   └── routes.py          # Thin FastAPI route handlers (/health, /api/chat, /api/threads)
│   ├── core/
│   │   ├── config.py          # Pydantic Settings (auto /tmp SQLite on Vercel)
│   │   └── logging.py         # Structured logging
│   ├── prompts/
│   │   └── system_prompts.py  # Planner & citation-grounded synthesizer prompts
│   ├── schemas/
│   │   └── chat.py            # Strict Pydantic v2 request/response models
│   ├── services/
│   │   ├── chat_service.py    # Business logic & thread history retrieval
│   │   └── llm_service.py     # ChatNVIDIA factory with retries & timeouts
│   ├── tools/
│   │   └── web_search.py      # Free DuckDuckGo search + URL deduplication
│   └── main.py                # FastAPI app factory
├── public/                    # Zero-build Perplexity-style Web UI
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── tests/                     # Pytest unit & API integration tests
├── vercel.json                # Vercel routing & static UI configuration
├── requirements.txt
└── .env.example
```

---

## Local Setup

1. **Install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Set NVIDIA_API_KEY in .env
   ```

3. **Run the server:**
   ```bash
   uvicorn app.main:app --reload
   ```
   Open `http://127.0.0.1:8000` in your browser (or `http://127.0.0.1:8000/docs` for Swagger API docs).

---

## Deploy on Vercel

1. Push this repository to GitHub and import it into Vercel.
2. Add `NVIDIA_API_KEY` (and optionally `NVIDIA_MODEL`) in **Vercel Project Settings → Environment Variables**.
3. Deploy — `vercel.json` automatically routes `/api/*` and `/health` to `api/index.py` and serves `public/` via Vercel's CDN.

---

## Running Tests

```bash
pytest -v
```
