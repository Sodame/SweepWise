# 🤖 SweepWise

[![Tests](https://github.com/Sodame/SweepWise/actions/workflows/tests.yml/badge.svg)](https://github.com/Sodame/SweepWise/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)

**An AI support assistant for robotic vacuums, powered by tool-calling agents and hybrid retrieval.**

SweepWise brings product knowledge, live weather, and account-linked usage records into a conversational support experience. It helps users troubleshoot cleaning problems, maintain their devices, compare products, and generate monthly usage reports. English and Chinese interfaces use separate knowledge indexes, so retrieval follows the language selected in the application.

**Core stack:** Python · LangChain · LangGraph · Qwen · Chroma · BM25 · BGE Reranker · FastAPI · React · TypeScript · SQLite

<p align="center">
  <img src="docs/demo.gif" alt="SweepWise demo: a knowledge-base answer with expandable sources, a Sydney weather-aware recommendation, and a simulated monthly usage report" width="900">
</p>
<p align="center"><sub>Knowledge-base answer with sources · weather-aware advice for Sydney · simulated monthly usage report (English UI, <code>qwen-max</code>)</sub></p>

## 🧭 Table of contents

- [✨ Features](#features)
- [🏗️ Architecture](#architecture)
  - [Agent execution](#agent-execution)
  - [Retrieval pipeline](#retrieval-pipeline)
- [📊 Evaluation](#evaluation)
- [🚀 Getting started](#getting-started)
  - [Quick start with Docker](#quick-start-with-docker)
  - [Prerequisites](#prerequisites)
  - [1. Clone and install](#1-clone-and-install)
  - [2. Get a WeatherAPI key](#2-get-a-weatherapi-key)
  - [3. Download the BGE reranker from Hugging Face](#3-download-the-bge-reranker-from-hugging-face)
  - [4. Configure the environment](#4-configure-the-environment)
  - [5. Build the knowledge indexes](#5-build-the-knowledge-indexes)
  - [6. Build and run the application](#6-build-and-run-the-application)
  - [Development mode](#development-mode)
- [💬 Using SweepWise](#using-sweepwise)
  - [Knowledge management](#knowledge-management)
  - [Usage reports](#usage-reports)
- [🔌 MCP server](#mcp-server)
- [🧪 Testing](#testing)
- [⚙️ Configuration reference](#configuration-reference)
- [📁 Repository layout](#repository-layout)
- [🛠️ Troubleshooting](#troubleshooting)
- [⚠️ Known limitations](#known-limitations)
- [🙏 Acknowledgements](#acknowledgements)
- [📄 License](#license)

<a id="features"></a>

## ✨ Features

- **Agent-driven support:** A LangChain agent backed by LangGraph chooses knowledge, weather, location, and reporting tools across multiple conversation turns.
- **Hybrid RAG:** BM25 and dense retrieval feed a weighted reciprocal rank fusion stage, followed by local BGE cross-encoder reranking.
- **Traceable answers:** Retrieved passages include document names, text previews, available page metadata, and reranking scores.
- **Bilingual knowledge routing:** English and Chinese have independent source folders, Chroma collections, and BM25 corpora.
- **Contextual recommendations:** WeatherAPI supplies location search and current weather to support location-aware maintenance advice.
- **Monthly reports:** Report tools read the (simulated) records assigned to the authenticated account and resolve relative dates against the server's current date.
- **Knowledge management:** Administrators can upload, edit, and delete documents in the browser; other signed-in users have read-only access.
- **MCP server:** The knowledge base and weather lookup are also available to MCP clients such as Claude Desktop and Claude Code, over stdio or Streamable HTTP.
- **Persistent conversations:** Account authentication, conversation ownership checks, Markdown answers, source references, and tool status events are built into the chat interface.

<a id="architecture"></a>

## 🏗️ Architecture

```mermaid
flowchart TD
    UI[React chat and knowledge management] --> API[FastAPI]
    API --> DB[(SQLite accounts and conversations)]
    API --> AG[LangChain / LangGraph agent]
    AG <--> LLM[Qwen via DashScope]
    AG --> WEATHER[Weather and location tools]
    WEATHER --> WA[WeatherAPI]
    AG --> REPORT[Account-linked usage report tools]
    REPORT --> CSV[Simulated usage records]
    AG --> ROUTE[Select English or Chinese corpus]
    ROUTE --> DENSE[Chroma dense retrieval]
    ROUTE --> SPARSE[BM25 retrieval]
    DENSE --> RRF[Weighted RRF and deduplication]
    SPARSE --> RRF
    RRF --> BGE[Local BGE reranker]
    BGE --> CONTEXT[Top passages and source metadata]
    CONTEXT --> AG
    AG --> EVENTS[Answer, tool, and source events]
    EVENTS --> API
    API -->|SSE| UI
```

<a id="agent-execution"></a>

### Agent execution

Each request carries its own authenticated user, selected language, available browser location, and date context. Tools obtain account identity from this runtime context rather than accepting a model-generated account ID.

The agent uses a dynamic prompt for general support or report generation. Report middleware applies the resolved month to the data lookup, helping prevent errors such as interpreting "October last year" against an outdated year.

The system prompt requires a knowledge-base lookup before product answers. Because a model can still skip that lookup, any non-report answer produced without retrieval is delivered with a visible warning instead of passing as a grounded answer.

Tool outcomes distinguish successful execution, requests for clarification, and errors. The UI receives these outcomes through Server-Sent Events (SSE). Model messages are checked for tool calls before their text is displayed, so an intermediate planning message is not shown as the final answer. Answer text is emitted after a completed model message; this is not a guarantee of token-by-token delivery.

| Tool | Purpose |
| --- | --- |
| `rag_summarize` | Retrieve supporting passages from the selected language's knowledge base. |
| `get_weather` | Retrieve current weather for a city or available location. |
| `get_user_location` | Resolve location information for subsequent tool use. |
| `get_user_id` | Read the authenticated account ID from runtime context. |
| `get_current_month` | Return the month from the request's reference date. |
| `fetch_external_data` | Read the account's assigned records for the requested month. |
| `fill_context_for_report` | Trigger the report-specific prompt for the following model call. |

<a id="retrieval-pipeline"></a>

### Retrieval pipeline

1. **Parse and split:** Load UTF-8 TXT files and text-extractable PDFs, then split them with `RecursiveCharacterTextSplitter`.
2. **Embed and persist:** Generate DashScope embeddings and store chunks with source and language metadata in Chroma.
3. **Retrieve through two paths:** Fetch up to 12 dense candidates and up to 12 BM25 candidates from the selected language's corpus.
4. **Fuse and deduplicate:** Combine ranks with weighted RRF using a rank constant of 60, retaining up to 12 unique candidates. Query length determines the dense/sparse weights.
5. **Rerank locally:** Score query-passage pairs with `bge-reranker-v2-m3` and return the top 3 passages by default.
6. **Generate with references:** Pass the retrieved context to the agent and expose source metadata in the chat UI.

English lexical retrieval uses lowercase alphanumeric tokens. Chinese retrieval also includes individual characters and adjacent character pairs. Short queries favor BM25; longer queries favor dense retrieval. The pipeline as a whole is measured in [Evaluation](#evaluation); these individual heuristics have not been tuned or ablated separately.

Current defaults in [config/chroma.yml](config/chroma.yml):

| Setting | English | Chinese |
| --- | --- | --- |
| Source folder | `data/en/` | `data/zh/` |
| Chroma directory | `chroma_db/en/` | `chroma_db/zh/` |
| Collection | `agent_en` | `agent_zh` |
| Chunk size / overlap | 700 / 70 characters | 200 / 20 characters |

There is no automatic fallback to the other language's corpus. If BGE cannot load or inference fails, retrieval falls back to the fused hybrid ranking and returns a warning.

<a id="evaluation"></a>

## 📊 Evaluation

Retrieval was evaluated on a 100-case bilingual dataset (50 Chinese, 50 English; 80 answerable, 20 unanswerable controls). Scores are averaged over the 80 answerable queries, single run, reranker on CPU:

| Strategy | Recall@3 | MRR@3 | HitRate@3 | P50 latency |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 58.1% | 0.475 | 62.5% | 15 ms |
| Dense | 65.6% | 0.554 | 70.0% | 1.35 s |
| Hybrid (weighted RRF) | 79.4% | 0.685 | 83.8% | 1.36 s |
| Hybrid + BGE rerank | **87.5%** | **0.825** | **92.5%** | 5.74 s |

Relevance labels are **draft** reference matches written from the knowledge base, not real user queries, so these are development diagnostics rather than production accuracy. Latency covers retrieval only. Answer-quality scores (DeepEval), per-language results, methodology and reproduction commands are in [evaluation/RESULTS.md](evaluation/RESULTS.md).

<a id="getting-started"></a>

## 🚀 Getting started

<a id="quick-start-with-docker"></a>

### Quick start with Docker

The fastest way to try SweepWise. You need [Docker](https://docs.docker.com/get-docker/), a DashScope API key and, for weather answers, a WeatherAPI key ([step 2](#2-get-a-weatherapi-key)).

```powershell
git clone https://github.com/Sodame/SweepWise.git
cd SweepWise
Copy-Item .env.example .env   # then add DASHSCOPE_API_KEY and WEATHERAPI_API_KEY
docker compose up --build
```

Open **http://localhost:8000**. The first start builds the English and Chinese indexes, which takes a few minutes and uses some DashScope embedding quota; later starts reuse them.

- **Data:** accounts, conversations, indexes and knowledge documents are kept in Docker volumes, so they survive `docker compose down` and rebuilds. `docker compose down -v` deletes them.
- **Reranker:** the container runs without the BGE reranker by default (`RERANKER_ENABLED=false`), so it fits on a 2 GB machine; answers use the fused hybrid ranking. With the model downloaded ([step 3](#3-download-the-bge-reranker-from-hugging-face)) and about 3 GB of RAM to spare, enable it:

  ```powershell
  docker compose -f docker-compose.yml -f docker-compose.reranker.yml up --build
  ```

  This mounts `../models` read-only; set `RERANKER_MODEL_DIR` to use another folder.
- **Port:** the app listens on `127.0.0.1:8000` only. To serve it publicly, put a reverse proxy with HTTPS in front (for example Caddy) and set `COOKIE_SECURE=true`; browsers only allow "Use my location" over HTTPS.

The steps below set up a local development environment without Docker.

<a id="prerequisites"></a>

### Prerequisites

- Python 3.12 for the setup below.
- Node.js 22.12 or later, with npm.
- A DashScope API key with access to the configured chat and embedding models.
- A WeatherAPI key to enable weather and location tools.
- The complete local `bge-reranker-v2-m3` model folder to enable reranking. CPU is the default device; a GPU is optional.

Chat and embedding requests require network access and are subject to the provider's account limits and billing. Reranking runs locally.

The following commands use **Windows PowerShell**; macOS / Linux equivalents are at the end of step 6. Run them from the repository root unless a step explicitly changes directories.

<a id="1-clone-and-install"></a>

### 1. Clone and install

```powershell
git clone https://github.com/Sodame/SweepWise.git
Set-Location SweepWise

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Set-Location frontend
npm ci
Set-Location ..
```

If PowerShell blocks `npm.ps1`, use `npm.cmd` in place of `npm`. If the Python launcher is unavailable, use your Python 3.12 executable in place of `py -3.12`.

<a id="2-get-a-weatherapi-key"></a>

### 2. Get a WeatherAPI key

SweepWise uses WeatherAPI's current-weather and location-search endpoints. Create your own key:

1. [Register for WeatherAPI](https://www.weatherapi.com/signup.aspx).
2. Sign in to the [account dashboard](https://www.weatherapi.com/my/) and copy your API key.
3. In the repository root's `.env` file, set `WEATHERAPI_API_KEY=YOUR_WEATHERAPI_KEY`. Step 4 explains how to create that file.

WeatherAPI offers a free plan; consult the [current plans and quotas](https://www.weatherapi.com/pricing.aspx) before deployment. The [official API documentation](https://www.weatherapi.com/docs/) explains authentication and the `/current.json` and `/search.json` endpoints used by this application.

A missing or invalid key disables weather lookups only; product knowledge retrieval does not require it. Keep the key in the backend `.env`, not in React source files or a `VITE_` variable.

<a id="3-download-the-bge-reranker-from-hugging-face"></a>

### 3. Download the BGE reranker from Hugging Face

**Model weights are not included in this repository.** Download [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) (Apache-2.0, about 2.29 GB) from BAAI's public model repository. Use `bge-reranker-v2-m3`, not `bge-m3`: the latter is an embedding model.

From the repository root, use the Python environment created in step 1:

```powershell
.\.venv\Scripts\python.exe -m pip install huggingface_hub
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='BAAI/bge-reranker-v2-m3', local_dir='../models/bge-reranker-v2-m3')"
```

[`snapshot_download`](https://huggingface.co/docs/huggingface_hub/guides/download) downloads the complete model repository into a local folder. If interrupted, rerun the same command; files that are already up to date are reused. You can also download the files manually from the [files page](https://huggingface.co/BAAI/bge-reranker-v2-m3/tree/main); make sure to download the actual weight file, not a saved HTML page or a Git LFS pointer.

The resulting layout:

```text
workspace/
├── SweepWise/
│   ├── backend/
│   ├── rag/
│   └── .env
└── models/
    └── bge-reranker-v2-m3/
        ├── config.json
        ├── model.safetensors
        ├── tokenizer.json
        ├── tokenizer_config.json
        ├── special_tokens_map.json
        ├── sentencepiece.bpe.model
        └── ...additional repository files
```

Keeping weights outside the repository prevents accidental inclusion in a Git commit. The application loads the model with `local_files_only=True` and never fetches missing weights at startup. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the model's license and citation.

<a id="4-configure-the-environment"></a>

### 4. Configure the environment

Create a local configuration file without overwriting an existing one:

```powershell
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
```

Edit `.env` and set these values:

```dotenv
DASHSCOPE_API_KEY=YOUR_DASHSCOPE_API_KEY
CHAT_MODEL_NAME=qwen-max
EMBEDDING_MODEL_NAME=text-embedding-v4
WEATHERAPI_API_KEY=YOUR_WEATHERAPI_KEY

RERANKER_MODEL_PATH=../models/bge-reranker-v2-m3
RERANKER_DEVICE=cpu

FRONTEND_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
COOKIE_SECURE=false
```

`RERANKER_MODEL_PATH` is a local folder path (not a Hugging Face URL) and must point to the directory containing `config.json`. It has no default; when it is unset or invalid, retrieval falls back to the fused hybrid ranking and the UI shows a warning. Relative paths are resolved from the repository root; absolute paths are also supported.

Existing process environment variables take precedence over `.env`. Restart the backend after changing configuration. Keep real credentials out of tracked files.

<a id="5-build-the-knowledge-indexes"></a>

### 5. Build the knowledge indexes

```powershell
.\.venv\Scripts\python.exe -m rag.vector_store --language all
```

This imports `data/en/` and `data/zh/` into separate indexes. To initialize only English, use `--language en`.

Inspect the printed summary: `failed` should be empty for each selected language. Importing calls the embedding API; copying documents into `data/` alone does not create their vectors.

Imports compare expected chunk IDs with the actual collection. Repeating the command skips complete documents, repairs missing chunks, and replaces obsolete chunks for updated files. Removing a file manually does not remove its stored vectors; use the knowledge management page for deletions.

<a id="6-build-and-run-the-application"></a>

### 6. Build and run the application

```powershell
Set-Location frontend
npm run build
Set-Location ..

.\.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:8000**, create an account, and select **English** in the interface.

| Address | Purpose |
| --- | --- |
| `http://127.0.0.1:8000` | Built application |
| `http://127.0.0.1:8000/docs` | Interactive API documentation |
| `http://127.0.0.1:8000/api/health` | Basic backend health |

The health endpoint's `model_configured` flag only indicates that a DashScope key is present; it does not verify API access or successful inference. To check the weather integration, ask "What is the weather in Sydney, Australia?".

<details>
<summary>macOS / Linux command equivalents</summary>

Use the same configuration and model folder layout. After cloning the repository:

```bash
cd SweepWise
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install huggingface_hub
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='BAAI/bge-reranker-v2-m3', local_dir='../models/bge-reranker-v2-m3')"
test -f .env || cp .env.example .env
```

Edit `.env` before continuing:

```bash
.venv/bin/python -m rag.vector_store --language all
cd frontend
npm ci
npm run build
cd ..
.venv/bin/python app.py
```

</details>

<a id="development-mode"></a>

### Development mode

Run the backend from the repository root in one terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal, run the frontend from `frontend/`:

```powershell
npm run dev
```

Open the address printed by Vite, normally **http://127.0.0.1:5173**. Its development server forwards `/api` requests to the backend. If Vite uses a different port, add that origin to `FRONTEND_ORIGINS` and restart the backend.

<a id="using-sweepwise"></a>

## 💬 Using SweepWise

Try these prompts with the English interface selected:

- "My robot vacuum cannot find its charging dock. What should I check?"
- "How can I remove stubborn grease from my kitchen floor?"
- "How should I use my robot vacuum in Sydney today?"
- "Generate a report for the latest month available in my usage records."

For current-location requests, the browser may ask for location permission. An explicit city and country can be supplied when location is unavailable or ambiguous. The application uses current weather, not historical weather, for these recommendations.

Conversations are stored per account and remain available after refreshing the page or restarting the backend. Changing the interface language affects subsequent requests; it does not translate previously saved messages.

<a id="knowledge-management"></a>

### Knowledge management

Open **Manage knowledge** from the chat interface to browse the English and Chinese document collections.

- By default, the first registered account is the knowledge administrator.
- To select administrators explicitly, set `KNOWLEDGE_ADMIN_USERS=alice,bob` in `.env` and restart the backend. This setting replaces the first-account default.
- Other authenticated accounts can browse and read documents but cannot modify them.
- Uploads support UTF-8 TXT and text-extractable PDF files, up to 10 MB per file.
- Editing a PDF edits its extracted text and saves a TXT replacement. It does not preserve the PDF layout.
- Uploads, edits, and deletions update the selected language's index. The other language's corpus is maintained separately; translations are not generated automatically.

Knowledge updates use file locks, revision checks, and recovery snapshots to coordinate file and index changes. Stale edits are rejected instead of silently overwriting a newer version.

<a id="usage-reports"></a>

### Usage reports

Usage records are **simulated demo data** loaded from `data/external/records.csv`, configured by `external_data_path` in `config/agent.yml`; report tool results are marked `is_demo`. Login accounts are assigned dataset user IDs in registration order, and the assignment is persisted in SQLite. Additional accounts remain usable for chat even if no unassigned dataset user remains.

An explicit report month selects that month; an unspecified month uses the latest available month for the assigned records. Requests for unavailable months return the available choices. Expressions such as "October last year" are resolved against the server's current date, so keep the server clock and timezone correct.

<a id="mcp-server"></a>

## 🔌 MCP server

[`mcp_server/`](mcp_server/) exposes SweepWise's knowledge base and weather lookup through the [Model Context Protocol](https://modelcontextprotocol.io), so other assistants can use them. It shares its retrieval and weather logic with the agent ([`agent/tools/core.py`](agent/tools/core.py)) and needs the same setup: steps 1–5 of [Getting started](#getting-started).

| Tool | What it does |
| --- | --- |
| `search_knowledge(query, language="en")` | Hybrid retrieval with reranking over the English (`en`) or Chinese (`zh`) knowledge base. Returns the top passages as text, and the source list (file, preview, rerank score) as structured content. |
| `get_weather(city, country, location_id)` | Current weather from WeatherAPI. When several places share a name, returns `needs_clarification` with candidates; the client calls again with the chosen `location_id`. |

Only tools that need no account are exposed. Usage reports stay in the web app until the MCP server authenticates its callers, because a model must never choose whose records it reads.

**stdio (local clients).** Add the server to the client's MCP configuration, for example `claude_desktop_config.json`. Use absolute paths; the server finds `.env`, the configuration and the indexes relative to its own folder:

```json
{
  "mcpServers": {
    "sweepwise": {
      "command": "C:\\path\\to\\SweepWise\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\SweepWise\\mcp_server\\__main__.py"]
    }
  }
}
```

With Claude Code:

```powershell
claude mcp add sweepwise -- C:\path\to\SweepWise\.venv\Scripts\python.exe C:\path\to\SweepWise\mcp_server\__main__.py
```

**Streamable HTTP.** Serves `http://127.0.0.1:8030/mcp`:

```powershell
.\.venv\Scripts\python.exe -m mcp_server --http --port 8030
```

It binds to localhost by default. The HTTP endpoint has no authentication, and every call spends your DashScope and WeatherAPI quota, so do not expose it on a public address.

The first knowledge search in a new server process loads the BGE reranker, which takes several seconds.

<a id="testing"></a>

## 🧪 Testing

The test suites run offline, locally and in [GitHub Actions](https://github.com/Sodame/SweepWise/actions/workflows/tests.yml) on every push and pull request: they need no API keys, network access, built indexes, or model weights. Models and external services are replaced with fakes, and outbound network connections are blocked during tests.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

This runs the application tests in [`tests/`](tests/): agent graph and tool calls, authentication and conversation isolation, SSE streaming, bilingual retrieval, knowledge import and management, reports, weather, tool retries, and the MCP server (through an in-memory MCP client).

The evaluation code has its own suites, each in a separate virtual environment so evaluation dependencies do not affect the application:

| Suite | Environment setup | Command |
| --- | --- | --- |
| Dataset, metrics, Ragas | [evaluation/RAGAS.md](evaluation/RAGAS.md) | `.\.venv-eval\Scripts\python.exe -m pytest -c pytest-eval.ini` |
| DeepEval adapters | [evaluation/DEEPEVAL.md](evaluation/DEEPEVAL.md) | `.\.venv-deepeval\Scripts\python.exe -m pytest -c pytest-deepeval.ini` |

Running live evaluations (which call the embedding, chat, and judge APIs) is described in [evaluation/README.md](evaluation/README.md).

<a id="configuration-reference"></a>

## ⚙️ Configuration reference

| Variable | Purpose |
| --- | --- |
| `DASHSCOPE_API_KEY` | Credentials for chat and embedding requests. |
| `CHAT_MODEL_NAME` | Chat model; defaults to `qwen-max` in `config/rag.yml`. The model must support tool calling and be available to your DashScope account. |
| `EMBEDDING_MODEL_NAME` | Embedding model; defaults to `text-embedding-v4`. |
| `WEATHERAPI_API_KEY` | Enables WeatherAPI weather and location tools. |
| `RERANKER_ENABLED` | `true` (default) uses the BGE reranker; `false` turns reranking off on purpose, without a warning, for machines that cannot hold the model. |
| `RERANKER_MODEL_PATH` | Local BGE model directory. No default; when reranking is enabled but this is unset, it is skipped with a warning. |
| `RERANKER_DEVICE` | Reranker device; defaults to `cpu`. Use `cuda` only with a compatible PyTorch/CUDA installation. |
| `KNOWLEDGE_ADMIN_USERS` | Optional comma-separated administrator usernames. |
| `DATABASE_PATH` | Optional SQLite path; defaults to `storage/chat.sqlite3`. Prefer an absolute path when overriding it. |
| `FRONTEND_ORIGINS` | Comma-separated allowed frontend origins. |
| `COOKIE_SECURE` | Keep `false` for local HTTP; use `true` when serving through HTTPS. |

Retrieval settings are in [config/chroma.yml](config/chroma.yml), model defaults in [config/rag.yml](config/rag.yml), and agent instructions in [prompts/](prompts/). Changing the embedding model requires rebuilding vectors in a compatible fresh index; existing embeddings are not automatically migrated.

<a id="repository-layout"></a>

## 📁 Repository layout

```text
SweepWise/
├── .github/workflows/      # CI: offline tests and frontend build
├── agent/                  # Agent graph, tools, and middleware
├── backend/                # Authentication, conversations, SSE, knowledge API
├── frontend/               # React + TypeScript interface
├── mcp_server/             # MCP server: knowledge search and weather tools
├── rag/                    # Ingestion, BM25, RRF, reranking, index maintenance
├── model/                  # Model factories and Qwen streaming adapter
├── prompts/                # Support, retrieval, and report prompts
├── config/                 # Model, retrieval, and data configuration
├── docker/                 # Container entrypoint (see Dockerfile, docker-compose.yml)
├── utils/                  # Language, weather, dates, and record helpers
├── data/
│   ├── en/                 # English knowledge documents
│   ├── zh/                 # Chinese knowledge documents
│   └── external/           # Simulated usage records
├── tests/                  # Offline application tests
├── evaluation/             # Retrieval and answer-quality evaluation
│   ├── datasets/           # Versioned evaluation datasets
│   └── results/            # Result summaries behind RESULTS.md
├── docs/                   # Demo recording
├── scripts/                # Local development helpers
├── app.py                  # FastAPI launcher
├── .env.example            # Environment configuration template
├── requirements.txt        # Application dependencies
├── requirements-dev.txt    # Test runner
├── THIRD_PARTY_NOTICES.md  # Third-party models, services, and licenses
└── LICENSE                 # MIT License
```

The `model/` directory contains application code, not the BGE weight files. The English corpus's `manifest.json` records translation provenance; only supported TXT/PDF documents are ingested as knowledge.

Local runtime directories (`storage/`, `chroma_db/`, `logs/`), dependencies, build output, model weights, and generated evaluation runs are not tracked by Git. Build the frontend and initialize the indexes after cloning.

<a id="troubleshooting"></a>

## 🛠️ Troubleshooting

| Symptom | What to check |
| --- | --- |
| BGE unavailable warning | Download the complete BAAI model from Hugging Face, point `RERANKER_MODEL_PATH` at the local folder containing `config.json`, and restart the backend. Hybrid retrieval remains available without reranking. |
| Knowledge answer has no references | Import the corpus for the selected interface language and inspect the import summary for failed files. |
| Login works but chat fails | Verify DashScope credentials, model access, and account status; inspect backend logs. |
| Weather is unavailable | Check `WEATHERAPI_API_KEY`; provide a city and country if browser location is unavailable. |
| Root page returns 404 | Run `npm run build` in `frontend/` before starting the backend, then restart it. |
| Login/session errors | Use a consistent browser hostname, check `FRONTEND_ORIGINS`, and keep `COOKIE_SECURE=false` for local HTTP. |
| Report has no records | Check the account's dataset assignment and available months; the current calendar month may not exist in the CSV. |
| `No module named uvicorn` | Install `requirements.txt` using the same virtual-environment Python used to launch the backend. |

<a id="known-limitations"></a>

## ⚠️ Known limitations

- **Demo data:** Usage reports read simulated records, not a real device or account system.
- **Streaming granularity:** SSE delivers tool, source, and answer events, but each answer is sent after the model message completes rather than token by token.
- **Evaluation labels:** Benchmark relevance labels are draft reference matches and have not been independently reviewed.
- **Documents:** Scanned PDFs are not supported; OCR is not included.
- **Deployment:** SweepWise is designed for local, single-instance use with SQLite. It has no containerized deployment, request tracing, or login rate limiting yet.

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

Reranking uses [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) by the Beijing Academy of Artificial Intelligence (Apache-2.0). Chat and embedding models are provided by Alibaba Cloud through DashScope, and weather data by [WeatherAPI.com](https://www.weatherapi.com/). Licenses, terms, and citations are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<a id="license"></a>

## 📄 License

SweepWise is released under the [MIT License](LICENSE). Third-party models and services keep their own licenses and terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
