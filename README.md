# Tama Raw? — Disaster Information & Claim Verification Platform

**Tama Raw?** (*"Is that really right?"*) is an AI-powered disaster misinformation and claim verification platform built for the Philippine context. It combines **Retrieval-Augmented Generation (RAG)** over authoritative Philippine government advisories with **live web search** and **structured LLM analysis** to help users evaluate disaster-related claims before sharing them.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features and Functionalities](#features-and-functionalities)
  - [A. AI-Powered Claim Verification](#a-ai-powered-claim-verification)
  - [B. Retrieval-Augmented Generation (RAG)](#b-retrieval-augmented-generation-rag)
  - [C. Live Web Search](#c-live-web-search)
  - [D. Authoritative Government Information Sources](#d-authoritative-government-information-sources)
  - [E. Knowledge Base Management and Automated Workers](#e-knowledge-base-management-and-automated-workers)
  - [F. Latest Checks and Shareable Results](#f-latest-checks-and-shareable-results)
  - [G. Disaster Preparedness and Emergency Resources](#g-disaster-preparedness-and-emergency-resources)
- [System Architecture](#system-architecture)
  - [Architecture Overview](#architecture-overview)
  - [Component Responsibilities](#component-responsibilities)
  - [Claim Verification Workflow](#claim-verification-workflow)
- [Technology Stack](#technology-stack)
- [Installation and Setup Guide](#installation-and-setup-guide)
  - [1. Prerequisites](#1-prerequisites)
  - [2. Clone the Repository](#2-clone-the-repository)
  - [3. Install Python Dependencies](#3-install-python-dependencies)
  - [4. Configure Environment Variables](#4-configure-environment-variables)
  - [5. Configure External Services (Pinecone, Gemini, Tavily)](#5-configure-external-services-pinecone-gemini-tavily)
  - [6. Optional: Set Up Tesseract OCR](#6-optional-set-up-tesseract-ocr)
  - [7. Index Initial Knowledge Base Documents](#7-index-initial-knowledge-base-documents)
  - [8. Start the Backend and Frontend](#8-start-the-backend-and-frontend)
- [API Documentation](#api-documentation)
  - [GET /api/health](#get-apihealth)
  - [POST /api/check](#post-apicheck)
  - [POST /api/check/stream](#post-apicheckstream)
  - [GET /api/checks/recent](#get-apichecksrecent)
  - [GET /api/checks/{public_id}](#get-apicheckspublic_id)
  - [Frontend Page Routes](#frontend-page-routes)
- [Project Structure](#project-structure)
- [Data Sources and Limitations](#data-sources-and-limitations)
- [Security and Privacy](#security-and-privacy)
- [Screenshots and Demonstration](#screenshots-and-demonstration)
- [Future Improvements](#future-improvements)
- [Credits and Disclaimer](#credits-and-disclaimer)

---

## Project Overview

During typhoons, floods, earthquakes, volcanic unrest, and landslides in the Philippines, rumors and recycled screenshots frequently spread on social media faster than official updates. False or out-of-context posts—such as fabricated storm signal warnings, outdated flood photos reposted as breaking news, or unscientific earthquake predictions—can cause public panic, confusion, and unsafe decisions.

**Tama Raw?** (*"Before you share, verify."*) addresses this problem by providing an accessible web interface where citizens, students, journalists, and community responders can submit a disaster-related claim (between 5 and 1,000 characters) and receive a structured, evidence-backed assessment grounded in authoritative sources.

### Intended Users
- **General Public & Residents:** Individuals checking viral social media posts, forwarded messages, or class-suspension rumors before acting or sharing.
- **Students & Educators:** Users verifying weather, hazard, and suspension advisories and exploring educational disaster-preparedness guides.
- **Developers & Researchers:** Contributors building or extending RAG pipelines, automated agency scrapers, and temporal verification guardrails for Philippine disaster response.

### Why Authoritative Sources Matter
Disaster decisions require reliable, up-to-date facts from mandated institutions. Tama Raw prioritizes and explicitly distinguishes official Philippine government agencies—such as **PAGASA** (weather and tropical cyclones), **PHIVOLCS** (earthquakes, volcanoes, and tsunamis), **NDRRMC**, **OCD**, **DOST**, **MGB**, **DSWD**, **DOH**, **DILG**, **DepEd**, **PIA**, **PNA**, and **Local Government Units (LGUs)**—from news outlets and unverified social media posts.

---

## Features and Functionalities

### A. AI-Powered Claim Verification

Users submit disaster-related claims through the web interface (or API) and receive a structured verification assessment backed by retrieved evidence and live stage-by-stage progress updates via Server-Sent Events (SSE).

#### Verdict Classifications
Every verified disaster claim is assigned one of three verdicts:

| Verdict | Meaning |
|---|---|
| `SUPPORTED` | Claim-specific, credible, and temporally valid evidence directly confirms the core factual claim (matching hazard/event, location, and relevant timeframe). |
| `CONTRADICTED` | Claim-specific, credible, and temporally valid evidence directly refutes the claim (e.g., conflicting official signal/alert levels, agency denials, materially different figures, or established scientific consensus for general scientific claims). |
| `INSUFFICIENT_EVIDENCE` | Available retrieved evidence cannot reliably confirm or refute the claim (e.g., no claim-specific sources found, only unrelated/outdated/contextual sources retrieved, social-media-only claims without official corroboration, or specific future earthquake predictions). |

> [!IMPORTANT]
> **`INSUFFICIENT_EVIDENCE` does not automatically mean a claim is false.**
> Developing incidents, localized LGU announcements, or newly issued bulletins may not yet appear in the indexed knowledge base or web search results. Deterministic backend guardrails also prevent lack of records or scientific unpredictability (such as future earthquake predictions) from being falsely labeled as `CONTRADICTED`.

#### Additional Assessment Outputs
- **Structured Explanation:** Separated into `summary`, `evidence_assessment`, and `limitation`.
- **Evidence Strength Indicator:** A 0–4 bar quality score (`NONE`, `WEAK`, `MODERATE`, `STRONG`) computed from claim-specific source count, independent corroboration groups, source authority, and absence of conflicting stances.
- **Side-by-Side Comparison:** Bullet points comparing *"What the claim says"* (`claim_points`) against *"What official sources say"* (`source_points`, shown when claim-specific sources exist).
- **Source Classification Badges:** Each retrieved source is labeled by authority (`Official`, `News`, `Social Media`, `Other`) and relevance classification (`Claim-Specific`, `Scientific Context`, `Contextual`, `Outdated`, `Unrelated`). Unrelated sources are collapsed under a toggleable section in the UI.
- **Scope & Safety Screening:** Off-topic submissions (`UNRELATED`) and prompt-injection/secret-exfiltration attempts (`UNSAFE_INPUT`) are rejected locally before invoking external search or LLM APIs.

---

### B. Retrieval-Augmented Generation (RAG)

Tama Raw implements a deterministic, temporally aware RAG pipeline:

1. **Extraction & Preprocessing:** Official PDF bulletins, standalone hazard flyers/images (via OCR), and HTML advisories are normalized through a shared preprocessing pipeline (`backend/app/rag/text_preprocessing.py`) that cleans control characters, repeated PDF page-edge headers/footers, and HTML navigation chrome while preserving factual details, dates, warning levels, and units.
2. **Chunking:** Extracted text is split into overlapping, page-aware chunks (default `1200` characters with `200` characters overlap in batch indexers; `800`/`100` defaults in the core PDF extractor).
3. **Local Vector Embeddings:** Chunks are encoded locally into 384-dimensional normalized vectors using `sentence-transformers/all-MiniLM-L6-v2` (`backend/app/rag/embeddings.py`).
4. **Vector Storage & Metadata Filtering:** Vectors and rich provenance metadata (`source`, `title`, `url`, `page`, `agency`, `hazard_type`, `document_type`, `published_date`, `published_ts`, `valid_until`, `valid_until_ts`, `temporal_scope`, `is_current`, `is_active`, `content_hash`, `pipeline_version`) are stored in Pinecone (`disaster-report-chunks` index, `reports` namespace).
5. **Temporal Querying & Freshness Filtering:** Incoming claims are analyzed against Philippine Time (`Asia/Manila`) by `backend/app/services/temporal.py` to classify claim type (`past_event`, `current_event`, `future_forecast`, `specific_prediction`, `official_warning`, `general_scientific`), build tailored search queries, filter out expired/inactive records for current claims, and rank retrieved matches before passing them to Gemini.

---

### C. Live Web Search

Because static document indexes cannot capture every breaking announcement or local LGU advisory in real time, `/api/check` and `/api/check/stream` run **Tavily Search** (`backend/app/services/tavily_search.py`) concurrently with Pinecone retrieval:

- **Query Configuration:** Executes Tavily basic search (`search_depth="basic"`, `max_results=5`, `country="philippines"`, `timeout=10s`, `include_raw_content=False`) using temporally tailored queries and date windows (`time_range` or `start_date`/`end_date`) anchored in `Asia/Manila`.
- **Domain Prioritization:** Prefers authoritative Philippine domains (`pagasa.dost.gov.ph`, `phivolcs.dost.gov.ph`, `ndrrmc.gov.ph`, `ocd.gov.ph`, `dost.gov.ph`, `deped.gov.ph`, `pia.gov.ph`, `pna.gov.ph`, `dilg.gov.ph`, and `.gov.ph`) without excluding reputable Philippine/international news outlets.
- **Deduplication & Provenance:** Results from Pinecone and Tavily are merged and deduplicated by canonicalized URL (stripping tracking query parameters like `utm_*`, `fbclid`, `gclid`). Each citation records its retrieval origin (`pinecone`, `tavily`, or `both`) and is sorted by freshness and domain authority (capped at 8 merged sources per check). Live web snippets are never written back to Pinecone or the SQLite document registry.
- **Fault Isolation:** If Tavily fails or `TAVILY_API_KEY` is missing/invalid, verification continues using Pinecone evidence; if Pinecone fails, verification continues using Tavily evidence.

---

### D. Authoritative Government Information Sources

The codebase integrates and classifies the following authoritative sources:

- **PAGASA** (`pagasa.dost.gov.ph`):
  - Automated monitoring of the official daily public weather forecast PDF (`https://pubfiles.pagasa.dost.gov.ph/tamss/weather/pf.pdf`).
  - Local raw dataset includes Tropical Cyclone Bulletins (`data/raw/PAGASA/TCB/`), public weather forecasts (`data/raw/PAGASA/public-weather-forecast/`), and hazard/rainfall warning flyers (`data/raw/PAGASA/images/`).
- **PHIVOLCS** (`phivolcs.dost.gov.ph` & `wovodat.phivolcs.dost.gov.ph`):
  - Automated monitoring of PHIVOLCS WOVOdat English volcano bulletins (`https://wovodat.phivolcs.dost.gov.ph/bulletin/list-of-bulletin`).
  - Approved HTML advisory URL (`https://earthquake.phivolcs.dost.gov.ph/`) in `data/sources.json`.
  - Local raw dataset includes PHIVOLCS earthquake preparedness guides (`data/raw/PHIVOLCS/guides/`) and WOVOdat reference documents.
- **Additional Recognized Official Domains & Agencies:**
  - Classified automatically during live retrieval and citation building (`backend/app/services/source_classifier.py`): **NDRRMC** (`ndrrmc.gov.ph`), **OCD** (`ocd.gov.ph`), **DOST** (`dost.gov.ph`), **MGB** (`mgb.gov.ph`), **DSWD** (`dswd.gov.ph`), **DOH** (`doh.gov.ph`), **DILG** (`dilg.gov.ph`), **PIA** (`pia.gov.ph`), **PNA** (`pna.gov.ph`), **DepEd** (`deped.gov.ph`), **Official Gazette** (`officialgazette.gov.ph`), and Philippine **LGUs** (`*.gov.ph`).

---

### E. Knowledge Base Management and Automated Workers

Tama Raw provides both manual CLI ingestion tools and an automated source-monitoring worker backed by an SQLite document registry:

- **PDF & Image Ingestion (`backend/app/rag/index_pdfs.py`):**
  - Supports `.pdf`, `.jpg`, `.jpeg`, `.png`, `.tif`, and `.tiff`.
  - Extracts native embedded PDF text via `pypdf` and automatically falls back to `pymupdf` + local **Tesseract OCR** (`pytesseract`) when a page contains fewer than 20 characters of native text or when ingesting standalone images.
- **HTML Ingestion (`backend/app/rag/index_html.py`):**
  - Reads manually curated URLs from `data/sources.json`, enforces `robots.txt` checks (unless `--skip-robots` is passed for local testing), validates `text/html` content types, extracts main advisory content using `BeautifulSoup` with a `trafilatura` fallback, and computes SHA-256 content hashes.
- **Coordinated SQLite Document Registry (`backend/app/document_management/registry.py`):**
  - Default path: `data/document_registry.db` (overridable via `--registry-db` or `TAMARAW_REGISTRY_DB`).
  - Tracks logical `documents`, SHA-256 `document_versions` (`pending`, `processing`, `indexed`, `failed`, `superseded`), `document_chunks` (exact Pinecone vector ID mappings), `source_configs`, `ingestion_runs`, `ingestion_run_documents`, and `worker_locks`.
  - Guarantees atomic version transitions: unchanged content hashes are skipped without redundant embedding/Pinecone calls, new versions are indexed before old versions are marked `superseded`, and failed fetches preserve the prior active version.
  - Note: Legacy HTML tracking in `data/document-registry.json` is retained as a compatibility mirror and can be imported into SQLite via `backend/app/worker/migrate_registry.py`. Vector metadata audits and orphan cleanups are supported via `backend/app/rag/cleanup_and_migrate_vectors.py` and single-source legacy replacements via `backend/app/rag/migrate_index.py`.
- **Automated Source Worker (`backend/app/worker/`):**
  - Embedded in FastAPI's `lifespan` via `APScheduler` (`BackgroundScheduler`), running an immediate startup check per source followed by recurring checks (default: **PAGASA every 12 hours / 43,200s**, **PHIVOLCS every 1 hour / 3,600s**).
  - Also runnable independently as a standalone CLI worker (`backend.app.worker.worker`) or blocking scheduler (`backend.app.worker.scheduler`).

---

### F. Latest Checks and Shareable Results

Completed disaster claim checks (`SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE`) are automatically published to a dedicated public SQLite store (`backend/data/latest_checks.db`, strictly separate from `document_registry.db` and Pinecone):

- **Latest Checks Feed (`#latest`):** Displays paginated public checks (10 per page) with hazard category thumbnails (`Earthquake`, `Typhoon / Tropical Cyclone`, `Flood / Heavy Rainfall`, `Volcano`, `Tsunami`, `Landslide`, `Other / General Disaster`), verdict badges, claim text, summary, and Manila-localized date.
- **Search and Verdict Filtering:** Supports real-time keyword search across claim text and filtering by `All`, `Supported`, `Contradicted`, or `Insufficient`.
- **Sidebar Preview:** Displays the 3 most recent checks alongside verification results.
- **Canonical Shareable URLs & Export:** Every saved check receives a UUID `public_id` accessible at `/checks/{public_id}` (and `GET /api/checks/{public_id}` without re-running AI inference). Users can copy a formatted text summary, share/copy the canonical URL, or download a PNG share card generated client-side with `html2canvas`.
- **30-Day Retention Policy:** Public records include a fixed **30-day TTL** (`expires_at`). Expired checks are excluded from all queries (returning `404` on direct access) and purged on startup and every 24 hours by a background cleanup job. Rejected (`UNRELATED` / `UNSAFE_INPUT`) and failed requests are never stored.

---

### G. Disaster Preparedness and Emergency Resources

The frontend includes an interactive educational and preparedness hub built with vanilla HTML, CSS, and JavaScript:

- **Disaster Information Tabs (`#disaster`):** Interactive guides for **Typhoon**, **Flood**, **Earthquake**, **Volcano**, and **Landslide**, featuring:
  - Agency warning scales (PAGASA Wind Signals 1–5, Yellow/Orange/Red Rainfall Warnings, PHIVOLCS Earthquake Intensity Scale, Volcano Alert Levels 0–5, and MGB Landslide signs).
  - Hazard infographics with source credits and direct links to PAGASA, PHIVOLCS, and MGB.
  - Verification tips (e.g., checking dates on viral flood photos, understanding magnitude vs. intensity), **Before / During / After** action phases, and common seasonal myths.
- **Interactive & Printable Go-Bag Checklist:**
  - Tailored checklist items per hazard tab with a live packed counter (e.g., `0/8 packed`).
  - Automatically persists checked items in browser `localStorage` (`tamaraw.gobag.checklist.v1`) and synchronizes across tabs, with a one-click reset button.
  - **Download printable checklist** triggers `window.print()` using dedicated `@media print` A4 page styles that isolate the checklist cleanly for physical printing or PDF saving.
- **Emergency Resources (`#emergency`):** Direct links to Philippine agencies (PAGASA, PHIVOLCS, NDRRMC, DSWD, DFA) and emergency hotlines (NDRRMC, PH Red Cross, DSWD, PNP `911`, BFP).
- **Accessibility & Theme Support:** Responsive navigation, ARIA live status announcements, keyboard-focus management, and a light/dark mode toggle (`tamaraw.theme.v1` in `localStorage` with `prefers-color-scheme` detection).

---

## System Architecture

### Architecture Overview

```mermaid
flowchart LR
    User["User"] --> Frontend["Frontend (HTML/CSS/JS)"]
    Frontend -->|"POST /api/check or /api/check/stream"| FastAPI["FastAPI Backend"]
    Frontend -->|"GET /api/checks/recent or /checks/{id}"| LatestDB["SQLite (latest_checks.db)"]

    FastAPI --> Guard["Input Guard & Rate Limiter"]
    Guard --> RAG["RAG & Temporal Pipeline"]

    RAG -->|"Embed query (all-MiniLM-L6-v2)"| Pinecone["Pinecone Vector DB"]
    RAG -->|"Live web search"| Tavily["Tavily Search API"]

    Pinecone --> Merger["Source Classifier & Deduplicator"]
    Tavily --> Merger

    Merger -->|"Bounded prompt & schema"| Gemini["Google Gemini Flash-Lite"]
    Gemini --> Guardrails["Temporal & Relevance Guardrails"]
    Guardrails -->|"Save public summary (30-day TTL)"| LatestDB
    Guardrails -->|"Verification Result / SSE"| Frontend

    Worker["APScheduler / CLI Workers"] -->|"Fetch PAGASA PDF & PHIVOLCS HTML"| Ingestion["Text Preprocessing & Chunking"]
    Ingestion -->|"Check hash & map vector IDs"| RegistryDB["SQLite (document_registry.db)"]
    Ingestion -->|"Upsert embeddings"| Pinecone
```

### Component Responsibilities

| Component | Technology | Responsibility |
|---|---|---|
| **Frontend** | HTML5, CSS3, Vanilla JS, `html2canvas` | Claim submission UI, SSE progress modal, verdict & evidence rendering, Latest Checks search/filter, share-card PNG export, disaster guides, printable go-bag checklist, dark mode. |
| **API Server** | Python, FastAPI, Uvicorn | Serves REST & SSE endpoints, request size limiting, sliding-window rate limiting, in-memory TTL caching, concurrency control, CORS, and static frontend hosting. |
| **Input & Temporal Services** | Python (`re`, `unicodedata`, `zoneinfo`) | Screens prompt injections and off-topic submissions; classifies claim temporality in `Asia/Manila` and builds tailored search queries. |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` | Generates 384-dimensional normalized vector embeddings locally for both document ingestion and retrieval queries. |
| **Vector Database** | Pinecone (`pinecone` SDK) | Stores and queries chunk embeddings (`disaster-report-chunks` index, `reports` namespace) with metadata filtering for active/current/historical documents. |
| **Live Web Search** | Tavily (`tavily-python`) | Runs concurrent Philippine-localized web searches preferring official `.gov.ph` domains to complement indexed documents. |
| **LLM & Guardrails** | Google Gemini (`google-genai`, `gemini-flash-lite-latest`) | Evaluates merged evidence under strict prompt isolation (`temperature=0.0`, JSON schema) followed by deterministic Python temporal/relevance overrides. |
| **Document Registry** | SQLite (`data/document_registry.db`) | Tracks logical documents, SHA-256 content versions, Pinecone vector ID mappings, worker run logs, and source locks. |
| **Public Checks Store** | SQLite (`backend/data/latest_checks.db`) | Stores public verification summaries (`public_id`, `claim`, `verdict`, `summary`, `thumbnail_category`, `created_at`) with 30-day automatic expiration. |
| **Background Workers** | APScheduler, `pypdf`, `pymupdf`, `pytesseract`, `BeautifulSoup`, `trafilatura` | Periodically fetches PAGASA daily forecasts and PHIVOLCS WOVOdat bulletins, extracts/OCRs and cleans text, and updates Pinecone + SQLite. |

### Claim Verification Workflow

```mermaid
flowchart TD
    Start["User submits claim"] --> SizeRate["Request size check (16 KB) & rate limit (15 req / 60s)"]
    SizeRate --> InputGuard{"Input Guard: safe & disaster-related?"}
    InputGuard -->|"No (UNSAFE_INPUT / UNRELATED)"| Reject["Return ClaimRejection (not saved to Latest Checks)"]
    InputGuard -->|"Yes (ALLOW)"| Temporal["Analyze temporality in Asia/Manila & build queries"]
    Temporal --> Cache{"In-memory cache hit (300s TTL)?"}
    Cache -->|"Yes"| ReturnCached["Return cached ClaimAssessment"]
    Cache -->|"No"| ParallelFetch["Run Pinecone retrieval & Tavily live search concurrently"]

    ParallelFetch --> Merge["Deduplicate URLs, classify domain authority, check freshness (max 8 sources)"]
    Merge --> HasSources{"Any usable sources?"}
    HasSources -->|"No"| InsufficientEmpty["Return INSUFFICIENT_EVIDENCE without calling Gemini"]
    HasSources -->|"Yes"| GeminiCall["Call Gemini Flash-Lite with untrusted XML boundaries & JSON schema"]

    GeminiCall --> Guardrails["Apply temporal & source-classification guardrails"]
    Guardrails --> Strength["Compute EvidenceStrength & sort citations"]
    Strength --> Persist["Save summary to latest_checks.db (30-day TTL)"]
    Persist --> FinalResult["Return ClaimAssessment (or SSE result event)"]
```

---

## Technology Stack

Verified directly against [`pyproject.toml`](pyproject.toml), backend modules, and [`frontend/`](frontend):

| Category | Technology | Purpose in Tama Raw |
|---|---|---|
| **Language** | Python `>= 3.14`, JavaScript (ES Modules), HTML5, CSS3 | Backend API/RAG pipeline and zero-build vanilla frontend. |
| **Web Framework** | `fastapi[standard]` (`>=0.142.1`) | Async REST endpoints, SSE streaming, CORS/size middleware, and static file serving. |
| **LLM SDK** | `google-genai` (`>=1.0.0`) | Calls `gemini-flash-lite-latest` with structured JSON schema output and retry handling. |
| **Embeddings** | `sentence-transformers` (`>=5.1.0`) | Runs `sentence-transformers/all-MiniLM-L6-v2` locally for 384-d cosine embeddings. |
| **Vector Store** | `pinecone` (`>=7.0.0`) | Serverless vector index storage, metadata filtering, and semantic retrieval. |
| **Live Search** | `tavily-python` (`>=0.8.5`) | Real-time Philippine-localized web search for breaking advisories and LGU/news updates. |
| **Databases** | SQLite (`sqlite3`, WAL mode) | Document version/vector registry (`document_registry.db`) and 30-day public checks (`latest_checks.db`). |
| **Scheduling** | `apscheduler` (`>=3.11.0`) | Runs startup and periodic PAGASA/PHIVOLCS ingestion and daily expired-check cleanup. |
| **PDF & OCR** | `pypdf`, `pymupdf`, `pytesseract`, `pillow` | Native PDF text extraction, page rasterization, and Tesseract OCR for scanned PDFs/images. |
| **HTML Extraction** | `beautifulsoup4`, `trafilatura`, `requests`, `certifi` | `robots.txt`-aware fetching, TLS verification, and advisory content extraction. |
| **Configuration** | `python-dotenv` (`>=1.0.0`) | Loads environment variables from the repository-root `.env` file. |
| **Frontend Export** | `html2canvas` (`frontend/vendor/html2canvas.min.js`) | Client-side PNG share card generation without external CDN dependencies. |
| **Package Manager** | `uv` (`uv.lock`) | Reproducible Python virtual environment and dependency management. |

---

## Installation and Setup Guide

### 1. Prerequisites

- **Python 3.14+** (required by [`pyproject.toml`](pyproject.toml))
- **[uv](https://docs.astral.sh/uv/)** (recommended, as the project uses `uv.lock`; standard `pip`/`venv` is also possible if dependencies from `pyproject.toml` are installed)
- **Git**
- **API Keys:**
  - [Google AI Studio / Gemini API key](https://aistudio.google.com/) (`GEMINI_API_KEY`)
  - [Pinecone API key](https://www.pinecone.io/) (`PINECONE_API_KEY`)
  - [Tavily API key](https://tavily.com/) (`TAVILY_API_KEY`)
- **Optional (for OCR on scanned PDFs/images):** [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on your system.

### 2. Clone the Repository

```bash
git clone https://github.com/lukebaldovino/disaster-misinformation-checker.git
cd disaster-misinformation-checker
```

### 3. Install Python Dependencies

Using `uv` (recommended):

```bash
uv sync
```

<details>
<summary>Alternative: Standard Python venv</summary>

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install "fastapi[standard]>=0.142.1" "google-genai>=1.0.0" "pillow>=13.0.0" "pinecone>=7.0.0" "pymupdf>=2.0" "pypdf>=6.19.0" "pytesseract>=0.3.13" "python-dotenv>=1.0.0" "beautifulsoup4>=4.13.0" "apscheduler>=3.11.0" "certifi>=2025.10.5" "requests>=2.32.0" "sentence-transformers>=5.1.0" "trafilatura>=2.0.0" "tavily-python>=0.8.5"
```

</details>

### 4. Configure Environment Variables

Copy [`.env.example`](.env.example) to `.env` at the repository root and fill in your API keys. **Never commit `.env` to version control.**

#### `.env.example` Template

```ini
TAVILY_API_KEY=your_tavily_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
```

#### All Supported Environment Variables

Verified from the backend source code:

| Variable | Required | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | Yes (for verification) | — | Google Gemini API key used by `google-genai`. |
| `PINECONE_API_KEY` | Yes (for RAG indexing/retrieval) | — | Pinecone API key for `disaster-report-chunks`. |
| `TAVILY_API_KEY` | Recommended | — | Tavily Search API key for live web evidence (Pinecone-only fallback occurs if unset). |
| `GEMINI_MODEL` | No | `gemini-flash-lite-latest` | Overrides the Gemini model name in `llm.py`. |
| `TAMARAW_REGISTRY_DB` | No | `data/document_registry.db` | Path to the SQLite document registry database. |
| `TAMARAW_LATEST_CHECKS_DB` | No | `backend/data/latest_checks.db` | Path to the SQLite public verification history database. |
| `TAMARAW_CORS_ORIGINS` | No | `http://127.0.0.1:5500,http://localhost:5500` | Comma-separated allowed CORS origins (wildcard `*` is ignored). |
| `TAMARAW_MAX_REQUEST_BYTES` | No | `16384` | Maximum allowed `POST /api/check*` request body size in bytes (min `1024`). |
| `TAMARAW_RATE_LIMIT_REQUESTS` | No | `15` | Max requests per client window on check endpoints. |
| `TAMARAW_RATE_LIMIT_WINDOW_SECONDS` | No | `60` | Sliding rate-limit window duration in seconds. |
| `TAMARAW_TRUST_PROXY` | No | unset | Set to `1` only behind a trusted reverse proxy to read `X-Forwarded-For`. |
| `TAMARAW_CHECK_CACHE_TTL_SECONDS` | No | `300` | In-memory assessment cache TTL in seconds (`0` disables caching). |
| `TAMARAW_CHECK_CACHE_MAX_ITEMS` | No | `256` | Maximum cached claim assessments in memory (min `16`). |
| `TAMARAW_MAX_CONCURRENT_CHECKS` | No | `6` | Maximum concurrent claim verification pipelines per event loop. |
| `TAMARAW_CONCURRENCY_TIMEOUT_SECONDS` | No | `15` | Seconds to wait for a concurrency slot before returning `503`. |
| `TAMARAW_GEMINI_MAX_ATTEMPTS` | No | `3` | Total Gemini API call attempts before failing. |
| `TAMARAW_GEMINI_RETRY_DELAY_SECONDS` | No | `1.5` | Base exponential backoff delay between Gemini retries. |
| `TAMARAW_GEMINI_TIMEOUT_MS` | No | `25000` | HTTP timeout in milliseconds for Gemini requests. |
| `TAMARAW_PAGASA_FORECAST_URL` | No | `https://pubfiles.pagasa.dost.gov.ph/tamss/weather/pf.pdf` | Override URL for the PAGASA daily forecast worker. |
| `TAMARAW_PAGASA_INTERVAL_SECONDS` | No | `43200` | PAGASA worker polling interval (12 hours). |
| `TAMARAW_PHIVOLCS_INTERVAL_SECONDS` | No | `3600` | PHIVOLCS WOVOdat polling interval (1 hour). |
| `TAMARAW_CA_BUNDLE` | No | `certifi.where()` | Custom PEM CA bundle path for HTTPS requests in HTML/worker ingestion. |
| `TAMARAW_INSECURE_TLS` | No | unset | Set to `1` only for local troubleshooting to disable TLS verification in HTML/worker ingestion. |
| `TESSERACT_CMD` | No | system `PATH` | Explicit path to the `tesseract` executable for OCR ingestion. |

### 5. Configure External Services (Pinecone, Gemini, Tavily)

1. **Pinecone:**
   - Create an API key in the Pinecone console and set `PINECONE_API_KEY` in `.env`.
   - When indexing or initializing `PineconeRetriever`, if the index `disaster-report-chunks` does not exist yet, the backend automatically creates a serverless index (`dimension=384`, `metric=cosine`, `cloud=aws`, `region=us-east-1`) and uses the `reports` namespace.
2. **Gemini API:**
   - Generate an API key in Google AI Studio and set `GEMINI_API_KEY` in `.env`.
   - Default model is `gemini-flash-lite-latest`.
3. **Tavily API:**
   - Generate an API key from Tavily and set `TAVILY_API_KEY` in `.env` to enable live web search alongside Pinecone retrieval.

### 6. Optional: Set Up Tesseract OCR

OCR is only required when ingesting scanned/image-only PDFs or standalone images (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`). On Windows, install Tesseract OCR and either add its directory to `PATH` or set `TESSERACT_CMD` in your environment (e.g., `C:\Program Files\Tesseract-OCR\tesseract.exe`).

### 7. Index Initial Knowledge Base Documents

From the repository root:

```powershell
# Index PDFs/images from a folder (note: index_pdfs iterates files directly inside --data-dir, non-recursively)
uv run python -m backend.app.rag.index_pdfs --data-dir data\raw\PHIVOLCS\guides --registry-db data\document_registry.db

# Index a single PDF file
uv run python -m backend.app.rag.index_pdfs --data-dir "data\raw\PAGASA\TCB\TCB#9_maymay.pdf" --registry-db data\document_registry.db

# Index historical TCBs (marks is_current=False, temporal_scope="historical")
uv run python -m backend.app.rag.index_pdfs --data-dir data\raw\PAGASA\TCB --registry-db data\document_registry.db --historical

# Index official HTML advisories listed in data/sources.json
uv run python -m backend.app.rag.index_html --registry-db data\document_registry.db
```

You can also run the automated PAGASA/PHIVOLCS source worker manually:

```powershell
# Dry run (discovers and extracts without writing to Pinecone)
uv run python -m backend.app.worker.worker --source PAGASA --dry-run
uv run python -m backend.app.worker.worker --source PHIVOLCS --dry-run

# Live one-shot run for all supported automated sources
uv run python -m backend.app.worker.worker --all
```

### 8. Start the Backend and Frontend

#### Option A: Serve Everything via FastAPI (Recommended)

FastAPI serves both the `/api/*` endpoints and the frontend static files at `http://127.0.0.1:8000`, and automatically starts the background PAGASA/PHIVOLCS APScheduler workers and 30-day check cleanup job:

```powershell
uv run uvicorn main:app --app-dir backend/app --reload
```

Open `http://127.0.0.1:8000` in your browser.

#### Option B: Separate Frontend Dev Server

If you prefer serving `frontend/` separately (e.g., on port `5500` with Python's HTTP server or VS Code Live Server), `frontend/api.js` automatically detects port `5500` and points API calls to `http://127.0.0.1:8000`:

```powershell
# Terminal 1: Start FastAPI backend
uv run uvicorn main:app --app-dir backend/app --reload

# Terminal 2: Start static frontend server
cd frontend
uv run python -m http.server 5500
```

Open `http://127.0.0.1:5500` in your browser. To point the frontend at a non-default backend URL, define `window.TAMARAW_API_BASE_URL` before loading `app.js`.

---

## API Documentation

All API routes are mounted under `/api` (plus health check at `/api/health`).

### `GET /api/health`

Health check endpoint.

- **Response (`200 OK`):**

```json
{
  "status": "ok"
}
```

---

### `POST /api/check`

Synchronously verifies a submitted disaster-related claim and returns either a `ClaimAssessment` or a `ClaimRejection`.

- **Rate Limit:** 15 requests per 60 seconds per client IP (configurable).
- **Max Body Size:** 16,384 bytes (configurable).
- **Request Body (`ClaimRequest`):**
  - `claim` (`string`, required): 5 to 1,000 characters after trimming and stripping control characters (raw input capped at 4,000 characters).

```json
{
  "claim": "Flood warning in Batangas"
}
```

- **Successful Response (`200 OK` — `ClaimAssessment`):**

```json
{
  "claim": "Flood warning in Batangas",
  "verdict": "SUPPORTED",
  "verdict_summary": "Official advisories confirm this claim.",
  "explanation": {
    "summary": "PAGASA's advisory matches the submitted claim.",
    "evidence_assessment": "An official PAGASA advisory directly confirms the reported warning.",
    "limitation": "Only one official source was retrieved at check time."
  },
  "comparison": {
    "claim_points": [
      "Flood warning issued in Batangas"
    ],
    "source_points": [
      "PAGASA issued matching flood advisory for Batangas"
    ]
  },
  "evidence_strength": {
    "level": "MODERATE",
    "label": "Moderate",
    "bars": 3,
    "source_count": 1,
    "independent_source_count": 1,
    "summary": "Moderate · 1 source"
  },
  "claim_type": "official_warning",
  "sources_retrieved": 1,
  "relevant_sources": 1,
  "scientific_context_sources": 0,
  "verification_timestamp": "2026-12-01T18:30:00+08:00",
  "sources": [
    {
      "id": "S1",
      "title": "Live advisory",
      "source_name": "PAGASA",
      "domain": "pagasa.dost.gov.ph",
      "url": "https://www.pagasa.dost.gov.ph/advisory",
      "source_type": "official_agency",
      "source_type_label": "Official",
      "subtitle": "Official weather advisory · pagasa.dost.gov.ph",
      "is_official": true,
      "origin": "tavily",
      "relevance": "high",
      "stance": "supports",
      "classification": "RELEVANT",
      "classification_label": "Claim-Specific",
      "date": "2026-12-01"
    }
  ],
  "public_id": "550e8400-e29b-41d4-a716-446655440000",
  "created_at": "2026-12-01T10:30:00.000000Z"
}
```

- **Rejection Response (`200 OK` — `ClaimRejection`):**
  Returned when local input screening classifies the submission as `UNRELATED` or `UNSAFE_INPUT`. Rejected submissions are not saved to `latest_checks.db`.

```json
{
  "status": "REJECTED",
  "reason_code": "UNRELATED",
  "claim": "How to cook sinigang?",
  "title": "Unrelated to disaster information",
  "explanation": "Tama Raw only verifies Philippine disaster, weather, hazard, and official emergency-agency claims (such as PAGASA, PHIVOLCS, NDRRMC, or LGU advisories). Please submit a disaster-related claim or question."
}
```

- **Possible Error Responses:**
  - `413 Content Too Large`: Request body exceeds `TAMARAW_MAX_REQUEST_BYTES`.
  - `422 Unprocessable Content`: Missing `claim`, blank text, length `< 5` or `> 1000` characters, or raw length `> 4000`.
  - `429 Too Many Requests`: Sliding-window rate limit exceeded (includes `Retry-After` header).
  - `502 Bad Gateway`: Gemini returned invalid/malformed JSON or non-503 upstream failure.
  - `503 Service Unavailable`: Concurrency timeout, missing `GEMINI_API_KEY`, or Gemini `503` / server unavailability.

---

### `POST /api/check/stream`

Server-Sent Events (`text/event-stream`) endpoint used by the web frontend to stream live verification pipeline progress before delivering the final result.

- **Request Body:** Same `ClaimRequest` JSON as `POST /api/check`.
- **Rate Limit & Validation:** Same `413`, `422`, and `429` pre-stream checks as `POST /api/check`.
- **SSE Event Types:**
  - `stage`: Progress updates for stages `reading_claim`, `gathering_evidence`, `analyzing_evidence`, and `preparing_verdict` with `status` (`in_progress`, `completed`, `failed`, `skipped`) and `detail`.
  - `result`: Final `ClaimAssessment` JSON payload.
  - `rejected`: Final `ClaimRejection` JSON payload.
  - `error`: Streamed error payload containing `stage`, `status_code`, `detail`, and `retryable`.

```text
event: stage
data: {"stage": "reading_claim", "status": "in_progress", "detail": "Validating claim, safety, and disaster relevance..."}

event: stage
data: {"stage": "gathering_evidence", "status": "completed", "detail": "Collected 3 sources for analysis."}

event: result
data: {"claim": "...", "verdict": "SUPPORTED", ...}
```

---

### `GET /api/checks/recent`

Returns non-expired public verification summaries ordered newest-first, with search, verdict filtering, and pagination.

- **Query Parameters:**
  - `search` (`string`, optional, max length `200`): Case-insensitive substring filter on `claim`.
  - `verdict` (`SUPPORTED | CONTRADICTED | INSUFFICIENT_EVIDENCE`, optional): Filters by verdict.
  - `limit` (`int`, optional, default `10`, min `1`, max `50`): Page size.
  - `offset` (`int`, optional, default `0`, min `0`, max `10000`): Pagination offset.
- **Successful Response (`200 OK` — `RecentChecksResponse`):**

```json
{
  "items": [
    {
      "public_id": "550e8400-e29b-41d4-a716-446655440000",
      "claim": "Taal Volcano Alert Level 1 advisory",
      "verdict": "SUPPORTED",
      "summary": "PHIVOLCS confirms Alert Level 1 remains hoisted.",
      "thumbnail_category": "Volcano",
      "created_at": "2026-12-01T10:30:00.000000Z"
    }
  ],
  "total": 1,
  "limit": 10,
  "offset": 0,
  "has_more": false
}
```

- **Possible Error Responses:**
  - `422 Unprocessable Content`: Invalid `verdict`, `limit`, `offset`, or `search` length.
  - `500 Internal Server Error`: Database query failure (`"Latest checks are temporarily unavailable."`).

---

### `GET /api/checks/{public_id}`

Retrieves a single non-expired public check summary by its canonical UUID without triggering retrieval or AI inference.

- **Path Parameter:**
  - `public_id` (`string`, required): Canonical 36-character UUID.
- **Successful Response (`200 OK` — `PublicCheckItem`):**

```json
{
  "public_id": "550e8400-e29b-41d4-a716-446655440000",
  "claim": "Taal Volcano Alert Level 1 advisory",
  "verdict": "SUPPORTED",
  "summary": "PHIVOLCS confirms Alert Level 1 remains hoisted.",
  "thumbnail_category": "Volcano",
  "created_at": "2026-12-01T10:30:00.000000Z"
}
```

- **Possible Error Responses:**
  - `404 Not Found`: Invalid UUID format, unknown `public_id`, or record expired after 30 days (`"Verification result not found or has expired."`).
  - `500 Internal Server Error`: Database read failure.

---

### Frontend Page Routes

When served via FastAPI (`backend/app/main.py`):
- `GET /`: Serves `frontend/index.html`.
- `GET /checks/{public_id}`: Serves `frontend/index.html` for client-side shared result rendering.
- `GET /assets/*` and `GET /vendor/*`: Static mounts for images, infographics, icons, and `html2canvas.min.js`.

---

## Project Structure

```text
disaster-misinformation-checker/
├── .env.example                       # Environment variable template (no real secrets)
├── pyproject.toml                     # Python >=3.14 project metadata and dependencies
├── uv.lock                            # Locked dependency versions for uv
├── README.md                          # Project documentation
├── docs/
│   ├── developer-readme.md            # Internal developer ingestion & worker notes
│   └── document-registry.md           # SQLite document registry schema & workflow notes
├── data/
│   ├── sources.json                   # Curated official HTML advisory URLs (PHIVOLCS)
│   ├── document-registry.json         # Legacy JSON registry mirror for HTML ingestion
│   └── raw/                           # Local source documents (PAGASA TCBs/forecasts/flyers, PHIVOLCS guides)
├── frontend/
│   ├── index.html                     # Single-page UI (checker, latest checks, disaster info, emergency, about)
│   ├── style.css                      # Light/dark theme styles and @media print A4 checklist layout
│   ├── api.js                         # REST + SSE API client and response schema validators
│   ├── app.js                         # UI orchestration, loading stages, checklist state, routing, theme toggle
│   ├── latest-checks.js               # Latest Checks search, verdict filter, pagination, and sidebar preview
│   ├── result-renderer.js             # Verdict card, evidence strength, comparison, and source badge renderer
│   ├── share-card.js                  # Canonical check URLs, clipboard summary, and PNG card export
│   ├── vendor/html2canvas.min.js      # Bundled client-side DOM-to-PNG library
│   └── assets/                        # Agency seals, verdict icons, hazard thumbnails, and infographics
└── backend/
    └── app/
        ├── main.py                    # FastAPI app, lifespan APScheduler workers, CORS, request size middleware
        ├── api/routes/
        │   └── checker.py             # /check, /check/stream, /checks/recent, /checks/{public_id}, cache & rate limit
        ├── models/
        │   └── claims.py              # Pydantic request/response, citation, strength, and rejection models
        ├── services/
        │   ├── input_guard.py         # Prompt-injection & disaster-relevance pre-screening
        │   ├── temporal.py            # Asia/Manila claim classification, query generation & freshness rules
        │   ├── tavily_search.py       # Tavily live web search integration with official-domain preference
        │   ├── source_classifier.py   # URL canonicalization, deduplication & domain-authority classification
        │   ├── llm.py                 # Gemini Flash-Lite verification, XML isolation, retries & guardrails
        │   ├── evidence_strength.py   # Quality-based evidence strength calculation (0–4 bars)
        │   ├── latest_checks_db.py    # SQLite repository for public checks with 30-day TTL
        │   ├── thumbnail_classifier.py# Deterministic hazard category classifier for Latest Checks thumbnails
        │   └── rate_limit.py          # Thread-safe in-memory sliding-window rate limiter
        ├── rag/
        │   ├── text_preprocessing.py  # Shared deterministic normalizer for PDF, OCR, and HTML text
        │   ├── pdf_ingestion.py       # PDF extraction (pypdf) with pymupdf + Tesseract OCR fallback
        │   ├── html_ingestion.py      # robots.txt-aware HTML fetching and BeautifulSoup/trafilatura extraction
        │   ├── embeddings.py          # Local all-MiniLM-L6-v2 SentenceTransformer loader & encoder
        │   ├── retrieval.py           # Pinecone index wrapper, temporal filtering & search_similar_chunks
        │   ├── index_pdfs.py          # Batch CLI for PDF/image ingestion into Pinecone (+ optional SQLite)
        │   ├── index_html.py          # Batch CLI for data/sources.json HTML ingestion
        │   ├── document_registry.py   # Legacy JSON registry helper
        │   ├── migrate_index.py       # Safe single-source vector replacement CLI
        │   └── cleanup_and_migrate_vectors.py # Pinecone/SQLite audit, orphan detection & metadata migration
        ├── document_management/
        │   ├── registry.py            # Authoritative SQLite DocumentRegistry schema & lifecycle queries
        │   ├── registry_models.py     # Dataclasses and VersionStatus enum
        │   ├── hashing.py             # SHA-256 content hashing and stable document IDs
        │   ├── ingestion_manager.py   # Atomic coordinator between extraction, SQLite registry & Pinecone
        │   └── version_manager.py     # Public registry exports
        └── worker/
            ├── worker.py              # One-shot CLI worker (--source PAGASA/PHIVOLCS or --all)
            ├── scheduler.py           # Standalone blocking APScheduler CLI
            ├── source_checker.py      # Retry-enabled source discovery, extraction & IngestionManager runner
            ├── vector_writer.py       # PineconeVectorWriter adapter for IngestionManager
            ├── models.py              # DiscoveredDocument & DiscoveryResult dataclasses
            └── adapters/
                ├── base.py            # SourceAdapter protocol and HTTP fetch helper
                ├── pagasa.py          # PAGASA daily forecast PDF adapter
                ├── phivolcs.py        # PHIVOLCS WOVOdat volcano bulletin listing adapter
                └── registry.py        # Adapter builder helper
```

*(Unit test files `test_*.py` are co-located across `backend/app/api/routes/`, `backend/app/services/`, `backend/app/rag/`, `backend/app/document_management/`, and `backend/app/worker/`.)*

---

## Data Sources and Limitations

### Where Information Comes From
1. **Indexed Knowledge Base (Pinecone):** Official PDFs, OCR-processed flyers/bulletins, and HTML advisories ingested via the RAG CLI tools and automated PAGASA/PHIVOLCS workers.
2. **Live Web Search (Tavily):** Real-time web search snippets localized to the Philippines (`country="philippines"`), preferring official `.gov.ph` domains alongside credible news reports.

### Key Limitations
- **Not a Replacement for Official Authorities:** Tama Raw is an informational verification aid. It does not dispatch emergency assistance or issue evacuation orders. Always follow official announcements from **PAGASA**, **PHIVOLCS**, **NDRRMC**, and your **Local Government Unit (LGU)**.
- **Knowledge Base & Ingestion Lag:** Automated checks run periodically (every 12 hours for PAGASA's daily forecast PDF and every 1 hour for PHIVOLCS WOVOdat volcano bulletins by default). Newly released advisories, typhoon bulletins not yet automated, or hyper-local barangay/municipal posts may not appear immediately.
- **External Search Dependency:** Live web coverage relies on Tavily search snippets (`include_raw_content=False`); full linked pages are not crawled at query time, and search availability depends on API quota and network reachability.
- **AI Assessment Nuance:** While Gemini Flash-Lite runs with `temperature=0.0`, strict prompt isolation, and deterministic post-processing guardrails, ambiguous wording, typos, or rapidly evolving events can still result in incomplete or conservative assessments.
- **Interpreting `INSUFFICIENT_EVIDENCE`:** An `INSUFFICIENT_EVIDENCE` verdict means the retrieved sources did not provide enough claim-specific, date-verified evidence to confirm or refute the statement—**it is not proof that a claim is false or that an event did not happen**.
- **Shared Public Link Detail Scope:** Publicly saved checks in `latest_checks.db` store the claim, verdict, summary, hazard thumbnail category, and timestamp for 30 days. Opening a shared `/checks/{public_id}` link displays that saved summary rather than re-running AI verification or storing the original source list.

---

## Security and Privacy

The following protections are implemented in the repository:

- **API Key & Secret Isolation:** `PINECONE_API_KEY`, `GEMINI_API_KEY`, and `TAVILY_API_KEY` are read exclusively on the backend via environment variables / `.env`. Frontend JavaScript never receives or embeds backend credentials, and `.gitignore` excludes `.env`, `.env.*`, and local SQLite databases.
- **Input Validation & Size Limits:**
  - `RequestSizeLimitMiddleware` rejects `POST /api/check*` payloads larger than `16,384` bytes (`413`) before JSON parsing.
  - `ClaimRequest` strips ASCII control characters and enforces a `5`–`1,000` character claim length (`4,000` raw max).
- **Prompt Injection Defense in Depth:**
  - `input_guard.py` performs local NFKC Unicode normalization, invisible-character removal, spaced-letter/leetspeak deobfuscation, and regex screening for instruction overrides, role hijacking, delimiter spoofing, and secret exfiltration.
  - `source_classifier.py` strips boundary tags (`<untrusted_claim>`, `<untrusted_evidence>`, `<system>`, etc.) from untrusted text.
  - `llm.py` encloses user claims in `<untrusted_claim>` and all retrieved documents/webpages in `<untrusted_evidence>` tags, enforces a strict JSON response schema, and uses deterministic Python guardrails.
- **Safe URL & DOM Rendering:**
  - `sanitize_http_url()` permits only `http`/`https` URLs without embedded credentials and strips tracking parameters.
  - Frontend rendering (`result-renderer.js`, `latest-checks.js`, `share-card.js`) constructs DOM nodes with `textContent` rather than interpolating untrusted API data as raw HTML, and validates external links (`http:`/`https:` with `rel="noopener noreferrer"`).
- **Rate Limiting & Concurrency Bounds:**
  - In-memory sliding-window rate limiter (`15` requests per `60` seconds per client IP; `X-Forwarded-For` is ignored unless `TAMARAW_TRUST_PROXY=1`).
  - Concurrency semaphore limits simultaneous verification tasks (`6` by default) to protect upstream quotas.
- **Logging Hygiene & Public History Privacy:**
  - Server error logs avoid printing raw claim text, API keys, or local database paths on failure.
  - **Privacy Note on Public History:** Do not submit personally identifiable information (PII) or sensitive private details in claims. Any disaster-related claim that completes verification (`SUPPORTED`, `CONTRADICTED`, or `INSUFFICIENT_EVIDENCE`) is automatically published to the public **Latest Checks** feed (`latest_checks.db`) for 30 days.

---

## Screenshots and Demonstration

> [!NOTE]
> UI screenshots have not yet been captured in this repository. Add screenshots under a folder such as `docs/screenshots/` and update the links below once available.

| View | Placeholder |
|---|---|
| **Homepage & Claim Submission** | `![Homepage and Claim Submission](docs/screenshots/homepage.png)` *(Placeholder — add screenshot of the `#check` hero and claim input form)* |
| **Live Verification Progress Modal** | `![Verification Progress](docs/screenshots/loading-stages.png)` *(Placeholder — add screenshot of the 4-stage SSE verification overlay)* |
| **Verification Results & Explanation** | `![Verification Results](docs/screenshots/verification-result.png)` *(Placeholder — add screenshot of the verdict banner, evidence strength meter, and comparison card)* |
| **Evidence & Source Citations** | `![Evidence and Sources](docs/screenshots/evidence-sources.png)` *(Placeholder — add screenshot of classified Official/News/Context source cards)* |
| **Latest Checks Feed** | `![Latest Checks](docs/screenshots/latest-checks.png)` *(Placeholder — add screenshot of `#latest` search, verdict filter chips, and hazard thumbnails)* |
| **Disaster Preparedness & Checklist** | `![Disaster Preparedness Checklist](docs/screenshots/preparedness-checklist.png)` *(Placeholder — add screenshot of `#disaster` hazard tabs and interactive go-bag checklist)* |

---

## Future Improvements

The following items represent **planned or proposed future enhancements** (not currently implemented):

- **Expanded Automated Agency Adapters:** Add automated workers beyond PAGASA daily forecasts and PHIVOLCS WOVOdat bulletins—such as PAGASA Tropical Cyclone Bulletins (TCB), PHIVOLCS earthquake tables, NDRRMC Situational Reports, and DENR-MGB landslide advisories.
- **Persistent Full-Detail Shared Reports:** Optionally store structured explanations, comparison points, and source citations alongside `latest_checks.db` so `/checks/{public_id}` displays full verification details.
- **URL & Image Claim Input:** Support submitting social media links or uploading rumor screenshots (OCR-to-claim) directly from the frontend claim tabs.
- **Enhanced Retrieval & Hybrid Search:** Combine dense vector similarity (`all-MiniLM-L6-v2`) with sparse keyword/BM25 or reranking to improve recall on exact storm names, bulletin numbers, and municipality names.
- **Expanded Multilingual Support:** Improve Filipino, Taglish, and regional Philippine language handling across input screening, query expansion, and explanations.
- **Production Deployment & Observability:** Add Docker/container configuration, structured metrics/logging dashboards, and persistent distributed caching/rate-limiting (e.g., Redis) for multi-worker deployments.

---

## Credits and Disclaimer

### Project
**Tama Raw?** — Disaster Information & Claim Verification Platform.

### Authoritative Information Sources Acknowledged
- **PAGASA** (Philippine Atmospheric, Geophysical and Astronomical Services Administration) — Weather forecasts, rainfall warnings, and tropical cyclone bulletins.
- **PHIVOLCS** (Philippine Institute of Volcanology and Seismology) — Earthquake, volcano, and tsunami advisories and preparedness guides.
- **NDRRMC** (National Disaster Risk Reduction and Management Council) & **OCD** (Office of Civil Defense).
- **DOST**, **DENR-MGB**, **DSWD**, **DOH**, **DILG**, **DepEd**, **PIA**, **PNA**, and Philippine **Local Government Units (LGUs)**.

### Technology Acknowledgments
Built with [FastAPI](https://fastapi.tiangolo.com/), [Sentence Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`), [Pinecone](https://www.pinecone.io/), [Google Gemini](https://ai.google.dev/), [Tavily](https://tavily.com/), [APScheduler](https://apscheduler.readthedocs.io/), [PyPDF](https://pypdf.readthedocs.io/), [PyMuPDF](https://pymupdf.readthedocs.io/), [Tesseract OCR](https://github.com/tesseract-ocr/tesseract), [BeautifulSoup](https://www.crummy.com/software/BeautifulSoup/), [Trafilatura](https://trafilatura.readthedocs.io/), and [html2canvas](https://html2canvas.hertzen.com/).

### Disclaimer
> **Tama Raw?** is an AI-assisted informational verification tool designed to help users evaluate disaster-related claims against retrieved public advisories and web search results. AI-generated assessments and automated retrieval pipelines may be incomplete, delayed, or inaccurate, especially during rapidly developing emergencies. **This platform is not an official government agency and must not replace official advisories, warnings, or evacuation instructions from PAGASA, PHIVOLCS, NDRRMC, or your Local Government Unit.** In any emergency, prioritize official channels and local authorities.
