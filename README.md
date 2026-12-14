# CampaignForge AI

An end-to-end **Digital Marketing, Creative Collateral & Social Media Campaign Agent** built directly on official SDKs (`google-genai`, `Pillow`, `pymupdf`, `faiss-cpu`, `rank-bm25`, `ddgs`/Tavily/Serper, Hugging Face FLUX, FastAPI + APScheduler + SQLAlchemy, and the official Python `mcp` SDK) — **without LangChain or LlamaIndex**.

Given a single campaign prompt, CampaignForge AI:
1. Retrieves verified brand guidelines, visual specs, pricing, and SLAs from company PDFs via **Hybrid Vector + BM25 Reciprocal Rank Fusion (RRF)** with mandatory `[Doc Name, Page X]` citations.
2. Enforces **Two-Tier Brand Memory** across turns and across sessions (hex colors, tone rules, prohibited claims, and episodic campaign learnings).
3. Researches live competitors and platform trends via web search.
4. Computes a deterministic integer-cent budget & daily posting schedule exported to CSV.
5. Generates platform-sized `.png` banners (**LinkedIn `1200x628`**, **Instagram `1080x1080`**, **YouTube `1280x720`**) with automatic brand palette injection.
6. Queues posts into a SQLite/Postgres publishing service and exports a compliance-audited **`outputs/copy_deck.md`**.

---

## System Architecture

```text
                        ┌─────────────────────────────────────────┐
                        │        User / CLI / MCP Client          │
                        └────────────────────┬────────────────────┘
                                             │
                                             ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                    Schema-Validated Agent Loop (max_iterations = 8)                 │
│  cf_agent/agent/loop.py  •  cf_agent/llm/client.py  •  cf_agent/schemas.py          │
└──────┬──────────────────────┬───────────────────────┬──────────────────────┬────────┘
       │                      │                       │                      │
       ▼                      ▼                       ▼                      ▼
┌──────────────┐     ┌─────────────────┐     ┌────────────────┐     ┌────────────────┐
│ Pillar 3 RAG │     │ Pillar 4 Memory │     │ Pillar 2 Tools │     │ Publishing API │
│ FAISS + BM25 │     │ Short-Term +    │     │ Banner PNGs    │     │ FastAPI +      │
│ RRF + Filter │     │ Long-Term DB    │     │ Search + CSV   │     │ APScheduler    │
└──────┬───────┘     └────────┬────────┘     └───────┬────────┘     └───────┬────────┘
       │                      │                      │                      │
       ▼                      ▼                      ▼                      ▼
 data/brand_docs/     outputs/brand_memory.db  outputs/banners/     outputs/scheduler_queue.db
 (7 Brand PDFs)       (Rules + Learnings)      outputs/*.csv        outputs/copy_deck.md
```

---

## Implemented Pillars (Week 1)

### Pillar 1 — Strict Contracts, LLM Client & Cost Telemetry
- **Strict Pydantic Schemas (`cf_agent/schemas.py`):** `CampaignBlueprint`, `ChannelSplit` (sum-to-100 invariant), `CreativeBrief` (strips caller-supplied dimensions and derives exact `PLATFORM_SPECS`), `TargetAudience`, `ToolSpec`, `ToolCall`, and `ToolResult`.
- **Resilient LLM Wrapper (`cf_agent/llm/`):**
  - `GeminiProvider` using `google-genai` (`gemini-3.5-flash-lite`), extracting function calls while ignoring internal reasoning/thought parts.
  - `LLMClient` with exponential backoff + jitter for transient HTTP/network errors, mid-stream failure protection (never retries after tokens are emitted), and automatic `generate_structured` JSON schema repair (`max_repairs=2`).
  - `CostTracker` + `pricing.py` tracking prompt/completion tokens, retries, latency, and estimated USD cost per call.

### Pillar 2 — Validated Marketing Tools, Async Publishing & MCP Server
- **Tool Registry (`cf_agent/tools/registry.py`):** Strict JSON Schema generation (`extra="forbid"`), argument validation before handler execution, and structured `ToolError` recovery inside `run_tool_loop`.
- **1. Marketing Banner Generator (`cf_agent/tools/banner.py`):**
  - Image backend priority chain (`IMAGE_PROVIDER=auto`): Hugging Face `FLUX.1-schnell` (`HF_TOKEN`) → Gemini Image (`IMAGEN_MODEL`) → $0 deterministic Pillow procedural canvas (`ALLOW_IMAGE_FALLBACK=true`).
  - Deterministic Pillow compositor renders dark gradient scrim, top-left brand pill, auto-wrapped headline, and bottom-left CTA badge at exact platform dimensions:
    | Platform | Aspect Ratio | Dimensions |
    | :--- | :--- | :--- |
    | LinkedIn | `1.91:1` | `1200 x 628` |
    | Instagram | `1:1` | `1080 x 1080` |
    | YouTube | `16:9` | `1280 x 720` |
- **2. Competitor & Trend Search (`cf_agent/tools/search.py`):** Automatic fallback chain (`SEARCH_PROVIDER=auto`): Tavily (`TAVILY_API_KEY`) → Serper (`SERPER_API_KEY`) → DuckDuckGo (`ddgs`, $0 zero-key fallback).
- **3. Budget & Daily Schedule Allocator (`cf_agent/tools/budget.py`):** Deterministic integer-cent allocation (preventing floating-point drift or negative tail days even on $1.36 / 90-day budgets) using platform CPM/CPC benchmarks and exporting `outputs/*.csv`.
- **4. Social Post Scheduler & Publishing Service (`cf_agent/tools/scheduler.py`, `cf_agent/publishing/`):**
  - Validates banner existence, non-zero file size, ISO-8601 timestamps, and platform character limits (`LinkedIn: 3000`, `Instagram: 2200`, `YouTube: 5000`).
  - `PostStore` (SQLAlchemy supporting SQLite and Postgres via `DATABASE_URL`) with transparent schema migration.
  - `PublishingWorker` + `FastAPI` + `APScheduler` service (`cf_agent/publishing/service.py`, Swagger UI at `http://127.0.0.1:8000/docs`) supporting `SandboxPublisher` and live OAuth publishers (`LinkedInMarketingPublisher`, `MetaGraphInstagramPublisher`, `YouTubeDataPublisher`).

### Pillar 3 — Hybrid Brand Guidelines RAG & Citation Enforcement
- **Brand Knowledge Base (`data/brand_docs/`, auto-generated by `cf_agent/rag/sample_docs.py`):**
  | Document | `doc_type` | Key Contents |
  | :--- | :--- | :--- |
  | `Brand_Style_Guide.pdf` | `style_guide` | Palette (`#0F172A`, `#3B82F6`, `#10B981`), LinkedIn no-emoji rule, YouTube 5-second hook, approved CTAs |
  | `Product_Fact_Sheet_ForgeFlow.pdf` | `product_fact_sheet` | 42% launch prep reduction, CRM sync, 99.95% uptime SLA, 1.8s latency, Starter/Growth/Enterprise pricing, SOC 2 Type II |
  | `Past_Campaign_Playbooks.pdf` | `campaign_playbook` | B2B channel split benchmarks, 2.4% CTR, $38.50 CPL, creative split-test winners, UTC posting windows |
  | `Messaging_and_Compliance_FAQ.pdf` | `compliance_faq` | Approved vs. prohibited claims (e.g., no *"guaranteed 10x ROI"*), mandatory `[Doc Name, Page X]` policy |
  | `Creative_Collateral_Visual_Specs.pdf` | `style_guide` | `1200x628` / `1080x1080` / `1280x720` specs, 5.5% safe-zone padding, WCAG AA scrim hierarchy |
  | `Competitor_Positioning_Battlecard.pdf` | `campaign_playbook` | Differentiation vs. legacy spreadsheets and generic AI wrappers without fabricated competitor stats |
  | `Enterprise_ROI_Case_Studies.pdf` | `product_fact_sheet` | Verified Meridian Ledger (44% prep reduction) and NimbusOps (2.7% LinkedIn CTR) case studies |
- **Chunking Strategy (`cf_agent/rag/ingest.py`):**
  - **Page-bounded extraction** via `pymupdf` (1-indexed `page_number`, skipping blank pages while keeping exact page numbers).
  - **Hierarchical boundary-aware overlapping chunks** (`rag_chunk_size=650`, `rag_chunk_overlap=100`), splitting preferentially at paragraph → line → sentence → clause → word boundaries.
  - **Metadata collection per `DocumentChunk`:** `chunk_id`, `doc_name`, `page_number`, `doc_type`, `section_title` (offset-tracked nearest preceding heading), `platforms` (`linkedin`, `instagram`, `youtube`), and `topic_tags` (`visual_palette`, `tone_voice`, `pricing_sla`, `security_compliance`, `performance_benchmarks`, `competitor_positioning`).
- **Hybrid Retrieval & RRF (`cf_agent/rag/store.py`, `cf_agent/rag/embeddings.py`):**
  - Dense FAISS (`IndexFlatIP` over L2-normalized `gemini-embedding-001` or $0 deterministic `LocalHashEmbeddingBackend` fallback, with automatic dimension-mismatch rebuild) + sparse `BM25Okapi` over metadata-enriched tokens.
  - **Pre-filtering before RRF** by `doc_filter`, `doc_type_filter`, `platform_filter` (strict or `include_general_platforms=True`), and `topic_filter`, plus soft metadata affinity tie-breaking inside **Reciprocal Rank Fusion** (`rrf_k=60`).
  - Versioned `manifest.json` (`schema_version=3`) skips re-embedding when PDFs are unchanged.
- **Citation & Compliance Auditing (`cf_agent/rag/citations.py`):**
  - `validate_citations` checks every `[Doc Name, Page X]` citation against indexed pages and flags uncited numeric claims or fabricated sources.
  - `check_brand_compliance` audits prohibited claims and LinkedIn emoji rules.
  - `format_copy_deck_markdown` exports `outputs/copy_deck.md` with applied memory rules, platform deliverables, CSV link, and verification status.

### Pillar 4 — Two-Tier Brand Memory
- **Short-Term Memory (`cf_agent/memory/short_term.py`):**
  - `ConversationMemoryManager` combines a **rolling conversation summary** (compacting older turns via `LLMClient` with a deterministic extractive fallback) with **`CampaignSessionState`**, a structured artifact scratchpad tracking exact `latest_banners`, `latest_csv_path`, `queued_posts`, `saved_rules`, and `cited_sources` across multi-turn refinements.
- **Long-Term Memory (`cf_agent/memory/long_term.py`):**
  - **Layer 1 — Always-On Brand Policy Rules (`brand_memory_rules`):** SQLAlchemy store persisting `visual`, `tone`, `platform_rule`, and `product_fact` rules across sessions. Automatically injected into the system prompt (`build_system_prompt`) and into `generate_marketing_banner` defaults (`brand_name`, `primary_hex`, `accent_hex` when omitted).
  - **Layer 2 — Episodic Campaign Learnings (`campaign_learnings`):** Searchable historical insights and A/B test outcomes scored via platform pre-filtering + BM25 + recency tie-breaking.

---

## Exposed Tools (Agent & MCP Server)

All **11 tools** are available both to the agent loop (`cf_agent/demo.py`) and via the Model Context Protocol server (`cf_agent/mcp_server.py`):

| Tool | Purpose |
| :--- | :--- |
| `search_brand_guidelines` | Hybrid FAISS+BM25 RRF search over brand PDFs with metadata filters & `[Doc Name, Page X]` citations |
| `save_brand_rule` | Persist a visual/tone/platform rule in Long-Term Brand Memory |
| `list_brand_rules` | List saved Long-Term rules and active banner hex defaults |
| `save_campaign_learning` | Record an episodic campaign insight or A/B outcome in Long-Term Memory |
| `recall_campaign_learnings` | Search episodic Long-Term Memory filtered by platform |
| `search_competitors_and_trends` | Web search for competitor positioning, hashtags, and channel trends |
| `allocate_budget_and_schedule` | Deterministic CPM/CPC channel budget split and daily CSV export |
| `generate_marketing_banner` | Platform-sized PNG banner generation with automatic Long-Term hex injection |
| `schedule_social_post` | Validate and enqueue a social post into `PostStore` |
| `list_scheduled_posts` | Inspect queued, published, or failed posts |
| `dispatch_due_posts` | Immediately dispatch due queued posts via Sandbox or Live OAuth publisher |

---

## Project Structure

```text
campaignforge-pillar2/
├── cf_agent/
│   ├── agent/loop.py              # 8-iteration tool loop + memory/citation prompt injection
│   ├── llm/                       # GeminiProvider, LLMClient, CostTracker, pricing
│   ├── memory/
│   │   ├── long_term.py           # BrandMemoryStore (Policy rules + Episodic learnings)
│   │   └── short_term.py          # ConversationMemoryManager + CampaignSessionState
│   ├── publishing/
│   │   ├── oauth_clients.py       # SandboxPublisher + LinkedIn/Instagram/YouTube OAuth
│   │   ├── service.py             # FastAPI + APScheduler publishing service (port 8000)
│   │   └── store.py               # SQLAlchemy PostStore (SQLite / Postgres)
│   ├── rag/
│   │   ├── citations.py           # Citation validator, compliance checker, copy_deck.md
│   │   ├── embeddings.py          # Gemini embeddings + local hash fallback
│   │   ├── ingest.py              # Page-aware PyMuPDF chunking & metadata extraction
│   │   ├── sample_docs.py         # 7 realistic brand PDFs generator
│   │   └── store.py               # HybridBrandIndex (FAISS + BM25 + RRF + filters)
│   ├── tools/                     # Schema-validated Tool implementations (Pillars 2–4)
│   ├── config.py                  # Pydantic Settings (.env)
│   ├── demo.py                    # Single-prompt & --interactive CLI demo
│   ├── mcp_check.py               # Pure-Python MCP CLI verifier (--smoke-test / --call)
│   ├── mcp_server.py              # Official MCP server (stdio / streamable-http on 8001)
│   └── schemas.py                 # Strict Pydantic domain & tool schemas
├── data/brand_docs/               # 7 sample company brand PDFs
├── tests/                         # 60 unit & integration tests across Pillars 1–4
├── .env.example
├── pytest.ini
└── requirements.txt
```

---

## Setup & Configuration

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` with your free-tier keys:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
IMAGE_PROVIDER=auto            # auto | huggingface | gemini | procedural
HF_TOKEN=                      # optional free Hugging Face token for FLUX.1-schnell
ALLOW_IMAGE_FALLBACK=true      # falls back to $0 Pillow procedural canvas if image quota=0
SEARCH_PROVIDER=auto           # auto | tavily | serper | ddgs ($0 default)
EMBEDDING_PROVIDER=auto        # auto | gemini | local
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
PUBLISH_MODE=sandbox           # sandbox | live
```

---

## Running the Agent, Services & MCP Tools

### 1. Single-Prompt End-to-End Campaign Demo
Generates platform `.png` banners in `outputs/banners/`, `outputs/copy_deck.md`, a daily budget CSV in `outputs/`, and queued posts in `outputs/scheduler_queue.db`:

```powershell
.venv\Scripts\python.exe -m cf_agent.demo "Launch a 2-week lead-gen campaign for ForgeFlow AI across LinkedIn, Instagram, and YouTube with a $6,000 budget starting 2026-06-01. Cite all product claims with [Doc Name, Page X]."
```

### 2. Interactive Multi-Turn Mode (Short-Term + Long-Term Memory)
```powershell
.venv\Scripts\python.exe -m cf_agent.demo --interactive
```
Example multi-turn flow:
1. `Launch a 2-week lead-gen campaign for ForgeFlow AI across LinkedIn, Instagram, and YouTube with $6,000.`
2. `Remember this rule: our accent hex color is #10B981 and LinkedIn tone must be boardroom executive with zero emojis.`
3. `Make the LinkedIn tone more executive and regenerate only the LinkedIn banner.`

### 3. FastAPI + APScheduler Publishing Service
```powershell
.venv\Scripts\python.exe -m cf_agent.publishing.service
# Swagger UI: http://127.0.0.1:8000/docs
```

### 4. MCP Server (via `uv` or `.venv`) & Pure-Python Tool Tester
No `.venv` activation required when using `uv`:

```powershell
# List all 11 tools and run read-only smoke tests over stdio
uv run --directory c:\Users\Keertana\campaignforge-pillar2 --no-project --python .venv\Scripts\python.exe python -m cf_agent.mcp_check --smoke-test

# Inspect tool schemas
.venv\Scripts\python.exe -m cf_agent.mcp_check --verbose

# Invoke any MCP tool directly
.venv\Scripts\python.exe -m cf_agent.mcp_check --call search_brand_guidelines --arg query="1200x628 scrim" --arg topic_filter=visual_palette --arg top_k=2

# Run Streamable HTTP MCP server (port 8001) and test against it
uv run --directory c:\Users\Keertana\campaignforge-pillar2 --no-project --python .venv\Scripts\python.exe python -m cf_agent.mcp_server --transport streamable-http --port 8001
uv run --directory c:\Users\Keertana\campaignforge-pillar2 --no-project --python .venv\Scripts\python.exe python -m cf_agent.mcp_check --url http://127.0.0.1:8001/mcp --smoke-test
```

**MCP Client Configuration (`mcpServers` JSON for Claude Desktop / Cursor / IDE):**
```json
{
  "mcpServers": {
    "campaignforge": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "c:\\Users\\Keertana\\campaignforge-pillar2",
        "--no-project",
        "--python",
        ".venv\\Scripts\\python.exe",
        "python",
        "-m",
        "cf_agent.mcp_server"
      ]
    }
  }
}
```

---

## Testing (60 Automated Tests)

```powershell
.venv\Scripts\python.exe -m pytest -v
```

| Test Module | Coverage |
| :--- | :--- |
| `tests/test_pillar1_schemas_llm.py` | Strict Pydantic contracts, transient backoff, mid-stream safety, JSON repair, `CostTracker` |
| `tests/test_registry.py` | Strict JSON schema validation, unknown tool recovery, safe error surfacing |
| `tests/test_tool_loop.py` | 8-iteration loop bounds, parallel tool execution, Gemini thought filtering, safety blocks |
| `tests/test_banner_tool.py` | Exact `1200x628`/`1080x1080`/`1280x720` PNG outputs, HF FLUX, Gemini Image, procedural fallback |
| `tests/test_search_tool.py` | Tavily, Serper, DuckDuckGo backends, priority fallback, query validation |
| `tests/test_budget_tool.py` | Integer-cent budget splitting, 90-day rounding invariants, 1-day/single-channel edge cases |
| `tests/test_scheduler_tool.py` | SQLite queueing, missing/empty banner guards, ISO-8601 offsets, platform char limits |
| `tests/test_publishing_service.py` | SQLite migration, FastAPI enqueue/dispatch/publish-now endpoints, OAuth publisher error handling |
| `tests/test_pdf_rag.py` | 10-PDF edge cases, page tracking, chunk overlap, RRF fusion, metadata pre-filtering, citations, compliance |
| `tests/test_brand_memory.py` | Cross-session SQLite rules, hex injection, multi-brand isolation, rolling summary & session state, episodic learnings |
| `tests/test_mcp_server.py` | All 11 MCP tools over `MCPServer` + Streamable HTTP `/` health endpoint |
| `tests/test_demo_integration.py` | Multi-turn end-to-end campaign run, `copy_deck.md` export, citation & compliance pass |
