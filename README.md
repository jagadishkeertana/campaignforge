# CampaignForge AI — Week 1 (Pillars 1–4)

End-to-end Digital Marketing, Creative Collateral & Social Media Campaign Agent built with official SDKs (`google-genai`, `Pillow`, `pymupdf`, `faiss-cpu`, `rank-bm25`, `ddgs`/Tavily/Serper, Hugging Face FLUX, FastAPI + APScheduler + SQLAlchemy, and `mcp`) — zero LangChain or LlamaIndex abstractions.

## Architecture Overview

```text
User Prompt
   │
   ▼
[Agent Tool Loop (max_iterations=8)] ◄──► [Two-Tier Brand Memory]
   │                                         ├─ Short-Term: Rolling Summary + Exact Artifact State
   │                                         └─ Long-Term: Policy Rules DB + Episodic Learnings
   ├──► search_brand_guidelines   (7 PDFs → FAISS + BM25 + RRF + metadata filters → [Doc, Page X])
   ├──► search_competitors_and_trends (Tavily → Serper → DuckDuckGo fallback)
   ├──► allocate_budget_and_schedule  (Deterministic integer-cent CPM/CPC → outputs/*.csv)
   ├──► generate_marketing_banner     (HF FLUX / Gemini / Pillow + Long-Term Hex injection → PNGs)
   ├──► schedule_social_post          (SQLAlchemy queue + FastAPI/APScheduler publishing worker)
   └──► save_brand_rule / save_campaign_learning / recall_campaign_learnings
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Add GEMINI_API_KEY (plus optional HF_TOKEN, TAVILY_API_KEY, SERPER_API_KEY)
```

## Components (Pillars 1–4)

- **Pillar 1 — Schemas & LLM Client (`cf_agent/schemas.py`, `cf_agent/llm/`):** Strict Pydantic contracts (`CampaignBlueprint`, `CreativeBrief`, `ChannelSplit`, `ToolCall`, `ToolResult`), official `google-genai` `GeminiProvider` (`gemini-3.5-flash-lite`), exponential backoff retries, structured JSON repair, and `CostTracker`.
- **Pillar 2 — Tools, Async Publishing & MCP (`cf_agent/tools/`, `cf_agent/publishing/`, `cf_agent/mcp_server.py`):**
  - `generate_marketing_banner`: Exact platform dimensions (`1200x628` LinkedIn, `1080x1080` Instagram, `1280x720` YouTube) via HF `FLUX.1-schnell`, Gemini image, or $0 Pillow procedural fallback + Pillow brand overlay.
  - `search_competitors_and_trends`: Tavily → Serper → DuckDuckGo (`ddgs`) priority chain.
  - `allocate_budget_and_schedule`: Deterministic integer-cent allocator exporting daily `outputs/*.csv`.
  - `schedule_social_post` + `cf_agent/publishing/`: SQLAlchemy `PostStore` (SQLite/Postgres), Sandbox + OAuth publishers, FastAPI + `APScheduler` worker on port `8000`.
- **Pillar 3 — Hybrid Brand RAG & Citations (`cf_agent/rag/`, `cf_agent/tools/brand_rag.py`):**
  - 7 sample Brand PDFs in `data/brand_docs/` (`Brand_Style_Guide.pdf`, `Product_Fact_Sheet_ForgeFlow.pdf`, `Past_Campaign_Playbooks.pdf`, `Messaging_and_Compliance_FAQ.pdf`, `Creative_Collateral_Visual_Specs.pdf`, `Competitor_Positioning_Battlecard.pdf`, `Enterprise_ROI_Case_Studies.pdf`).
  - Page-bounded, boundary-aware `pymupdf` chunking with `doc_type`, `section_title`, `platforms`, and `topic_tags` metadata.
  - **FAISS** (`gemini-embedding-001` with offline hash fallback) + **BM25** (`rank-bm25`) combined via **Reciprocal Rank Fusion (RRF)** with metadata pre-filtering.
  - Strict `[Doc Name, Page X]` citation verification & brand compliance checker (`cf_agent/rag/citations.py`) exporting `outputs/copy_deck.md`.
- **Pillar 4 — Two-Tier Brand Memory (`cf_agent/memory/`, `cf_agent/tools/memory.py`):**
  - **Short-Term Memory:** `ConversationMemoryManager` combining rolling conversation summaries with a deterministic `CampaignSessionState` artifact scratchpad.
  - **Long-Term Memory:** SQLite/Postgres `BrandMemoryStore` with always-on policy rules (auto-injected into prompts and `generate_marketing_banner` hex defaults) plus searchable episodic `CampaignLearningRow` insights.
- **MCP Server & CLI Checker (`cf_agent/mcp_server.py`, `cf_agent/mcp_check.py`):** Exposes all **11 tools** over `stdio` or `streamable-http` (port `8001`), compatible with `uv run`.

## Run Tests, Demo, FastAPI Service & MCP Server

```powershell
# 1. Full test suite (60 tests)
.venv\Scripts\python.exe -m pytest -v

# 2. Single-prompt end-to-end demo (PNG banners, cited copy_deck.md, CSV schedule, queued posts)
.venv\Scripts\python.exe -m cf_agent.demo

# 3. Interactive multi-turn mode (short-term rolling summary + persistent long-term memory)
.venv\Scripts\python.exe -m cf_agent.demo --interactive

# 4. FastAPI + APScheduler publishing service (http://127.0.0.1:8000/docs)
.venv\Scripts\python.exe -m cf_agent.publishing.service

# 5. MCP Server via uv (stdio or streamable-http) & pure-Python smoke check
uv run --directory . --no-project --python .venv\Scripts\python.exe python -m cf_agent.mcp_server --transport streamable-http --port 8001
uv run --directory . --no-project --python .venv\Scripts\python.exe python -m cf_agent.mcp_check --url http://127.0.0.1:8001/mcp --smoke-test
```
