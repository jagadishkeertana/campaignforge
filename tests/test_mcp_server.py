import asyncio
import json
from pathlib import Path

from starlette.testclient import TestClient

from cf_agent.config import Settings
from cf_agent.mcp_server import build_mcp_server
from cf_agent.memory.long_term import BrandMemoryStore
from cf_agent.publishing.store import PostStore
from cf_agent.rag.store import build_or_load_brand_index
from cf_agent.tools.banner import ProceduralImageGenerator, build_banner_tool
from cf_agent.tools.brand_rag import build_brand_search_tool
from cf_agent.tools.budget import build_budget_tool
from cf_agent.tools.memory import build_list_brand_rules_tool, build_save_brand_rule_tool
from cf_agent.tools.registry import ToolRegistry
from cf_agent.tools.scheduler import build_scheduler_tool
from cf_agent.tools.search import build_search_tool


def test_mcp_server_exposes_and_executes_all_tools(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'mcp.db').as_posix()}"
    mem_url = f"sqlite:///{(tmp_path / 'mcp_mem.db').as_posix()}"
    settings = Settings(
        output_dir=tmp_path,
        brand_docs_dir=tmp_path / "brand_docs",
        rag_index_dir=tmp_path / "rag_index",
        database_url=db_url,
        memory_db_url=mem_url,
        embedding_provider="local",
        publish_mode="sandbox",
    )
    store = PostStore(db_url)
    mem_store = BrandMemoryStore(mem_url, default_brand_name=settings.brand_name)
    mem_store.seed_defaults(brand_name=settings.brand_name)
    brand_index = build_or_load_brand_index(settings)

    class FakeSearch:
        name = "fake_search"

        def search(self, query, max_results):
            return [{"title": "Trend", "url": "https://example.com", "snippet": "AI hooks"}]

    reg = ToolRegistry()
    reg.register(
        build_banner_tool(
            ProceduralImageGenerator(), output_dir=tmp_path, memory_store=mem_store
        )
    )
    reg.register(build_search_tool(backend=FakeSearch()))
    reg.register(build_budget_tool(output_dir=tmp_path))
    reg.register(build_scheduler_tool(output_dir=tmp_path, store=store, publish_mode="sandbox"))
    reg.register(build_brand_search_tool(brand_index))
    reg.register(build_save_brand_rule_tool(mem_store, brand_name=settings.brand_name))
    reg.register(build_list_brand_rules_tool(mem_store, brand_name=settings.brand_name))

    mcp = build_mcp_server(
        settings=settings,
        registry=reg,
        store=store,
        memory_store=mem_store,
        brand_index=brand_index,
    )

    async def exercise():
        tools = await mcp.list_tools()
        names = {t.name for t in tools}
        assert {
            "search_brand_guidelines",
            "save_brand_rule",
            "list_brand_rules",
            "save_campaign_learning",
            "recall_campaign_learnings",
            "search_competitors_and_trends",
            "allocate_budget_and_schedule",
            "generate_marketing_banner",
            "schedule_social_post",
            "list_scheduled_posts",
            "dispatch_due_posts",
        }.issubset(names)

        learn_res = await mcp.call_tool(
            "save_campaign_learning",
            {
                "platform": "linkedin",
                "topic": "Executive headline test",
                "insight": "Data-led ROI headlines boosted LinkedIn CTR.",
                "outcome_metric": "+22% CTR",
            },
        )
        assert json.loads(learn_res.content[0].text)["status"] == "recorded"
        recall_res = await mcp.call_tool(
            "recall_campaign_learnings",
            {"query": "ROI headlines CTR", "platform": "linkedin"},
        )
        assert json.loads(recall_res.content[0].text)["count"] >= 1

        rag_res = await mcp.call_tool(
            "search_brand_guidelines",
            {"query": "99.95% uptime SLA", "top_k": 2},
        )
        rag_payload = json.loads(rag_res.content[0].text)
        assert rag_payload["count"] >= 1
        assert rag_payload["results"][0]["citation"].startswith("[")

        save_res = await mcp.call_tool(
            "save_brand_rule",
            {
                "category": "visual",
                "key": "primary_hex",
                "value": "#1E293B",
            },
        )
        assert json.loads(save_res.content[0].text)["status"] == "saved"

        banner_res = await mcp.call_tool(
            "generate_marketing_banner",
            {
                "platform": "linkedin",
                "visual_prompt": "Dark blue abstract workflow network",
                "headline": "Automate your pipeline",
                "cta": "Book demo",
            },
        )
        banner_payload = json.loads(banner_res.content[0].text)
        banner_path = banner_payload["output_path"]
        assert banner_payload["primary_hex"] == "#1E293B"
        assert Path(banner_path).is_file()

        sched_res = await mcp.call_tool(
            "schedule_social_post",
            {
                "platform": "linkedin",
                "post_copy": "Scheduled via MCP server.",
                "banner_path": banner_path,
                "scheduled_timestamp": "2020-01-01T09:00:00Z",
            },
        )
        sched_payload = json.loads(sched_res.content[0].text)
        assert sched_payload["status"] == "queued"

        dispatch_res = await mcp.call_tool("dispatch_due_posts", {})
        dispatch_payload = json.loads(dispatch_res.content[0].text)
        assert dispatch_payload["dispatched_count"] == 1
        assert dispatch_payload["posts"][0]["status"] == "published"

    try:
        asyncio.run(exercise())
        with TestClient(mcp.streamable_http_app()) as http_client:
            root_resp = http_client.get("/")
            assert root_resp.status_code == 200
            assert root_resp.json()["mcp_endpoint"] == "/mcp"
    finally:
        mem_store.dispose()
        store.dispose()
