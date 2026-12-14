"""FastAPI + APScheduler async background publishing service."""
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from cf_agent.config import Settings, get_settings
from cf_agent.publishing.oauth_clients import PlatformPublisher, PublishError, build_publisher
from cf_agent.publishing.store import PostStore
from cf_agent.schemas import Platform
from cf_agent.tools.scheduler import PLATFORM_CHAR_LIMITS, format_mock_api_payload


class EnqueuePostRequest(BaseModel):
    platform: Platform
    post_copy: str = Field(min_length=5, max_length=5000)
    banner_path: str = Field(min_length=1)
    scheduled_timestamp: str = Field(min_length=10)
    headline: str | None = Field(default=None, max_length=80)
    cta: str | None = Field(default=None, max_length=30)


class PublishingWorker:
    """Runs scheduled due posts through either SandboxPublisher or Live OAuth clients."""

    def __init__(self, store: PostStore, publisher: PlatformPublisher) -> None:
        self.store = store
        self.publisher = publisher

    def publish_post(self, post_id: int) -> dict[str, Any]:
        post = self.store.get_post(post_id)
        if post is None:
            raise KeyError(f"Post {post_id} not found")
        try:
            receipt = self.publisher.publish(post)
        except PublishError as exc:
            return self.store.mark_failed(post_id, error=str(exc))
        except Exception as exc:
            return self.store.mark_failed(post_id, error=f"Unexpected error: {exc}")
        return self.store.mark_published(
            post_id,
            external_post_id=receipt.external_post_id,
            publish_mode=receipt.mode,
        )

    def dispatch_due_posts(self, now: datetime | None = None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for post in self.store.due_posts(now=now):
            results.append(self.publish_post(post["id"]))
        return results


def create_app(
    settings: Settings | None = None,
    *,
    store: PostStore | None = None,
    publisher: PlatformPublisher | None = None,
    enable_scheduler: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()
    post_store = store or PostStore(cfg.effective_database_url())
    pub = publisher or build_publisher(cfg)
    worker = PublishingWorker(post_store, pub)
    scheduler = BackgroundScheduler(timezone="UTC")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if enable_scheduler:
            scheduler.add_job(
                worker.dispatch_due_posts,
                trigger="interval",
                seconds=cfg.scheduler_poll_seconds,
                id="dispatch_due_posts",
                replace_existing=True,
            )
            scheduler.start()
        try:
            yield
        finally:
            if enable_scheduler and scheduler.running:
                scheduler.shutdown(wait=False)
            post_store.dispose()

    app = FastAPI(title="CampaignForge Publishing Service", version="0.2.0", lifespan=lifespan)
    app.state.store = post_store
    app.state.worker = worker

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "publish_mode": cfg.publish_mode,
            "scheduler_running": bool(enable_scheduler and scheduler.running),
            "queued_count": len(post_store.list_posts(status="queued")),
        }

    @app.post("/posts", status_code=201)
    def enqueue_post(req: EnqueuePostRequest) -> dict[str, Any]:
        limit = PLATFORM_CHAR_LIMITS[req.platform]
        if len(req.post_copy) > limit:
            raise HTTPException(
                status_code=422,
                detail=f"{req.platform.value} post_copy exceeds {limit} chars.",
            )
        try:
            datetime.fromisoformat(req.scheduled_timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid ISO-8601 scheduled_timestamp.") from exc

        banner = Path(req.banner_path)
        if not banner.is_file() or banner.stat().st_size == 0:
            raise HTTPException(status_code=422, detail=f"Banner file missing or empty: {req.banner_path}")

        payload = format_mock_api_payload(
            platform=req.platform,
            post_copy=req.post_copy,
            banner_path=str(banner),
            scheduled_timestamp=req.scheduled_timestamp,
            headline=req.headline,
            cta=req.cta,
        )
        return post_store.enqueue(
            platform=req.platform.value,
            post_copy=req.post_copy,
            banner_path=str(banner),
            scheduled_timestamp=req.scheduled_timestamp,
            api_payload_json=json.dumps(payload),
            headline=req.headline,
            cta=req.cta,
            publish_mode=cfg.publish_mode,
        )

    @app.get("/posts")
    def get_posts(status: str | None = Query(default=None)) -> dict[str, Any]:
        items = post_store.list_posts(status=status)
        return {"count": len(items), "posts": items}

    @app.post("/posts/dispatch")
    def dispatch_due() -> dict[str, Any]:
        processed = worker.dispatch_due_posts(now=datetime.now(timezone.utc))
        return {"dispatched_count": len(processed), "posts": processed}

    @app.post("/posts/{post_id}/publish-now")
    def publish_now(post_id: int) -> dict[str, Any]:
        try:
            return worker.publish_post(post_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
