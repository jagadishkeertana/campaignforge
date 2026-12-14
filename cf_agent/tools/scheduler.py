"""Tool 4: Social Media Publisher / Scheduler backed by SQLAlchemy (SQLite or Postgres)."""
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from cf_agent.publishing.store import PostStore
from cf_agent.schemas import Platform
from cf_agent.tools.registry import Tool, ToolArgs, ToolError

PLATFORM_CHAR_LIMITS: dict[Platform, int] = {
    Platform.LINKEDIN: 3000,
    Platform.INSTAGRAM: 2200,
    Platform.YOUTUBE: 5000,
}


def list_scheduled_posts(db_path: Path) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    store = PostStore(f"sqlite:///{db_path.resolve().as_posix()}")
    try:
        return store.list_posts()
    finally:
        store.dispose()


def format_mock_api_payload(
    *,
    platform: Platform,
    post_copy: str,
    banner_path: str,
    scheduled_timestamp: str,
    headline: str | None,
    cta: str | None,
) -> dict[str, Any]:
    if platform == Platform.LINKEDIN:
        return {
            "api": "linkedin_ugc_posts_sandbox",
            "lifecycleState": "PUBLISHED_SCHEDULED",
            "scheduledAt": scheduled_timestamp,
            "commentary": post_copy,
            "media": {"path": banner_path, "title": headline or "", "callToAction": cta or ""},
        }
    if platform == Platform.INSTAGRAM:
        return {
            "api": "instagram_graph_media_sandbox",
            "publish_at": scheduled_timestamp,
            "caption": post_copy,
            "image_path": banner_path,
        }
    return {
        "api": "youtube_data_api_sandbox",
        "publishAt": scheduled_timestamp,
        "title": headline or "Campaign Video",
        "description": post_copy,
        "thumbnail_path": banner_path,
    }


class SchedulePostArgs(ToolArgs):
    platform: Platform = Field(description="Target social platform: linkedin, instagram, or youtube.")
    post_copy: str = Field(min_length=5, max_length=5000)
    banner_path: str = Field(
        min_length=1,
        description="Local file path to the PNG banner returned by generate_marketing_banner.",
    )
    scheduled_timestamp: str = Field(
        min_length=10,
        description="ISO-8601 scheduled publish timestamp, e.g. '2026-01-01T09:00:00Z'.",
    )
    headline: str | None = Field(default=None, max_length=80)
    cta: str | None = Field(default=None, max_length=30)


def build_scheduler_tool(
    output_dir: Path = Path("outputs"),
    *,
    store: PostStore | None = None,
    publish_mode: str = "sandbox",
) -> Tool[SchedulePostArgs]:
    db_path = (output_dir / "scheduler_queue.db").resolve()
    post_store = store or PostStore(f"sqlite:///{db_path.as_posix()}")

    def handler(args: SchedulePostArgs) -> dict[str, Any]:
        limit = PLATFORM_CHAR_LIMITS[args.platform]
        if len(args.post_copy) > limit:
            raise ToolError(
                f"{args.platform.value} post_copy exceeds {limit} chars (got {len(args.post_copy)})."
            )

        try:
            datetime.fromisoformat(args.scheduled_timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ToolError(
                f"scheduled_timestamp must be valid ISO-8601, got '{args.scheduled_timestamp}'."
            ) from exc

        banner = Path(args.banner_path)
        if not banner.is_file():
            raise ToolError(f"banner_path does not exist: {args.banner_path}")
        if banner.stat().st_size == 0:
            raise ToolError(f"banner_path is empty (0 bytes): {args.banner_path}")

        payload = format_mock_api_payload(
            platform=args.platform,
            post_copy=args.post_copy,
            banner_path=str(banner),
            scheduled_timestamp=args.scheduled_timestamp,
            headline=args.headline,
            cta=args.cta,
        )
        row = post_store.enqueue(
            platform=args.platform.value,
            post_copy=args.post_copy,
            banner_path=str(banner),
            scheduled_timestamp=args.scheduled_timestamp,
            api_payload_json=json.dumps(payload),
            headline=args.headline,
            cta=args.cta,
            publish_mode=publish_mode,
        )

        return {
            "queue_id": row["id"],
            "status": row["status"],
            "publish_mode": row["publish_mode"],
            "platform": args.platform.value,
            "scheduled_timestamp": args.scheduled_timestamp,
            "banner_path": str(banner),
            "db_path": str(db_path),
            "api_target": payload["api"],
        }

    return Tool(
        name="schedule_social_post",
        description=(
            "Validate and queue a social campaign post (copy + generated banner path + "
            "ISO timestamp) into the SQLite/Postgres publishing queue."
        ),
        args_model=SchedulePostArgs,
        handler=handler,
    )
