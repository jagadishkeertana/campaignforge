import json
from pathlib import Path

from cf_agent.schemas import ToolCall
from cf_agent.tools.registry import ToolRegistry
from cf_agent.tools.scheduler import build_scheduler_tool, list_scheduled_posts


def test_scheduler_persists_valid_post_to_sqlite(tmp_path):
    banner = tmp_path / "linkedin.png"
    banner.write_bytes(b"fake-png-bytes")

    reg = ToolRegistry()
    reg.register(build_scheduler_tool(output_dir=tmp_path))

    res = reg.execute(
        ToolCall(
            name="schedule_social_post",
            args={
                "platform": "linkedin",
                "post_copy": "See how RevOps teams cut forecasting errors.",
                "banner_path": str(banner),
                "scheduled_timestamp": "2026-06-01T09:00:00Z",
                "headline": "Forecast clearly",
                "cta": "Book a demo",
            },
        )
    )
    assert res.ok, res.error
    assert res.data["status"] == "queued"
    assert res.data["api_target"] == "linkedin_ugc_posts_sandbox"

    rows = list_scheduled_posts(Path(res.data["db_path"]))
    assert len(rows) == 1
    assert rows[0]["platform"] == "linkedin"
    payload = json.loads(rows[0]["api_payload_json"])
    assert payload["media"]["callToAction"] == "Book a demo"


def test_scheduler_rejects_missing_banner_and_bad_timestamp(tmp_path):
    reg = ToolRegistry()
    reg.register(build_scheduler_tool(output_dir=tmp_path))

    missing = reg.execute(
        ToolCall(
            name="schedule_social_post",
            args={
                "platform": "instagram",
                "post_copy": "Check out our launch carousel.",
                "banner_path": str(tmp_path / "does_not_exist.png"),
                "scheduled_timestamp": "2026-06-01T14:00:00Z",
            },
        )
    )
    assert not missing.ok
    assert "does not exist" in (missing.error or "")

    banner = tmp_path / "ig.png"
    banner.write_bytes(b"png")
    bad_ts = reg.execute(
        ToolCall(
            name="schedule_social_post",
            args={
                "platform": "instagram",
                "post_copy": "Check out our launch carousel.",
                "banner_path": str(banner),
                "scheduled_timestamp": "not-a-timestamp",
            },
        )
    )
    assert not bad_ts.ok
    assert "ISO-8601" in (bad_ts.error or "")


def test_scheduler_rejects_empty_banner_overlong_copy_and_whitespace(tmp_path):
    empty_banner = tmp_path / "empty.png"
    empty_banner.write_bytes(b"")

    reg = ToolRegistry()
    reg.register(build_scheduler_tool(output_dir=tmp_path))

    empty_res = reg.execute(
        ToolCall(
            name="schedule_social_post",
            args={
                "platform": "linkedin",
                "post_copy": "Valid LinkedIn post copy.",
                "banner_path": str(empty_banner),
                "scheduled_timestamp": "2026-06-01T09:00:00Z",
            },
        )
    )
    assert not empty_res.ok
    assert "0 bytes" in (empty_res.error or "")

    valid_banner = tmp_path / "ok.png"
    valid_banner.write_bytes(b"png-bytes")

    overlong_res = reg.execute(
        ToolCall(
            name="schedule_social_post",
            args={
                "platform": "instagram",
                "post_copy": "x" * 2201,
                "banner_path": str(valid_banner),
                "scheduled_timestamp": "2026-06-01T14:00:00Z",
            },
        )
    )
    assert not overlong_res.ok
    assert "2200" in (overlong_res.error or "")

    ws_res = reg.execute(
        ToolCall(
            name="schedule_social_post",
            args={
                "platform": "youtube",
                "post_copy": "          ",
                "banner_path": str(valid_banner),
                "scheduled_timestamp": "2026-06-01T17:00:00Z",
            },
        )
    )
    assert not ws_res.ok


def test_scheduler_accepts_offset_timestamps_and_platform_char_limits(tmp_path):
    banner = tmp_path / "yt.png"
    banner.write_bytes(b"png-bytes")
    reg = ToolRegistry()
    reg.register(build_scheduler_tool(output_dir=tmp_path))

    # Offset ISO timestamp accepted on YouTube up to 5000 chars.
    ok_res = reg.execute(
        ToolCall(
            name="schedule_social_post",
            args={
                "platform": "youtube",
                "post_copy": "Hook: Save 42% launch time. " + ("a" * 4900),
                "banner_path": str(banner),
                "scheduled_timestamp": "2026-06-01T15:00:00+05:30",
            },
        )
    )
    assert ok_res.ok, ok_res.error

    # LinkedIn rejects > 3000 chars.
    li_over = reg.execute(
        ToolCall(
            name="schedule_social_post",
            args={
                "platform": "linkedin",
                "post_copy": "x" * 3001,
                "banner_path": str(banner),
                "scheduled_timestamp": "2026-06-01T09:00:00Z",
            },
        )
    )
    assert not li_over.ok
    assert "3000" in (li_over.error or "")
