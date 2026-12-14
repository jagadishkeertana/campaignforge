import csv
from pathlib import Path

from cf_agent.schemas import ToolCall
from cf_agent.tools.budget import build_budget_tool
from cf_agent.tools.registry import ToolRegistry


def test_budget_tool_splits_deterministically_and_writes_csv(tmp_path):
    reg = ToolRegistry()
    reg.register(build_budget_tool(output_dir=tmp_path))

    res = reg.execute(
        ToolCall(
            name="allocate_budget_and_schedule",
            args={
                "total_budget_usd": 1000.0,
                "duration_days": 14,
                "youtube_pct": 25.0,
                "instagram_pct": 30.0,
                "linkedin_pct": 45.0,
                "start_date": "2026-06-01",
            },
        )
    )
    assert res.ok, res.error
    channels = res.data["channels"]
    assert set(channels) == {"youtube", "instagram", "linkedin"}
    assert sum(c["total_budget_usd"] for c in channels.values()) == 1000.0

    csv_path = Path(res.data["schedule_csv_path"])
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 14 * 3
    total_from_csv = round(sum(float(r["daily_spend_usd"]) for r in rows), 2)
    assert total_from_csv == 1000.0


def test_budget_tool_rejects_bad_percentage_sum(tmp_path):
    reg = ToolRegistry()
    reg.register(build_budget_tool(output_dir=tmp_path))

    res = reg.execute(
        ToolCall(
            name="allocate_budget_and_schedule",
            args={
                "total_budget_usd": 5000.0,
                "duration_days": 7,
                "youtube_pct": 50.0,
                "instagram_pct": 50.0,
                "linkedin_pct": 10.0,
            },
        )
    )
    assert not res.ok
    assert "100" in (res.error or "")


def test_budget_tool_small_budget_over_90_days_never_goes_negative(tmp_path):
    reg = ToolRegistry()
    reg.register(build_budget_tool(output_dir=tmp_path))

    # Previously 1.36 / 90 rounded to 0.02/day, making day 90 negative.
    res = reg.execute(
        ToolCall(
            name="allocate_budget_and_schedule",
            args={
                "total_budget_usd": 1.36,
                "duration_days": 90,
                "youtube_pct": 0.0,
                "instagram_pct": 0.0,
                "linkedin_pct": 100.0,
                "start_date": "2026-06-01",
            },
        )
    )
    assert res.ok, res.error
    with Path(res.data["schedule_csv_path"]).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    spends = [float(r["daily_spend_usd"]) for r in rows]
    assert len(spends) == 90
    assert all(s >= 0.0 for s in spends)
    assert round(sum(spends), 2) == 1.36


def test_budget_tool_rejects_bad_date_and_dotdot_filename(tmp_path):
    reg = ToolRegistry()
    reg.register(build_budget_tool(output_dir=tmp_path))

    bad_date = reg.execute(
        ToolCall(
            name="allocate_budget_and_schedule",
            args={
                "total_budget_usd": 500.0,
                "duration_days": 7,
                "youtube_pct": 100.0,
                "instagram_pct": 0.0,
                "linkedin_pct": 0.0,
                "start_date": "2026-02-30",
            },
        )
    )
    assert not bad_date.ok

    bad_name = reg.execute(
        ToolCall(
            name="allocate_budget_and_schedule",
            args={
                "total_budget_usd": 500.0,
                "duration_days": 7,
                "youtube_pct": 100.0,
                "instagram_pct": 0.0,
                "linkedin_pct": 0.0,
                "csv_filename": "bad..name.csv",
            },
        )
    )
    assert not bad_name.ok


def test_budget_tool_single_day_and_single_channel_edge_case(tmp_path):
    reg = ToolRegistry()
    reg.register(build_budget_tool(output_dir=tmp_path))

    res = reg.execute(
        ToolCall(
            name="allocate_budget_and_schedule",
            args={
                "total_budget_usd": 333.33,
                "duration_days": 1,
                "youtube_pct": 0.0,
                "instagram_pct": 0.0,
                "linkedin_pct": 100.0,
                "start_date": "2026-07-01",
                "csv_filename": "single_day.csv",
            },
        )
    )
    assert res.ok, res.error
    assert set(res.data["channels"]) == {"linkedin"}
    with Path(res.data["schedule_csv_path"]).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert float(rows[0]["daily_spend_usd"]) == 333.33
