"""Tool 3: Deterministic Budget & ROI Allocator + daily schedule CSV writer."""
import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from cf_agent.schemas import Platform
from cf_agent.tools.registry import Tool, ToolArgs


@dataclass(frozen=True)
class ChannelBenchmark:
    cpm_usd: float
    cpc_usd: float
    recommended_format: str
    posting_window: str


PLATFORM_BENCHMARKS: dict[Platform, ChannelBenchmark] = {
    Platform.LINKEDIN: ChannelBenchmark(
        cpm_usd=32.00,
        cpc_usd=5.50,
        recommended_format="Thought-leadership post + 1.91:1 banner",
        posting_window="09:00 UTC",
    ),
    Platform.INSTAGRAM: ChannelBenchmark(
        cpm_usd=9.50,
        cpc_usd=1.35,
        recommended_format="Carousel / Reel + 1:1 visual",
        posting_window="14:00 UTC",
    ),
    Platform.YOUTUBE: ChannelBenchmark(
        cpm_usd=12.00,
        cpc_usd=2.10,
        recommended_format="30s In-Stream ad + 16:9 thumbnail",
        posting_window="17:00 UTC",
    ),
}


class BudgetArgs(ToolArgs):
    total_budget_usd: float = Field(gt=0, le=10_000_000)
    duration_days: int = Field(ge=1, le=90)
    youtube_pct: float = Field(ge=0, le=100)
    instagram_pct: float = Field(ge=0, le=100)
    linkedin_pct: float = Field(ge=0, le=100)
    start_date: str = Field(
        default="2026-01-01",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Campaign start date in YYYY-MM-DD format.",
    )
    csv_filename: str = Field(
        default="schedule.csv",
        pattern=r"^[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*\.csv$",
    )

    @model_validator(mode="after")
    def _must_sum_to_100(self) -> "BudgetArgs":
        total = self.youtube_pct + self.instagram_pct + self.linkedin_pct
        if abs(total - 100.0) > 0.01:
            raise ValueError(f"channel percentages must add up to 100, got {total:g}")
        date.fromisoformat(self.start_date)
        return self


def _allocate_cents(total_usd: float, weights: dict[Platform, float]) -> dict[Platform, float]:
    total_cents = round(total_usd * 100)
    active = [(p, w) for p, w in weights.items() if w > 0]
    alloc: dict[Platform, int] = {p: 0 for p in weights}
    running = 0
    for p, w in active:
        cents = int(total_cents * (w / 100.0))
        alloc[p] = cents
        running += cents
    remainder = total_cents - running
    if active and remainder != 0:
        largest = max(active, key=lambda item: item[1])[0]
        alloc[largest] += remainder
    return {p: round(cents / 100.0, 2) for p, cents in alloc.items()}


def build_budget_tool(output_dir: Path = Path("outputs")) -> Tool[BudgetArgs]:
    def handler(args: BudgetArgs) -> dict[str, Any]:
        weights = {
            Platform.YOUTUBE: args.youtube_pct,
            Platform.INSTAGRAM: args.instagram_pct,
            Platform.LINKEDIN: args.linkedin_pct,
        }
        channel_budgets = _allocate_cents(args.total_budget_usd, weights)
        start = date.fromisoformat(args.start_date)

        channels_summary: dict[str, dict[str, Any]] = {}
        total_impressions = 0
        total_clicks = 0

        for platform, spend in channel_budgets.items():
            if spend <= 0:
                continue
            bench = PLATFORM_BENCHMARKS[platform]
            est_impressions = int(round((spend / bench.cpm_usd) * 1000))
            est_clicks = int(round(spend / bench.cpc_usd))
            total_impressions += est_impressions
            total_clicks += est_clicks
            channels_summary[platform.value] = {
                "budget_pct": weights[platform],
                "total_budget_usd": spend,
                "avg_daily_spend_usd": round(spend / args.duration_days, 2),
                "benchmark_cpm_usd": bench.cpm_usd,
                "benchmark_cpc_usd": bench.cpc_usd,
                "est_impressions": est_impressions,
                "est_clicks": est_clicks,
            }

        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / args.csv_filename

        daily_cents_by_platform: dict[Platform, list[int]] = {}
        for platform, spend in channel_budgets.items():
            if spend <= 0:
                continue
            total_cents = round(spend * 100)
            base_cents, extra_days = divmod(total_cents, args.duration_days)
            daily_cents_by_platform[platform] = [
                base_cents + (1 if idx < extra_days else 0)
                for idx in range(args.duration_days)
            ]

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "day",
                    "date",
                    "platform",
                    "daily_spend_usd",
                    "recommended_format",
                    "est_impressions",
                    "est_clicks",
                    "posting_window",
                ],
            )
            writer.writeheader()
            for day_idx in range(1, args.duration_days + 1):
                day_date = (start + timedelta(days=day_idx - 1)).isoformat()
                for platform, spend in channel_budgets.items():
                    if spend <= 0:
                        continue
                    bench = PLATFORM_BENCHMARKS[platform]
                    daily_spend = round(
                        daily_cents_by_platform[platform][day_idx - 1] / 100.0, 2
                    )
                    writer.writerow(
                        {
                            "day": day_idx,
                            "date": day_date,
                            "platform": platform.value,
                            "daily_spend_usd": f"{daily_spend:.2f}",
                            "recommended_format": bench.recommended_format,
                            "est_impressions": int(round((daily_spend / bench.cpm_usd) * 1000)),
                            "est_clicks": int(round(daily_spend / bench.cpc_usd)),
                            "posting_window": bench.posting_window,
                        }
                    )

        return {
            "total_budget_usd": round(args.total_budget_usd, 2),
            "duration_days": args.duration_days,
            "schedule_csv_path": str(csv_path),
            "channels": channels_summary,
            "totals": {
                "est_impressions": total_impressions,
                "est_clicks": total_clicks,
            },
        }

    return Tool(
        name="allocate_budget_and_schedule",
        description=(
            "Deterministically split campaign budget across YouTube, Instagram, and LinkedIn "
            "using CPC/CPM benchmarks and write a daily spend & posting schedule CSV."
        ),
        args_model=BudgetArgs,
        handler=handler,
    )
