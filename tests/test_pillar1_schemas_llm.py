import pytest
from pydantic import ValidationError

from cf_agent.config import ConfigError, Settings
from cf_agent.llm.base import LLMError, LLMTransientError, LLMValidationError, ProviderTurnResult
from cf_agent.llm.client import LLMClient
from cf_agent.llm.tracker import CostTracker
from cf_agent.schemas import (
    CampaignBlueprint,
    ChannelSplit,
    CreativeBrief,
    Objective,
    Platform,
    StreamChunk,
    TargetAudience,
    ToolResult,
    Usage,
)


def _sample_brief(platform: Platform) -> CreativeBrief:
    return CreativeBrief(
        platform=platform,
        headline="Cut campaign prep by 42%",
        primary_text="Automate B2B campaign planning with verified brand citations.",
        cta="Book a demo",
        visual_prompt="Dark midnight slate isometric workflow nodes with blue accents",
    )


def test_pillar1_schemas_enforce_strict_constraints():
    # ChannelSplit must sum to 100.
    split = ChannelSplit(youtube_pct=30, instagram_pct=20, linkedin_pct=50)
    assert split.active_platforms() == {
        Platform.YOUTUBE,
        Platform.INSTAGRAM,
        Platform.LINKEDIN,
    }
    with pytest.raises(ValidationError, match="100"):
        ChannelSplit(youtube_pct=40, instagram_pct=30, linkedin_pct=20)

    # CreativeBrief strips caller-supplied derived keys and computes PLATFORM_SPECS.
    ig_brief = CreativeBrief.model_validate(
        {
            "platform": "instagram",
            "headline": "Scale AI workflows",
            "primary_text": "Verified SOC 2 Type II automation for marketing teams.",
            "cta": "Start trial",
            "visual_prompt": "Minimal dark slate square geometric architecture",
            "aspect_ratio": "99:1",
            "width_px": 1,
            "height_px": 1,
        }
    )
    assert ig_brief.aspect_ratio == "1:1"
    assert (ig_brief.width_px, ig_brief.height_px) == (1080, 1080)

    audience = TargetAudience(
        persona="VP Marketing",
        industry="B2B SaaS",
        company_size="50-500",
        pain_points=["Slow launch prep"],
    )

    # Funded platforms must match creative_briefs 1:1.
    with pytest.raises(ValidationError, match="expected"):
        CampaignBlueprint(
            campaign_name="Q3 Launch",
            objective=Objective.LEAD_GENERATION,
            duration_days=14,
            total_budget_usd=6000,
            target_audience=audience,
            channel_split=ChannelSplit(youtube_pct=0, instagram_pct=40, linkedin_pct=60),
            creative_briefs=[_sample_brief(Platform.LINKEDIN)],
            assumptions=[],
        )

    # Duplicate platform briefs rejected.
    with pytest.raises(ValidationError, match="at most one brief"):
        CampaignBlueprint(
            campaign_name="Q3 Launch",
            objective=Objective.LEAD_GENERATION,
            duration_days=14,
            total_budget_usd=6000,
            target_audience=audience,
            channel_split=ChannelSplit(youtube_pct=0, instagram_pct=0, linkedin_pct=100),
            creative_briefs=[
                _sample_brief(Platform.LINKEDIN),
                _sample_brief(Platform.LINKEDIN),
            ],
            assumptions=[],
        )

    # ToolResult consistency check.
    with pytest.raises(ValidationError):
        ToolResult(name="t", ok=True, data=None, error=None)
    with pytest.raises(ValidationError):
        ToolResult(name="t", ok=False, data={"x": 1}, error="err")


def test_pillar1_llm_client_retries_repairs_and_tracks_costs():
    class FlakyRepairProvider:
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        def __init__(self) -> None:
            self.calls = 0

        def stream(self, prompt, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise LLMTransientError("429 rate limit")
            if self.calls == 2:
                # Bad JSON missing required fields -> triggers structured repair.
                yield StreamChunk(
                    text='{"youtube_pct": 50}',
                    usage=Usage(prompt_tokens=100, completion_tokens=20),
                )
                return
            yield StreamChunk(
                text='{"youtube_pct": 30, "instagram_pct": 20, "linkedin_pct": 50}',
                usage=Usage(prompt_tokens=150, completion_tokens=25),
            )

        def generate_turn(self, messages, **kwargs) -> ProviderTurnResult:  # pragma: no cover
            raise NotImplementedError

    sleeps: list[float] = []
    tracker = CostTracker()
    client = LLMClient(
        FlakyRepairProvider(),
        max_retries=2,
        sleep=sleeps.append,
        jitter=lambda lo, hi: hi,
        tracker=tracker,
    )
    res = client.generate_structured("Split 30/20/50", ChannelSplit, max_repairs=2)
    assert res.parsed.linkedin_pct == 50
    assert res.repairs == 1
    assert len(sleeps) == 1
    summary = tracker.summary()
    assert summary.calls == 2
    assert summary.retries == 1
    assert summary.cost_usd is not None and summary.cost_usd > 0

    # Exhausting structured repairs raises LLMValidationError.
    class AlwaysBadJsonProvider:
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        def stream(self, prompt, **kwargs):
            yield StreamChunk(text='{"bad": true}', usage=Usage(prompt_tokens=5, completion_tokens=5))

        def generate_turn(self, messages, **kwargs):  # pragma: no cover
            raise NotImplementedError

    bad_client = LLMClient(AlwaysBadJsonProvider(), sleep=lambda _: None)
    with pytest.raises(LLMValidationError):
        bad_client.generate_structured("split", ChannelSplit, max_repairs=1)


def test_pillar1_mid_stream_failure_not_retried_and_config_error():
    class MidStreamFailProvider:
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        def __init__(self) -> None:
            self.calls = 0

        def stream(self, prompt, **kwargs):
            self.calls += 1
            yield StreamChunk(text="partial ")
            raise LLMTransientError("connection reset mid-stream")

        def generate_turn(self, messages, **kwargs):  # pragma: no cover
            raise NotImplementedError

    provider = MidStreamFailProvider()
    client = LLMClient(provider, max_retries=3, sleep=lambda _: None)
    tokens: list[str] = []
    with pytest.raises(LLMTransientError, match="mid-stream"):
        client.generate("hi", on_token=tokens.append)
    assert provider.calls == 1
    assert tokens == ["partial "]

    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        Settings(gemini_api_key=None).require_key("gemini")
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        Settings(gemini_api_key="   ").require_key("gemini")

    class EmptyTextProvider:
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        def stream(self, prompt, **kwargs):
            yield StreamChunk(text="   ")

        def generate_turn(self, messages, **kwargs):  # pragma: no cover
            raise NotImplementedError

    with pytest.raises(LLMError, match="no text"):
        LLMClient(EmptyTextProvider(), sleep=lambda _: None).generate("hi")
