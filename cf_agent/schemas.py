"""Strict Pydantic schemas for campaigns, LLM telemetry, and multi-turn tool calling."""
from enum import StrEnum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)


class Platform(StrEnum):
    LINKEDIN = "linkedin"
    INSTAGRAM = "instagram"
    YOUTUBE = "youtube"


class Objective(StrEnum):
    LEAD_GENERATION = "lead_generation"
    BRAND_AWARENESS = "brand_awareness"
    PRODUCT_LAUNCH = "product_launch"
    ENGAGEMENT = "engagement"
    WEBSITE_TRAFFIC = "website_traffic"


# Single source of truth for banner specs: platform -> (aspect ratio label, width px, height px)
PLATFORM_SPECS: dict[Platform, tuple[str, int, int]] = {
    Platform.LINKEDIN: ("1.91:1", 1200, 628),
    Platform.INSTAGRAM: ("1:1", 1080, 1080),
    Platform.YOUTUBE: ("16:9", 1280, 720),
}

# Imagen API supported aspect ratio closest to each platform's target shape
IMAGEN_ASPECT_RATIOS: dict[Platform, str] = {
    Platform.LINKEDIN: "16:9",
    Platform.INSTAGRAM: "1:1",
    Platform.YOUTUBE: "16:9",
}

_STRICT = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Usage(BaseModel):
    """Token counts for one LLM call."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class StreamChunk(BaseModel):
    """One streamed chunk from an LLM provider."""

    text: str = ""
    usage: Usage | None = None


class LLMResponse(BaseModel):
    """Finished result of one text/JSON generation with telemetry."""

    text: str
    provider: str
    model: str
    usage: Usage
    latency_s: float = Field(ge=0)
    time_to_first_token_s: float | None = Field(default=None, ge=0)
    attempts: int = Field(default=1, ge=1)
    cost_usd: float | None = Field(default=None, ge=0)


class ToolSpec(BaseModel):
    """Schema exposed to the model for one tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    description: str = Field(min_length=10)
    parameters: dict[str, Any]


class ToolCall(BaseModel):
    """A tool invocation requested by the model (untrusted until validated)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    id: str | None = None


class ToolResult(BaseModel):
    """Result returned to the model: either data or an error, never both."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    ok: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    call_id: str | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> "ToolResult":
        if self.ok and (self.data is None or self.error is not None):
            raise ValueError("a successful result needs data and no error")
        if not self.ok and (not self.error or self.data is not None):
            raise ValueError("a failed result needs an error and no data")
        return self

    def to_response(self) -> dict[str, Any]:
        if self.ok:
            return {"result": self.data}
        return {"error": self.error}


ChatRole = Literal["user", "model", "tool"]


class ChatMessage(BaseModel):
    """One turn in a multi-turn tool-calling conversation."""

    model_config = ConfigDict(extra="forbid")

    role: ChatRole
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    raw_content: Any = Field(default=None, exclude=True)


class ToolTurnResponse(BaseModel):
    """One model turn that may contain text, tool calls, or both."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    provider: str
    model: str
    usage: Usage
    latency_s: float = Field(ge=0)
    attempts: int = Field(default=1, ge=1)
    cost_usd: float | None = Field(default=None, ge=0)
    raw_content: Any = Field(default=None, exclude=True)


class TargetAudience(BaseModel):
    model_config = _STRICT

    persona: str = Field(min_length=3, max_length=200)
    industry: str = Field(min_length=2, max_length=100)
    company_size: str = Field(min_length=2, max_length=100)
    pain_points: list[str] = Field(min_length=1, max_length=5)


class ChannelSplit(BaseModel):
    model_config = _STRICT

    youtube_pct: float = Field(ge=0, le=100)
    instagram_pct: float = Field(ge=0, le=100)
    linkedin_pct: float = Field(ge=0, le=100)

    @model_validator(mode="after")
    def _must_total_100(self) -> "ChannelSplit":
        total = self.youtube_pct + self.instagram_pct + self.linkedin_pct
        if abs(total - 100) > 0.01:
            raise ValueError(f"channel percentages must add up to 100, got {total:g}")
        return self

    def pct_for(self, platform: Platform) -> float:
        return {
            Platform.YOUTUBE: self.youtube_pct,
            Platform.INSTAGRAM: self.instagram_pct,
            Platform.LINKEDIN: self.linkedin_pct,
        }[platform]

    def active_platforms(self) -> set[Platform]:
        return {p for p in Platform if self.pct_for(p) > 0}


_DERIVED_BRIEF_KEYS = {"aspect_ratio", "width_px", "height_px"}


class CreativeBrief(BaseModel):
    model_config = _STRICT

    platform: Platform
    headline: str = Field(min_length=3, max_length=80)
    primary_text: str = Field(min_length=10, max_length=3000)
    cta: str = Field(min_length=2, max_length=30)
    visual_prompt: str = Field(min_length=10, max_length=600)

    @model_validator(mode="before")
    @classmethod
    def _ignore_derived_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in _DERIVED_BRIEF_KEYS}
        return data

    @computed_field  # type: ignore[prop-decorator]
    @property
    def aspect_ratio(self) -> str:
        return PLATFORM_SPECS[self.platform][0]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def width_px(self) -> int:
        return PLATFORM_SPECS[self.platform][1]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def height_px(self) -> int:
        return PLATFORM_SPECS[self.platform][2]


class CampaignBlueprint(BaseModel):
    model_config = _STRICT

    campaign_name: str = Field(min_length=3, max_length=100)
    objective: Objective
    duration_days: int = Field(ge=1, le=90)
    total_budget_usd: float = Field(gt=0)
    target_audience: TargetAudience
    channel_split: ChannelSplit
    creative_briefs: list[CreativeBrief] = Field(min_length=1, max_length=3)
    assumptions: list[str] = Field(max_length=6)

    @model_validator(mode="after")
    def _briefs_match_funded_platforms(self) -> "CampaignBlueprint":
        platforms = [b.platform for b in self.creative_briefs]
        if len(platforms) != len(set(platforms)):
            raise ValueError("creative_briefs must have at most one brief per platform")
        funded = self.channel_split.active_platforms()
        if set(platforms) != funded:
            raise ValueError(
                "creative_briefs must cover exactly the platforms with budget above 0: "
                f"expected {sorted(p.value for p in funded)}, "
                f"got {sorted(p.value for p in platforms)}"
            )
        return self
