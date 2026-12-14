"""Per-model token pricing and cost estimation."""
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from cf_agent.schemas import Usage


class ModelPrice(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_per_million: float = Field(ge=0)
    output_per_million: float = Field(ge=0)
    source: str


PRICES: dict[tuple[str, str], ModelPrice] = {
    ("gemini", "gemini-2.5-flash"): ModelPrice(
        input_per_million=0.30,
        output_per_million=2.50,
        source="Google AI Gemini API pricing reference",
    ),
    ("gemini", "gemini-3.5-flash-lite"): ModelPrice(
        input_per_million=0.30,
        output_per_million=2.50,
        source="Google AI Gemini API pricing reference",
    ),
}


def estimate_cost(
    provider: str,
    model: str,
    usage: Usage,
    prices: Mapping[tuple[str, str], ModelPrice] | None = None,
) -> float | None:
    table = PRICES if prices is None else prices
    price = table.get((provider, model))
    if price is None:
        return None
    return (
        usage.prompt_tokens / 1_000_000 * price.input_per_million
        + usage.completion_tokens / 1_000_000 * price.output_per_million
    )
