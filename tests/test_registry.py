import pytest
from pydantic import Field, ValidationError

from cf_agent.schemas import ToolCall, ToolResult
from cf_agent.tools.registry import Tool, ToolArgs, ToolError, ToolRegistry


class CtrArgs(ToolArgs):
    clicks: int = Field(ge=0)
    impressions: int = Field(gt=0)


def calc_ctr(args: CtrArgs) -> dict:
    if args.clicks > args.impressions:
        raise ToolError("clicks cannot exceed impressions")
    return {"ctr_pct": round(args.clicks / args.impressions * 100, 2)}


def make_registry(handler=calc_ctr) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool("calculate_ctr", "Calculate click-through rate.", CtrArgs, handler))
    return registry


def test_spec_exposes_strict_json_schema():
    spec = make_registry().specs()[0]
    assert spec.name == "calculate_ctr"
    assert set(spec.parameters["required"]) == {"clicks", "impressions"}
    assert spec.parameters["additionalProperties"] is False


def test_valid_call_returns_data():
    res = make_registry().execute(ToolCall(name="calculate_ctr", args={"clicks": 25, "impressions": 1000}, id="c1"))
    assert res.ok
    assert res.call_id == "c1"
    assert res.to_response() == {"result": {"ctr_pct": 2.5}}


def test_unknown_tool_lists_available():
    res = make_registry().execute(ToolCall(name="nope"))
    assert not res.ok
    assert "calculate_ctr" in (res.error or "")


def test_bad_args_never_call_handler():
    called = []
    res = make_registry(handler=called.append).execute(
        ToolCall(name="calculate_ctr", args={"clicks": -1, "impressions": 10})
    )
    assert not res.ok
    assert "clicks" in (res.error or "")
    assert called == []


def test_tool_error_surfaces_and_crash_is_hidden():
    res = make_registry().execute(ToolCall(name="calculate_ctr", args={"clicks": 15, "impressions": 10}))
    assert res.error == "clicks cannot exceed impressions"

    def broken(_):
        raise RuntimeError("secret-token")

    res2 = make_registry(handler=broken).execute(
        ToolCall(name="calculate_ctr", args={"clicks": 1, "impressions": 10})
    )
    assert not res2.ok
    assert "RuntimeError" in (res2.error or "")
    assert "secret-token" not in (res2.error or "")


def test_result_validation():
    with pytest.raises(ValidationError):
        ToolResult(name="x", ok=True, data={}, error="bad")
