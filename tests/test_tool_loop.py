from types import SimpleNamespace

import pytest
from pydantic import Field

from cf_agent.agent.loop import run_tool_loop
from cf_agent.llm.base import LLMError, ProviderTurnResult
from cf_agent.llm.client import LLMClient
from cf_agent.llm.gemini_provider import GeminiProvider
from cf_agent.llm.tracker import CostTracker
from cf_agent.schemas import ChatMessage, ToolCall, Usage
from cf_agent.tools.registry import Tool, ToolArgs, ToolRegistry


class DoubleArgs(ToolArgs):
    n: int = Field(ge=0)


class ScriptedProvider:
    name = "gemini"
    model = "gemini-2.5-flash"

    def __init__(self, turns: list[ProviderTurnResult]):
        self._turns = list(turns)
        self.calls: list[list[ChatMessage]] = []

    def stream(self, prompt, **kwargs):  # pragma: no cover
        raise NotImplementedError

    def generate_turn(self, messages, **kwargs) -> ProviderTurnResult:
        self.calls.append(list(messages))
        return self._turns.pop(0)


def make_double_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool("double_n", "Double a non-negative integer.", DoubleArgs, lambda a: {"value": a.n * 2}))
    return reg


def test_loop_recovers_from_invalid_tool_args_and_finishes():
    provider = ScriptedProvider(
        [
            ProviderTurnResult(
                text="",
                tool_calls=[ToolCall(name="double_n", args={"n": -5}, id="1")],
                usage=Usage(prompt_tokens=10, completion_tokens=5),
            ),
            ProviderTurnResult(
                text="",
                tool_calls=[ToolCall(name="double_n", args={"n": 7}, id="2")],
                usage=Usage(prompt_tokens=20, completion_tokens=5),
            ),
            ProviderTurnResult(
                text="Final doubled value is 14.",
                tool_calls=[],
                usage=Usage(prompt_tokens=30, completion_tokens=8),
            ),
        ]
    )
    tracker = CostTracker()
    client = LLMClient(provider, sleep=lambda _: None, tracker=tracker)
    res = run_tool_loop(client, make_double_registry(), "Double 7", max_iterations=8)

    assert not res.reached_max_iterations
    assert res.iterations == 3
    assert res.final_text == "Final doubled value is 14."
    assert len(res.steps) == 2
    assert not res.steps[0].result.ok
    assert res.steps[1].result.data == {"value": 14}
    assert tracker.summary().calls == 3


def test_loop_respects_max_iterations_8_and_summarizes():
    infinite_call = ProviderTurnResult(
        text="",
        tool_calls=[ToolCall(name="double_n", args={"n": 1})],
        usage=Usage(prompt_tokens=5, completion_tokens=5),
    )
    summary_turn = ProviderTurnResult(
        text="Stopped at iteration limit with partial results.",
        tool_calls=[],
        usage=Usage(prompt_tokens=10, completion_tokens=10),
    )
    provider = ScriptedProvider([infinite_call] * 8 + [summary_turn])
    client = LLMClient(provider, sleep=lambda _: None)

    res = run_tool_loop(client, make_double_registry(), "Keep doubling", max_iterations=8)
    assert res.reached_max_iterations is True
    assert res.iterations == 8
    assert len(res.steps) == 8
    assert res.final_text == "Stopped at iteration limit with partial results."


def test_gemini_provider_extracts_function_calls_and_ignores_thought_text():
    fake_part_thought = SimpleNamespace(text="internal reasoning", thought=True, function_call=None)
    fake_part_fc = SimpleNamespace(
        text=None,
        thought=False,
        function_call=SimpleNamespace(name="double_n", args={"n": 4}, id="fc_1"),
    )
    fake_response = SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[fake_part_thought, fake_part_fc]))],
        usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=6, thoughts_token_count=3),
    )
    fake_sdk_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kwargs: fake_response)
    )
    provider = GeminiProvider(api_key="fake", model="gemini-2.5-flash", client=fake_sdk_client)
    turn = provider.generate_turn(
        [ChatMessage(role="user", text="Double 4")],
        tools=make_double_registry().specs(),
    )
    assert turn.text == ""
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "double_n"
    assert turn.tool_calls[0].args == {"n": 4}
    assert turn.usage.prompt_tokens == 12
    assert turn.usage.completion_tokens == 9


def test_loop_executes_parallel_tool_calls_in_single_turn():
    provider = ScriptedProvider(
        [
            ProviderTurnResult(
                text="",
                tool_calls=[
                    ToolCall(name="double_n", args={"n": 3}, id="a"),
                    ToolCall(name="double_n", args={"n": 5}, id="b"),
                ],
                usage=Usage(prompt_tokens=10, completion_tokens=6),
            ),
            ProviderTurnResult(
                text="Doubled values are 6 and 10.",
                tool_calls=[],
                usage=Usage(prompt_tokens=20, completion_tokens=8),
            ),
        ]
    )
    client = LLMClient(provider, sleep=lambda _: None)
    res = run_tool_loop(client, make_double_registry(), "Double 3 and 5", max_iterations=8)
    assert res.iterations == 2
    assert len(res.steps) == 2
    assert res.steps[0].result.data == {"value": 6}
    assert res.steps[1].result.data == {"value": 10}
    assert len(provider.calls[1][2].tool_results) == 2


def test_gemini_provider_raises_on_empty_safety_blocked_candidate():
    fake_response = SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[]), finish_reason="SAFETY")],
        usage_metadata=None,
    )
    fake_sdk_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kwargs: fake_response)
    )
    provider = GeminiProvider(api_key="fake", model="gemini-2.5-flash", client=fake_sdk_client)
    with pytest.raises(LLMError, match="SAFETY"):
        provider.generate_turn([ChatMessage(role="user", text="hi")])


def test_loop_edge_cases_invalid_max_iter_and_unknown_tool_recovery():
    client = LLMClient(ScriptedProvider([]), sleep=lambda _: None)
    with pytest.raises(ValueError, match="max_iterations"):
        run_tool_loop(client, make_double_registry(), "hi", max_iterations=0)

    provider = ScriptedProvider(
        [
            ProviderTurnResult(
                text="",
                tool_calls=[ToolCall(name="nonexistent_tool", args={}, id="u1")],
                usage=Usage(prompt_tokens=10, completion_tokens=5),
            ),
            ProviderTurnResult(
                text="Recovered after unknown tool error.",
                tool_calls=[],
                usage=Usage(prompt_tokens=15, completion_tokens=5),
            ),
        ]
    )
    res = run_tool_loop(
        LLMClient(provider, sleep=lambda _: None),
        make_double_registry(),
        "test",
        max_iterations=8,
    )
    assert not res.reached_max_iterations
    assert len(res.steps) == 1
    assert not res.steps[0].result.ok
    assert "Available tools: double_n" in (res.steps[0].result.error or "")
