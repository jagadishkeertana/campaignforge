"""Schema-validated tool execution loop (max_iterations = 8 by default) with Brand RAG & Memory."""
from dataclasses import dataclass, field

from cf_agent.llm.client import LLMClient
from cf_agent.memory.long_term import BrandMemoryStore
from cf_agent.memory.short_term import ConversationMemoryManager
from cf_agent.schemas import ChatMessage, ToolCall, ToolResult
from cf_agent.tools.registry import ToolRegistry

DEFAULT_SYSTEM_PROMPT = """You are CampaignForge AI, a senior digital marketing campaign agent.
Use your registered tools to complete the user's campaign request end to end:
1. Search the Brand Guidelines & Product Fact Sheet (`search_brand_guidelines`) BEFORE drafting copy or choosing colors/CTAs.
2. Research competitors, hashtags, and platform trends using web search (`search_competitors_and_trends`).
3. Compute a deterministic budget allocation and daily schedule CSV (`allocate_budget_and_schedule`).
4. Generate platform-sized marketing banners (`generate_marketing_banner` for LinkedIn 1.91:1, Instagram 1:1, YouTube 16:9) using the brand's saved hex colors.
5. Queue the campaign posts in the sandbox social scheduler (`schedule_social_post`) with the generated banner paths.
6. If the user states a new persistent brand rule or preference (colors, tone, platform constraints), save it via `save_brand_rule`. Use `recall_campaign_learnings` / `save_campaign_learning` for historical campaign insights.

Rules:
- Batch independent tool calls in parallel within the same turn whenever possible (e.g., call `search_brand_guidelines` + `search_competitors_and_trends` + `allocate_budget_and_schedule` together; call all `generate_marketing_banner` calls in one turn; call all `schedule_social_post` calls in one turn) so the workflow finishes within `max_iterations`.
- Ground every product claim, metric, SLA, pricing tier, and brand guideline in `search_brand_guidelines` results with strict `[Doc Name, Page X]` citations. NEVER invent unverified product specs or metrics.
- Obey all Long-Term Brand Memory rules (e.g., hex palette, no emojis on LinkedIn, 5-second YouTube hook).
- Ground tool arguments in the user's request and tool outputs; never invent file paths.
- Only call scheduler tools with banner file paths returned by the banner generator tool.
- If a tool fails with an external API/configuration error rather than an argument mistake, do not retry the exact same call repeatedly; continue with other tools or report the error clearly.
- After completing tool calls, present the full campaign summary including platform ad copy with `[Doc Name, Page X]` citations, generated banner paths, schedule CSV path, and queued post IDs."""


def build_system_prompt(
    *,
    base_prompt: str = DEFAULT_SYSTEM_PROMPT,
    memory_store: BrandMemoryStore | None = None,
    brand_name: str | None = None,
) -> str:
    """Inject persistent Long-Term Brand Memory rules and banner hex defaults into the system prompt."""
    if memory_store is None:
        return base_prompt
    banner_defaults = memory_store.get_banner_defaults(brand_name=brand_name)
    rules_block = memory_store.format_for_prompt(brand_name=brand_name)
    return (
        f"{base_prompt}\n\n"
        "=== Persistent Long-Term Brand Memory (Always Enforce) ===\n"
        f"Active Banner Defaults: brand_name='{banner_defaults['brand_name']}', "
        f"primary_hex='{banner_defaults['primary_hex']}', "
        f"accent_hex='{banner_defaults['accent_hex']}'.\n"
        f"{rules_block}"
    )


@dataclass(frozen=True)
class ToolExecutionStep:
    iteration: int
    call: ToolCall
    result: ToolResult


@dataclass
class AgentRunResult:
    final_text: str
    iterations: int
    reached_max_iterations: bool
    steps: list[ToolExecutionStep] = field(default_factory=list)
    messages: list[ChatMessage] = field(default_factory=list)


def run_tool_loop(
    client: LLMClient,
    registry: ToolRegistry,
    prompt: str,
    *,
    system: str = DEFAULT_SYSTEM_PROMPT,
    max_iterations: int = 8,
    temperature: float = 0.2,
    memory_store: BrandMemoryStore | None = None,
    brand_name: str | None = None,
    conversation_memory: ConversationMemoryManager | None = None,
) -> AgentRunResult:
    """Run the schema-validated model -> tool -> model loop up to `max_iterations`."""
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    effective_system = (
        build_system_prompt(
            base_prompt=system, memory_store=memory_store, brand_name=brand_name
        )
        if memory_store is not None
        else system
    )

    user_message = prompt
    if conversation_memory is not None:
        ctx = conversation_memory.build_context_block()
        if ctx:
            user_message = (
                f"{ctx}\n\n"
                f"Current User Request:\n{prompt}"
            )

    messages: list[ChatMessage] = [ChatMessage(role="user", text=user_message)]
    specs = registry.specs()
    steps: list[ToolExecutionStep] = []

    for iteration in range(1, max_iterations + 1):
        turn = client.generate_turn(
            messages,
            system=effective_system,
            tools=specs,
            temperature=temperature,
            label=f"agent_turn_{iteration}",
        )
        messages.append(
            ChatMessage(
                role="model",
                text=turn.text,
                tool_calls=turn.tool_calls,
                raw_content=turn.raw_content,
            )
        )

        if not turn.tool_calls:
            if conversation_memory is not None:
                conversation_memory.record_turn(
                    prompt, turn.text, steps=steps, llm_client=client
                )
            return AgentRunResult(
                final_text=turn.text,
                iterations=iteration,
                reached_max_iterations=False,
                steps=steps,
                messages=messages,
            )

        results: list[ToolResult] = []
        for call in turn.tool_calls:
            result = registry.execute(call)
            results.append(result)
            steps.append(ToolExecutionStep(iteration=iteration, call=call, result=result))

        messages.append(ChatMessage(role="tool", tool_results=results))

    # Ask once without tools for a clean final summary when max_iterations was hit.
    final_turn = client.generate_turn(
        messages,
        system=effective_system,
        tools=None,
        temperature=temperature,
        label="agent_final_summary",
    )
    summary_text = final_turn.text.strip()
    if not summary_text:
        lines = ["Reached max_iterations before completing all steps. Tool execution summary:"]
        for s in steps:
            outcome = "OK" if s.result.ok else f"ERROR: {s.result.error}"
            lines.append(f"- [iter {s.iteration}] {s.call.name}: {outcome}")
        summary_text = "\n".join(lines)
    messages.append(
        ChatMessage(
            role="model",
            text=summary_text,
            raw_content=final_turn.raw_content,
        )
    )
    if conversation_memory is not None:
        conversation_memory.record_turn(
            prompt, summary_text, steps=steps, llm_client=client
        )
    return AgentRunResult(
        final_text=summary_text,
        iterations=max_iterations,
        reached_max_iterations=True,
        steps=steps,
        messages=messages,
    )
