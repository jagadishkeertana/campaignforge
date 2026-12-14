"""Gemini implementation of LLMProvider using the official google-genai SDK."""
from collections.abc import Iterator
from typing import Any

from google import genai
from google.genai import errors, types

from cf_agent.llm.base import LLMError, LLMTransientError, ProviderTurnResult
from cf_agent.schemas import ChatMessage, StreamChunk, ToolCall, ToolSpec, Usage

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
_NETWORK_ERROR_NAMES = {"TransportError", "TimeoutException"}


def _extract_usage(obj: Any) -> Usage | None:
    meta = getattr(obj, "usage_metadata", None)
    if meta is None:
        return None
    prompt = getattr(meta, "prompt_token_count", 0) or 0
    completion = (getattr(meta, "candidates_token_count", 0) or 0) + (
        getattr(meta, "thoughts_token_count", 0) or 0
    )
    return Usage(prompt_tokens=prompt, completion_tokens=completion)


def _is_network_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return bool({k.__name__ for k in type(exc).__mro__} & _NETWORK_ERROR_NAMES)


def _translate(exc: Exception) -> LLMError | None:
    if isinstance(exc, errors.APIError):
        msg = f"Gemini API error {exc.code}: {exc.message}"
        if exc.code in RETRYABLE_STATUS:
            return LLMTransientError(msg)
        return LLMError(msg)
    if _is_network_error(exc):
        return LLMTransientError(f"Network problem talking to Gemini ({type(exc).__name__})")
    return None


def _to_gemini_contents(messages: list[ChatMessage]) -> list[types.Content]:
    contents: list[types.Content] = []
    for msg in messages:
        if msg.role == "model" and msg.raw_content is not None:
            contents.append(msg.raw_content)
            continue

        if msg.role == "user":
            contents.append(
                types.Content(role="user", parts=[types.Part.from_text(text=msg.text)])
            )
        elif msg.role == "model":
            parts: list[types.Part] = []
            if msg.text:
                parts.append(types.Part.from_text(text=msg.text))
            for tc in msg.tool_calls:
                parts.append(types.Part.from_function_call(name=tc.name, args=tc.args))
            if parts:
                contents.append(types.Content(role="model", parts=parts))
        elif msg.role == "tool":
            parts = [
                types.Part.from_function_response(
                    name=tr.name, response=tr.to_response(), id=tr.call_id
                )
                for tr in msg.tool_results
            ]
            contents.append(types.Content(role="user", parts=parts))
    return contents


def _to_gemini_tools(tools: list[ToolSpec] | None) -> list[types.Tool] | None:
    if not tools:
        return None
    decls = [
        types.FunctionDeclaration(
            name=spec.name,
            description=spec.description,
            parameters_json_schema=spec.parameters,
        )
        for spec in tools
    ]
    return [types.Tool(function_declarations=decls)]


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: float = 60.0,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )

    def stream(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.7,
        max_output_tokens: int | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json" if response_schema else None,
            response_json_schema=response_schema,
        )
        try:
            for chunk in self._client.models.generate_content_stream(
                model=self.model, contents=prompt, config=config
            ):
                yield StreamChunk(text=chunk.text or "", usage=_extract_usage(chunk))
        except Exception as exc:
            translated = _translate(exc)
            if translated is None:
                raise
            raise translated from exc

    def generate_turn(
        self,
        messages: list[ChatMessage],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
    ) -> ProviderTurnResult:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            tools=_to_gemini_tools(tools),
        )
        contents = _to_gemini_contents(messages)
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        except Exception as exc:
            translated = _translate(exc)
            if translated is None:
                raise
            raise translated from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        raw_content = None
        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None) is not None:
            raw_content = candidates[0].content
            for part in getattr(raw_content, "parts", None) or []:
                if getattr(part, "text", None) and not getattr(part, "thought", False):
                    text_parts.append(part.text)
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    tool_calls.append(
                        ToolCall(
                            name=fc.name,
                            args=dict(fc.args or {}),
                            id=getattr(fc, "id", None),
                        )
                    )

        if not text_parts and not tool_calls and candidates:
            finish_reason = getattr(candidates[0], "finish_reason", None)
            if finish_reason is not None:
                raise LLMError(f"Model produced empty response (finish_reason={finish_reason}).")

        usage = _extract_usage(response) or Usage()
        return ProviderTurnResult(
            text="".join(text_parts),
            tool_calls=tool_calls,
            usage=usage,
            raw_content=raw_content,
        )
