"""Pure-Python MCP verification & tool-testing client (zero Node.js / npm required).

List tools over stdio (spawns the server automatically):
    python -m cf_agent.mcp_check

Run safe read-only smoke tests over stdio:
    python -m cf_agent.mcp_check --smoke-test

Call any MCP tool directly with key=value args (Windows-friendly) or JSON:
    python -m cf_agent.mcp_check --call search_brand_guidelines --arg query="99.95% SLA" --arg top_k=2

Test a running Streamable HTTP server:
    python -m cf_agent.mcp_check --url http://127.0.0.1:8001/mcp --smoke-test
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client


def _parse_kv_value(raw: str) -> Any:
    lower = raw.lower()
    if lower in {"true", "false", "null"} or raw.startswith(("{", "[", '"')):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _extract_result_payload(call_result: Any) -> Any:
    parts: list[str] = []
    for item in getattr(call_result, "content", None) or []:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(text)
    joined = "\n".join(parts).strip()
    if not joined:
        return {}
    try:
        return json.loads(joined)
    except json.JSONDecodeError:
        return joined


async def _run_session(
    session: ClientSession,
    *,
    call_tool: str | None,
    call_args: dict[str, Any],
    smoke_test: bool,
    verbose: bool,
) -> dict[str, Any]:
    await session.initialize()
    tools_resp = await session.list_tools()
    tools = list(tools_resp.tools)
    output: dict[str, Any] = {
        "tools": [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": getattr(t, "input_schema", None)
                or getattr(t, "inputSchema", None),
            }
            if verbose
            else t.name
            for t in tools
        ]
    }

    if smoke_test:
        smoke_calls = [
            ("list_brand_rules", {"category": "all"}),
            ("search_brand_guidelines", {"query": "99.95% uptime SLA", "top_k": 2}),
            ("recall_campaign_learnings", {"query": "LinkedIn CTR", "top_k": 2}),
            ("list_scheduled_posts", {}),
        ]
        smoke_results: dict[str, Any] = {}
        for name, args in smoke_calls:
            res = await session.call_tool(name, args)
            smoke_results[name] = _extract_result_payload(res)
        output["smoke_test"] = smoke_results

    if call_tool:
        res = await session.call_tool(call_tool, call_args)
        output["call"] = {
            "tool": call_tool,
            "args": call_args,
            "isError": bool(getattr(res, "isError", False)),
            "result": _extract_result_payload(res),
        }

    return output


async def _check_stdio(
    *,
    call_tool: str | None = None,
    call_args: dict[str, Any] | None = None,
    smoke_test: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "cf_agent.mcp_server", "--transport", "stdio"],
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            return await _run_session(
                session,
                call_tool=call_tool,
                call_args=call_args or {},
                smoke_test=smoke_test,
                verbose=verbose,
            )


async def _check_http(
    url: str,
    *,
    call_tool: str | None = None,
    call_args: dict[str, Any] | None = None,
    smoke_test: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    async with streamable_http_client(url) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            return await _run_session(
                session,
                call_tool=call_tool,
                call_args=call_args or {},
                smoke_test=smoke_test,
                verbose=verbose,
            )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Verify & test CampaignForge MCP server tools in pure Python.")
    parser.add_argument(
        "--url",
        default=None,
        help="Optional Streamable HTTP MCP URL (e.g. http://127.0.0.1:8001/mcp). Omit to test stdio.",
    )
    parser.add_argument(
        "--call",
        default=None,
        help="Optional MCP tool name to invoke, e.g. search_brand_guidelines.",
    )
    parser.add_argument(
        "--args",
        default="{}",
        help="JSON object string of arguments for --call (default: '{}').",
    )
    parser.add_argument(
        "--arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable key=value argument for --call (avoids shell JSON quoting issues).",
    )
    parser.add_argument(
        "--args-file",
        default=None,
        help="Optional path to a JSON file of arguments for --call.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Execute read-only smoke checks across Brand RAG, Brand Memory, and Scheduler queue.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print tool descriptions and JSON input schemas.",
    )
    args = parser.parse_args()

    try:
        if args.args_file:
            parsed_args = json.loads(Path(args.args_file).read_text(encoding="utf-8"))
        else:
            parsed_args = json.loads(args.args)
        if not isinstance(parsed_args, dict):
            raise ValueError("--args / --args-file must decode to a JSON object")
        for item in args.arg:
            if "=" not in item:
                raise ValueError(f"--arg must be KEY=VALUE, got: {item!r}")
            k, v = item.split("=", 1)
            parsed_args[k.strip()] = _parse_kv_value(v)
    except Exception as exc:
        print(f"Invalid tool arguments: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    try:
        coro = (
            _check_http(
                args.url,
                call_tool=args.call,
                call_args=parsed_args,
                smoke_test=args.smoke_test,
                verbose=args.verbose,
            )
            if args.url
            else _check_stdio(
                call_tool=args.call,
                call_args=parsed_args,
                smoke_test=args.smoke_test,
                verbose=args.verbose,
            )
        )
        payload = asyncio.run(coro)
    except BaseException as exc:
        if args.url:
            print(
                f"Failed to connect to MCP server at {args.url}.\n"
                "Make sure `python -m cf_agent.mcp_server --transport streamable-http` "
                "is running on that host/port (default port is 8001, while publishing.service uses 8000).",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc
        raise

    tools = payload["tools"]
    print(f"Connected ({'streamable-http' if args.url else 'stdio'}). Tools ({len(tools)}):")
    for item in tools:
        if isinstance(item, dict):
            print(f"  - {item['name']}: {item['description']}")
            if item.get("input_schema"):
                print(f"    schema: {json.dumps(item['input_schema'])}")
        else:
            print(f"  - {item}")

    if "smoke_test" in payload:
        print("\n=== MCP Smoke Test Results ===")
        print(json.dumps(payload["smoke_test"], indent=2))

    if "call" in payload:
        print("\n=== MCP Tool Call Result ===")
        print(json.dumps(payload["call"], indent=2))


if __name__ == "__main__":
    main()
