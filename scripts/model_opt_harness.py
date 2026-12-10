"""Command and event adapters for one noninteractive optimization round."""

import json
import os
from pathlib import Path
import re
import shutil


HARNESSES = {"codex": "codex", "claude": "claude", "dsh": "dsh"}


def executable(name, settings):
    configured = settings.get("executable", settings.get("codex", HARNESSES[name]))
    path = shutil.which(str(Path(configured).expanduser()))
    if not path:
        raise ValueError(f"{name} executable not found: {configured}")
    return os.path.abspath(path)


def command(name, program, run, result):
    schema = run / "schema.json"
    if name == "codex":
        return [program, "exec", "--disable", "multi_agent", "--disable", "multi_agent_v2",
                "--add-dir", str(run), "--json", "--output-schema", str(schema), "-o", str(result), "-"]
    if name == "claude":
        return [program, "--print", "--verbose", "--output-format", "stream-json",
                "--json-schema", schema.read_text(), "--disallowedTools", "Agent", "--add-dir", str(run)]
    return [program, "--profile", "headless", "--json", "--add-dir", str(run), "-"]


def events(path):
    with path.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                yield event


def usage_event(name, event):
    kind = event.get("type")
    if name == "codex" and kind == "turn.completed":
        return event.get("usage")
    if name == "claude" and kind == "result":
        return event.get("usage")
    if name == "dsh" and kind == "status" and event.get("phase") == "step_end":
        return event.get("usage")
    return None


def read_usage(name, path):
    totals = {}
    for event in events(path):
        usage = usage_event(name, event)
        if isinstance(usage, dict):
            for key, value in usage.items():
                if type(value) is int:
                    totals[key] = totals.get(key, 0) + value
    return totals or None


def read_result(name, path, result):
    if name == "codex":
        return json.loads(result.read_text())
    if name == "claude":
        final = next((event for event in events(path) if event.get("type") == "result"), {})
        if final.get("is_error") or final.get("subtype") != "success":
            raise ValueError("Claude Code did not return a successful structured result")
        return final.get("structured_output")

    # DSH publishes final assistant text as one or more blocks after the last tool result.
    blocks = []
    for event in events(path):
        if event.get("type") == "text":
            blocks.append(event.get("text", ""))
        elif event.get("type") == "tool_result" or (
                event.get("type") == "status" and event.get("phase") == "step_start"):
            blocks.clear()
    response = "\n".join(blocks).strip()
    fence = re.search(r"(?:^|\n)```(?:json)?[ \t]*\n(.*?)\n```$", response, re.DOTALL)
    if fence:
        response = fence.group(1)
    try:
        return json.loads(response)
    except ValueError as error:
        raise ValueError("DSH did not end with a JSON result") from error


def codex_event_text(event):
    phase = event.get("type")
    item = event.get("item") or {}
    kind = item.get("type")
    if phase == "error" or phase == "turn.failed":
        return f"[error] {(event.get('error') or event).get('message', '')}"
    if phase == "turn.completed":
        usage = event.get("usage") or {}
        return f"[tokens] input {usage.get('input_tokens', '?')} / output {usage.get('output_tokens', '?')}"
    if phase == "item.started" and kind == "command_execution":
        return f"$ {item['command']}"
    if kind == "mcp_tool_call" and phase in ("item.started", "item.completed"):
        return f"[tool] {item['server']}.{item['tool']} ({item['status']})"
    if phase != "item.completed":
        return None
    if kind == "agent_message":
        return f"[agent] {item['text']}"
    if kind == "command_execution":
        output = (item.get("aggregated_output") or "").rstrip()
        if len(output) > 2000:
            output = "[... full output in events.jsonl ...]\n" + output[-2000:]
        return f"[exit {item.get('exit_code')}] {output}".rstrip()
    if kind == "file_change":
        return "\n".join(f"[file {change['kind']}] {change['path']}" for change in item["changes"])
    if kind == "web_search":
        return f"[search] {item.get('query', '')}"
    if kind == "error":
        return f"[error] {item['message']}"
    return None


def event_text(name, event):
    if name == "codex":
        return codex_event_text(event)
    kind = event.get("type")
    usage = usage_event(name, event)
    if isinstance(usage, dict):
        counters = ", ".join(f"{key}={value}" for key, value in usage.items() if type(value) is int)
        if counters:
            return f"[tokens] {counters}"
    if name == "claude":
        content = event.get("message", {}).get("content", [])
        if kind == "assistant":
            return "\n".join(
                f"[agent] {part['text']}" if part.get("type") == "text" else
                f"[tool] {part['name']} {json.dumps(part.get('input', {}), ensure_ascii=False)}"
                for part in content if part.get("type") in {"text", "tool_use"}
            )
        if kind == "user":
            return "\n".join(
                f"[tool result] {part.get('content', '')}"
                for part in content if part.get("type") == "tool_result"
            )
    if name == "dsh":
        if kind == "text":
            return f"[agent] {event['text']}"
        if kind == "tool_call":
            return f"[tool] {event['tool']} {json.dumps(event.get('input'), ensure_ascii=False)}"
        if kind == "tool_result":
            return f"[tool result {event.get('status')}] {event.get('result', '')}"
        if kind == "error":
            return f"[error] {event.get('message', '')}"
    return None
