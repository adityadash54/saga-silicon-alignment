"""Run `claude -p --output-format stream-json` and show progress as it runs.

The CLI prints one JSON event per line: assistant messages (notes and tool
calls), tool results, and a final `result` event with the same fields as
`--output-format json`. This module reads those events while the agent
works and prints one short line per step to stderr:

    0:03  note: Start with the tier-1 diff of MakeMilleFiles.cc
    0:09  git show 19d99f2 -- offline/packages/TrackerMillepedeAlignment
    0:15  Read offline/.../MakeMilleFiles.cc:590-620
    0:21  refused: Permission to use Bash has been denied ...
    0:51  ... still thinking (30 s)
    1:52  done: 14 tool calls, 1m52s, 61k in / 7k out tokens

Progress goes to the terminal. If STDIAG_STREAM_LOG is set, every raw
stream event is also appended to that file (for eval transcripts). Set
PROGRESS = False (review/triage --quiet) to silence it. Standard library
only.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

PROGRESS = True
HEARTBEAT_SECONDS = 30.0
NOTE_CHARS = 100
COMMAND_CHARS = 110


def progress(line: str) -> None:
    if PROGRESS:
        print(line, file=sys.stderr, flush=True)


def clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def short(text: str, limit: int) -> str:
    line = next((part.strip() for part in str(text).splitlines()
                 if part.strip()), "")
    return line if len(line) <= limit else line[:limit - 3] + "..."


def relative(path: str, cwd: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(cwd).resolve()))
    except (ValueError, OSError):
        return str(path)


def describe_tool(name: str, data: dict, cwd: Path) -> str:
    """One line for a tool call: the command, file or pattern it uses."""
    if name == "Bash":
        return short(data.get("command", ""), COMMAND_CHARS)
    if name == "Read":
        text = f"Read {relative(data.get('file_path', ''), cwd)}"
        offset, limit = data.get("offset"), data.get("limit")
        if offset and limit:
            text += f":{offset}-{int(offset) + int(limit) - 1}"
        elif offset:
            text += f":{offset}-"
        return text
    if name == "Grep":
        where = data.get("path") or data.get("glob") or "."
        return short(f"Grep {data.get('pattern', '')!r} in "
                     f"{relative(where, cwd)}", COMMAND_CHARS)
    if name == "Glob":
        return f"Glob {data.get('pattern', '')}"
    return name


def tokens(count: float) -> str:
    return f"{count / 1000:.0f}k" if count >= 1000 else f"{count:.0f}"


def done_line(event: dict, tool_calls: int, elapsed: float) -> str:
    usage = event.get("usage") or {}
    read = sum(usage.get(key) or 0 for key in (
        "input_tokens", "cache_read_input_tokens",
        "cache_creation_input_tokens"))
    seconds = (event.get("duration_ms") or elapsed * 1000) / 1000
    minutes, rest = divmod(int(seconds), 60)
    duration = f"{minutes}m{rest:02d}s" if minutes else f"{rest}s"
    return (f"  {clock(elapsed)}  done: {tool_calls} tool call"
            f"{'' if tool_calls == 1 else 's'}, {duration}, {tokens(read)} in"
            f" / {tokens(usage.get('output_tokens') or 0)} out tokens")


def handle(event: dict, cwd: Path, elapsed: float, counts: dict) -> None:
    """Print the progress lines for one stream event."""
    message = event.get("message") or {}
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        return
    for block in content:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if event.get("type") == "assistant" and kind == "text":
            note = short(block.get("text", ""), NOTE_CHARS)
            if note and not note.startswith("```"):
                progress(f"  {clock(elapsed)}  note: {note}")
        elif event.get("type") == "assistant" and kind == "tool_use":
            counts["tool_calls"] += 1
            progress(f"  {clock(elapsed)}  "
                     + describe_tool(block.get("name", "?"),
                                     block.get("input") or {}, cwd))
        elif kind == "tool_result" and block.get("is_error"):
            result = block.get("content")
            if isinstance(result, list):
                result = " ".join(str(part.get("text", "")) for part in result
                                  if isinstance(part, dict))
            progress(f"  {clock(elapsed)}  refused: "
                     + short(result or "", NOTE_CHARS))


def stream_claude(command: list[str], request: str, cwd: Path, who: str,
                  env: dict[str, str] | None = None,
                  timeout: float = 3600) -> dict:
    """Run the CLI, print progress, and return its final `result` event
    (plus "tool_calls"). Exits with an error message like run_claude."""
    try:
        process = subprocess.Popen(command, cwd=cwd, env=env, text=True,
                                   stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, bufsize=1)
    except OSError as error:
        sys.exit(f"ERROR: could not start the Claude Code CLI for the {who}: "
                 f"{error}")
    lines: queue.Queue = queue.Queue()
    errors: list[str] = []

    def write_request() -> None:
        try:
            process.stdin.write(request)
            process.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    def read_stdout() -> None:
        log_path = os.environ.get("STDIAG_STREAM_LOG")
        log = open(log_path, "a", encoding="utf-8") if log_path else None
        try:
            for line in process.stdout:
                if log:
                    log.write(line)
                    log.flush()
                lines.put(line)
        finally:
            if log:
                log.close()
            lines.put(None)

    def read_stderr() -> None:
        errors.append(process.stderr.read())

    threads = [threading.Thread(target=target, daemon=True)
               for target in (write_request, read_stdout, read_stderr)]
    for thread in threads:
        thread.start()

    start = last = time.monotonic()
    counts = {"tool_calls": 0}
    final = None
    while True:
        try:
            line = lines.get(timeout=HEARTBEAT_SECONDS)
        except queue.Empty:
            now = time.monotonic()
            if now - start > timeout:
                process.kill()
                sys.exit(f"ERROR: the {who} did not finish within "
                         f"{timeout / 60:.0f} minutes.")
            progress(f"  {clock(now - start)}  ... still thinking "
                     f"({now - last:.0f} s)")
            continue
        if line is None:
            break
        last = time.monotonic()
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "result":
            final = event
        else:
            handle(event, cwd, last - start, counts)
        if time.monotonic() - start > timeout:
            process.kill()
            sys.exit(f"ERROR: the {who} did not finish within "
                     f"{timeout / 60:.0f} minutes.")

    returncode = process.wait()
    for thread in threads[1:]:
        thread.join(timeout=5)
    stderr = "".join(errors).strip()
    text = str((final or {}).get("result", "")).strip()
    if returncode != 0 or final is None or final.get("is_error") or not text:
        reason = (stderr or (final or {}).get("subtype")
                  or "no result in the output")
        sys.exit(f"ERROR: the Claude Code CLI failed for the {who} "
                 f"(exit {returncode}): {reason}")
    progress(done_line(final, counts["tool_calls"], time.monotonic() - start))
    return final | {"tool_calls": counts["tool_calls"]}


def run_claude_stream(command: list[str], request: str, cwd: Path, who: str,
                      env: dict[str, str] | None = None,
                      header: str | None = None,
                      timeout: float = 3600) -> tuple[str, dict]:
    """(text, usage) of one streamed turn; usage has the keys of
    coresoftware_expert.run_claude_json plus tool_calls."""
    if header:
        progress(header)
    event = stream_claude(command, request, cwd, who, env, timeout)
    usage = {"models": sorted(event.get("modelUsage") or {}),
             "usage": event.get("usage") or {},
             "duration_ms": event.get("duration_ms"),
             "num_turns": event.get("num_turns"),
             "subtype": event.get("subtype"),
             "tool_calls": event["tool_calls"]}
    return str(event["result"]).strip(), usage


def quiet_from_environment() -> None:
    """STDIAG_QUIET=1 silences progress (for scripts and CI)."""
    global PROGRESS
    if os.environ.get("STDIAG_QUIET", "") not in ("", "0"):
        PROGRESS = False


quiet_from_environment()
