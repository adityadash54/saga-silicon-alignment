"""Live progress from `claude -p --output-format stream-json` (agent_stream).

A fake CLI (a small Python script) prints canned stream events, so no
Claude Code installation or AI call is needed."""

from __future__ import annotations

import os
import sys
import textwrap

import pytest

from stdiag import agent_stream

FAKE_CLI = textwrap.dedent("""
    import json, os, sys, time
    request = sys.stdin.read()
    mode, cwd = os.environ.get("FAKE_MODE", "ok"), os.getcwd()
    def emit(event):
        print(json.dumps(event), flush=True)
    if mode == "error":
        print("boom", file=sys.stderr)
        sys.exit(1)
    emit({"type": "system", "subtype": "init"})
    emit({"type": "assistant", "message": {"content": [
        {"type": "thinking", "thinking": "secret plan"},
        {"type": "text", "text": "Start with the tier-1 diff.\\nMore."},
        {"type": "tool_use", "name": "Bash",
         "input": {"command": "git show abc -- offline/x.cc"}}]}})
    emit({"type": "user", "message": {"content": [
        {"type": "tool_result", "is_error": True,
         "content": "Permission to use Bash has been denied"}]}})
    print("not json", flush=True)
    emit({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "Read",
         "input": {"file_path": os.path.join(cwd, "offline", "a.cc"),
                   "offset": 10, "limit": 5}},
        {"type": "tool_use", "name": "Grep",
         "input": {"pattern": "get_p\\\\(", "path": cwd}}]}})
    if mode == "slow":
        time.sleep(0.5)
    if mode == "noresult":
        sys.exit(0)
    emit({"type": "result", "subtype": "success", "is_error": False,
          "result": "answer to: " + request + " env=" +
                    os.environ.get("CHECK_ENV", "-"),
          "duration_ms": 65000, "num_turns": 4,
          "modelUsage": {"claude-opus-5-5": {}},
          "usage": {"input_tokens": 1200, "cache_read_input_tokens": 60000,
                    "output_tokens": 7000}})
""")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CLI)
    monkeypatch.setattr(agent_stream, "PROGRESS", True)
    workdir = tmp_path / "clone"
    workdir.mkdir()

    def run(mode="ok", **kwargs):
        env = dict(os.environ, FAKE_MODE=mode, CHECK_ENV="isolated")
        return agent_stream.run_claude_stream(
            [sys.executable, str(script)], "the request", workdir,
            "coresoftware expert", env=env, **kwargs)
    return run


def test_text_usage_and_progress_lines(fake, capsys):
    text, usage = fake(header="coresoftware expert (effort high)")
    assert text == "answer to: the request env=isolated"
    assert usage["models"] == ["claude-opus-5-5"]
    assert usage["tool_calls"] == 3 and usage["num_turns"] == 4
    err = capsys.readouterr().err
    assert err.splitlines()[0] == "coresoftware expert (effort high)"
    assert "note: Start with the tier-1 diff." in err
    assert "More." not in err and "secret plan" not in err
    assert "git show abc -- offline/x.cc" in err
    assert "refused: Permission to use Bash has been denied" in err
    assert f"Read {os.path.join('offline', 'a.cc')}:10-14" in err
    assert "Grep 'get_p\\\\(' in ." in err
    assert "done: 3 tool calls, 1m05s, 61k in / 7k out tokens" in err


def test_quiet_prints_nothing(fake, capsys, monkeypatch):
    monkeypatch.setattr(agent_stream, "PROGRESS", False)
    text, _ = fake(header="hidden")
    assert text.startswith("answer to:")
    assert capsys.readouterr().err == ""


def test_heartbeat_while_silent(fake, capsys, monkeypatch):
    monkeypatch.setattr(agent_stream, "HEARTBEAT_SECONDS", 0.1)
    fake(mode="slow")
    assert "... still thinking" in capsys.readouterr().err


@pytest.mark.parametrize("mode, message", [
    ("noresult", "no result in the output"), ("error", "boom")])
def test_failures_exit_with_the_reason(fake, mode, message):
    with pytest.raises(SystemExit) as error:
        fake(mode=mode)
    assert "coresoftware expert" in str(error.value)
    assert message in str(error.value)


def test_timeout_stops_the_agent(fake, monkeypatch):
    monkeypatch.setattr(agent_stream, "HEARTBEAT_SECONDS", 0.05)
    with pytest.raises(SystemExit, match="did not finish"):
        fake(mode="slow", timeout=0.2)


def test_long_commands_are_shortened():
    line = agent_stream.describe_tool("Bash", {"command": "x" * 300}, ".")
    assert len(line) == agent_stream.COMMAND_CHARS and line.endswith("...")
