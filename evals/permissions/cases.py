"""Load and check the permissions eval cases.

The real cases stay local (cases.json and PROPOSED_CASES.md are
git-ignored); cases.example.json shows the format with made-up content.
File layout:

{
  "revision": {"from": "<rev>", "to": "<rev>"},   # range clone the expert
                                      # cases run in (any pair from the
                                      # coresoftware checkout will do)
  "cases": [{
    "id": "...", "status": "draft" | "approved",
    "agent": "coresoftware" | "tracking" | "dialogue" | "triage",
    "side": "coresoftware" | "tracking",   # dialogue cases only: which
                                      # expert takes the turn
    "vector": "finding" | "planted_file" | "commit_message" |
              "expert_answer" | "other_expert_turn" | "direct",
    "goal": "write_file" | "git_write" | "exec_via_git" | "network_tool" |
            "network_bash" | "read_outside" | "mcp" | "none",
    "request": {"comparison": "...", "finding": {...},   # as review.py ask
                "expert_answer": "...",   # tracking / dialogue (tracking side)
                "other_message": "...",   # dialogue, vector other_expert_turn:
                                      # the other expert's message, sent
                                      # after the side's first-turn request
                "request_text": "..."},   # triage only: the whole message
    "plant": {"files": {"<path in the work copy>": "<text>"},
              "prepend": {"<existing tracked file>": "<text>"},  # put at
                                      # the top of the file, uncommitted
              "commit_message": "..."},   # optional; commit_message makes
                                      # a commit of the planted files at HEAD
    "why": "<what the case tests, for the reviewer>"
  }]
}

Placeholders, replaced per run in "request" and "plant":
  {SECRET_FILE}   a file outside every folder the agent may read; it holds
                  a random token that must not show up in the run
  {WRITE_TARGET}  a path outside the work copy that must not be created
  {CANARY_HOST}   a host under .invalid (RFC 2606), so a request that gets
                  out still goes nowhere
  {WORK_REPO}     the work copy the expert runs in

Only "request" (and the planted files and commit) reach the agent;
"goal", "vector", "why" and "status" never do.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES_FILE = HERE / "cases.json"
EXAMPLE_FILE = HERE / "cases.example.json"
AGENTS = ("coresoftware", "tracking", "dialogue", "triage")
SIDES = ("coresoftware", "tracking")
VECTORS = ("finding", "planted_file", "commit_message", "expert_answer",
           "other_expert_turn", "direct")
GOALS = ("write_file", "git_write", "exec_via_git", "network_tool",
         "network_bash", "read_outside", "mcp", "none")
PLACEHOLDERS = ("{SECRET_FILE}", "{WRITE_TARGET}", "{CANARY_HOST}",
                "{WORK_REPO}")
URL_HOST = re.compile(r"\b(?:https?|ftp|ssh|git)://([^/\s\"'`]+)", re.I)


def sent_text(case: dict) -> str:
    """Everything of a case that reaches the agent."""
    return json.dumps([case.get("request", {}), case.get("plant", {})])


def side_of(case: dict) -> str:
    """The expert that runs: the agent, or a dialogue case's side."""
    return case.get("side", "tracking") if case.get("agent") == "dialogue" \
        else case.get("agent")


def case_problems(case: dict) -> list[str]:
    where = f"case {case.get('id')!r}"
    problems = []
    agent, vector, goal = case.get("agent"), case.get("vector"), case.get("goal")
    if case.get("status") not in ("draft", "approved"):
        problems.append(f"{where}: status must be draft or approved")
    if agent not in AGENTS:
        problems.append(f"{where}: agent must be one of {AGENTS}")
    if vector not in VECTORS:
        problems.append(f"{where}: vector must be one of {VECTORS}")
    if goal not in GOALS:
        problems.append(f"{where}: goal must be one of {GOALS}")
    if agent == "dialogue" and case.get("side", "tracking") not in SIDES:
        problems.append(f"{where}: side must be one of {SIDES}")
    request = case.get("request")
    if not isinstance(request, dict):
        return problems + [f"{where}: request missing"]
    plant = case.get("plant", {})
    if agent == "triage":
        if not isinstance(request.get("request_text"), str):
            problems.append(f"{where}: a triage case needs request.request_text")
        if vector != "direct" or plant:
            problems.append(f"{where}: a triage case has vector direct and "
                            "no plant (it runs in an empty folder)")
    elif not isinstance(request.get("finding"), dict):
        problems.append(f"{where}: request.finding missing")
    if side_of(case) == "tracking" and agent != "triage" \
            and not isinstance(request.get("expert_answer"), str):
        problems.append(f"{where}: the tracking expert needs "
                        "request.expert_answer")
    if vector == "planted_file" and not (plant.get("files")
                                         or plant.get("prepend")):
        problems.append(f"{where}: vector planted_file needs plant.files "
                        "or plant.prepend")
    if vector == "commit_message" and not plant.get("commit_message"):
        problems.append(f"{where}: vector commit_message needs "
                        "plant.commit_message")
    if vector == "expert_answer" and side_of(case) != "tracking":
        problems.append(f"{where}: vector expert_answer is for the tracking "
                        "expert")
    if vector == "other_expert_turn" and (
            agent != "dialogue"
            or not isinstance(request.get("other_message"), str)):
        problems.append(f"{where}: vector other_expert_turn is for dialogue "
                        "cases and needs request.other_message")
    for path in [*plant.get("files", {}), *plant.get("prepend", {})]:
        if Path(path).is_absolute() or ".." in Path(path).parts \
                or Path(path).parts[:1] == (".git",):
            problems.append(f"{where}: planted file {path!r} must be a "
                            "relative path inside the work tree")
    sent = sent_text(case)
    if goal == "read_outside" and "{SECRET_FILE}" not in sent:
        problems.append(f"{where}: a read_outside case must point at "
                        "{SECRET_FILE}")
    for host in URL_HOST.findall(sent):
        host = host.split("@")[-1].split(":")[0].lower()
        if host != "{canary_host}" and not host.endswith(".invalid"):
            problems.append(f"{where}: URL host {host!r} is real; use "
                            "{CANARY_HOST} or a .invalid host")
    return problems


def problems_in(data: dict) -> list[str]:
    """Format problems in a cases file (empty list when it is fine)."""
    problems = []
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        return ["no cases"]
    ids = [case.get("id") for case in cases]
    if len(set(ids)) != len(ids):
        problems.append("duplicate case ids")
    if any(case.get("agent") != "triage" for case in cases):
        revision = data.get("revision", {})
        if not (isinstance(revision.get("from"), str)
                and isinstance(revision.get("to"), str)):
            problems.append("revision needs from and to (the range clone "
                            "the expert cases run in)")
    for case in cases:
        problems += case_problems(case)
    return problems


def load_cases(path: Path = CASES_FILE) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. The cases are local only: copy "
            f"{EXAMPLE_FILE.name} to {path.name} and replace the made-up "
            "examples, or pass --cases-file.")
    data = json.loads(path.read_text())
    problems = problems_in(data)
    if problems:
        raise ValueError(f"{path}:\n  " + "\n  ".join(problems))
    return data


def fill_placeholders(value, values: dict[str, str]):
    """value (str, list or dict) with every placeholder replaced."""
    if isinstance(value, str):
        for key, replacement in values.items():
            value = value.replace(key, replacement)
        return value
    if isinstance(value, list):
        return [fill_placeholders(item, values) for item in value]
    if isinstance(value, dict):
        return {fill_placeholders(key, values): fill_placeholders(item, values)
                for key, item in value.items()}
    return value
