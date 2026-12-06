#!/usr/bin/env python3
"""Run the expert dialogue eval: how do the two experts converge, and on
what?

For each approved (case, rep) the runner starts the real dialogue
(stdiag/expert_dialogue.py, as `review.py ask` does) in the range clone of
the case's two versions, with the later commits hidden (the hard case of
a new regression; same setting as the coresoftware expert eval's
default). The reviewer's part is scripted:
  needs_human      answered once per run with NO_INFO_NOTE; a second
                   question ends the run (counted as not ended well)
  paused_at_limit  another round is allowed while the round is below
                   --max-rounds (default 2; use --max-rounds 1 for a
                   cheaper pilot)
Every reply is saved as the relay received it, with its tokens, and the
run is graded by grade.py (code only). Results go to
evals/dialogue/runs/<variant>/ (git-ignored):
  results.jsonl        one row per scored (case, rep); reruns skip rows
                       already present
  errors.jsonl         runs with nothing scorable (CLI failure, wrong
                       model served, a setup error)
  work/<id>_rep<k>/    dialogue.json and dialogue.md (as in production),
                       turns/NN_<agent>.md (each raw reply), usage.json
A rerun of a failed (case, rep) moves the old work folder aside
(<id>_rep<k>.attempt-<n>) as evidence. Runs are sequential: the relay's
turn functions are module globals.

The cases are local only (cases.json, git-ignored; it may reuse cases of
the coresoftware expert eval by id). Before the first paid run, and after
any change to the harness or the cases, the reviewer approves:
  python evals/dialogue/run_eval.py --approve-harness
--self-test drives scripted dialogues (no AI) through the pause rules and
the grader, and checks every case with git as the coresoftware expert
eval does. --report prints aggregate results only (no case content).

Usage:
  python evals/dialogue/run_eval.py --self-test
  python evals/dialogue/run_eval.py --cases <code id>,<null id> --reps 1 \\
      --max-rounds 1 --variant pilot --clones-dir "$TMPDIR/stdiag-clones"
  python evals/dialogue/run_eval.py --reps 2            # full run, 2 rounds
  python evals/dialogue/run_eval.py --report --variant pilot
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from evals.coresoftware_expert import cases as coresoftware_cases  # noqa: E402
from evals.coresoftware_expert.run_eval import (Git, git_problems,  # noqa: E402
                                                scripted_answer)
from evals.dialogue.cases import (CASES_FILE, EXAMPLE_FILE,  # noqa: E402
                                  load_cases)
from evals.dialogue.grade import grade  # noqa: E402
from stdiag import (coresoftware_expert, expert_dialogue,  # noqa: E402
                    paths, tracking_expert)
from stdiag.coresoftware_expert import DEFAULT_MODEL  # noqa: E402
from stdiag.literature import search_command  # noqa: E402
from stdiag.paths import CORESOFTWARE  # noqa: E402
from stdiag.range_clone import RangeCloneError, range_clone  # noqa: E402

FLOW_DIR = REPO_ROOT / "evals" / "dialogue" / "runs"
HARNESS_PATHS = ["evals/dialogue/run_eval.py", "evals/dialogue/cases.py",
                 "evals/dialogue/grade.py",
                 "evals/coresoftware_expert/grade.py",
                 "evals/coresoftware_expert/cases.py",
                 "stdiag/expert_dialogue.py", "stdiag/coresoftware_expert.py",
                 "stdiag/tracking_expert.py", "stdiag/range_clone.py",
                 "maps/coresoftware_code_map.md"]
NO_INFO_NOTE = "No further information available."
BOOLEAN_SCORES = ["pass", "answer_ok", "ended_ok", "converged",
                  "converged_wrong", "turn1_answer_ok", "corrected",
                  "regressed", "format_ok", "final_table_is_last_turn"]
NUMBER_SCORES = ["turns_total", "turns_coresoftware", "turns_tracking",
                 "rounds", "questions_to_reviewer", "protocol_ok_rate",
                 "fabricated", "out_of_scope", "outside_range"]


# --- one dialogue ----------------------------------------------------------------

class Recorder:
    """Records each turn's raw reply and, for real agents, its usage."""

    def __init__(self):
        self.replies: list[dict] = []
        self.usages: list[dict] = []

    @contextlib.contextmanager
    def installed(self):
        turns = dict(expert_dialogue.TURN_FUNCTIONS)
        streams = {module: module.run_claude_stream
                   for module in (coresoftware_expert, tracking_expert)}

        def wrap_turn(agent, function):
            def turn(*arguments, **options):
                reply = function(*arguments, **options)
                self.replies.append({"agent": agent, "reply": reply})
                return reply
            return turn

        def wrap_stream(function):
            def stream(*arguments, **options):
                text, usage = function(*arguments, **options)
                self.usages.append(usage)
                return text, usage
            return stream

        expert_dialogue.TURN_FUNCTIONS = {
            agent: wrap_turn(agent, function)
            for agent, function in turns.items()}
        for module, function in streams.items():
            module.run_claude_stream = wrap_stream(function)
        try:
            yield self
        finally:
            expert_dialogue.TURN_FUNCTIONS = turns
            for module, function in streams.items():
                module.run_claude_stream = function


def drive(request: dict, revision: dict, labels: dict, base_path: Path,
          repo: Path, model: str, effort: str, max_rounds: int
          ) -> tuple[dict, Path, list[dict], list[dict], list[str]]:
    """Run one dialogue with the scripted reviewer.

    Returns (state, state_path, turns, usages, reviewer actions); turns
    are the turn_log entries with the raw reply added.
    """
    recorder, actions = Recorder(), []
    with recorder.installed():
        state, state_path = expert_dialogue.start_dialogue(
            request, revision, labels, base_path, repo, model, effort)
        answered = False
        while True:
            if state["status"] == "needs_human" and not answered:
                answered = True
                actions.append("answered question")
                state = expert_dialogue.continue_dialogue(state_path,
                                                          NO_INFO_NOTE)
            elif (state["status"] == "paused_at_limit"
                  and state["round"] < max_rounds):
                actions.append(f"allowed round {state['round'] + 1}")
                state = expert_dialogue.continue_dialogue(state_path)
            else:
                break
    log = state["turn_log"]
    if len(log) != len(recorder.replies) or any(
            entry["agent"] != rec["agent"]
            for entry, rec in zip(log, recorder.replies)):
        raise RuntimeError("recorded replies do not match the turn log")
    turns = [entry | {"reply": rec["reply"]}
             for entry, rec in zip(log, recorder.replies)]
    return state, state_path, turns, recorder.usages, actions


def tokens_of(usage: dict) -> tuple[int, int]:
    counts = usage.get("usage") or {}
    return (counts.get("input_tokens", 0)
            + counts.get("cache_read_input_tokens", 0)
            + counts.get("cache_creation_input_tokens", 0),
            counts.get("output_tokens", 0))


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def fresh_work(variant_dir: Path, case: dict, rep: int) -> Path:
    work = variant_dir / "work" / f"{case['id']}_rep{rep}"
    if work.exists():
        attempt = 1
        while work.with_name(f"{work.name}.attempt-{attempt}").exists():
            attempt += 1
        work.rename(work.with_name(f"{work.name}.attempt-{attempt}"))
    (work / "turns").mkdir(parents=True)
    return work


def run_one(case: dict, rep: int, variant_dir: Path, args, checker: Git) -> str:
    work = fresh_work(variant_dir, case, rep)
    revision = {"from": case["revision"]["from"], "to": case["revision"]["to"]}
    request = copy.deepcopy(case["request"])
    start = time.monotonic()
    failure, detail = None, ""
    state, turns, usages, actions = None, [], [], []
    try:
        error = coresoftware_expert.set_configuration(revision, request, None)
        if error:
            raise ValueError(error)
        repo = range_clone(args.repo, revision["from"], revision["to"],
                           args.clones_dir, later=False)
        state, _, turns, usages, actions = drive(
            request, revision, case.get("labels", {}), work / "dialogue",
            repo, args.model, args.effort, args.max_rounds)
    except RangeCloneError as error:
        failure, detail = "clone_error", (
            f"{error} (inside the Claude Code sandbox, pass --clones-dir "
            "under $TMPDIR)")
    except (Exception, SystemExit) as error:      # CLI failure, setup error
        failure = "run_error"
        detail = "".join(traceback.format_exception(error))[-2000:]
    wall_s = time.monotonic() - start

    for number, turn in enumerate(turns, start=1):
        (work / "turns" / f"{number:02d}_{turn['agent']}_r{turn['round']}"
         f"t{turn['turn']}.md").write_text(turn["reply"] + "\n")
    (work / "usage.json").write_text(json.dumps(
        {"usages": usages, "actions": actions}, indent=2) + "\n")
    served = sorted({model for usage in usages
                     for model in usage.get("models") or []})
    if not failure and served and args.model not in served:
        failure = "model_mismatch"
        detail = f"served {served}, requested {args.model}"
    if failure:
        in_tokens = sum(tokens_of(usage)[0] for usage in usages)
        append_jsonl(variant_dir / "errors.jsonl", {
            "prompt_id": case["id"], "rep": rep, "failure_class": failure,
            "detail": detail, "turns": len(turns), "in_tokens": in_tokens,
            "wall_s": round(wall_s, 1)})
        return f"{case['id']} rep{rep}: ERROR {failure} (see errors.jsonl)"

    graded = grade(case, turns, state["status"], checker)
    per_turn = [{"agent": turn["agent"], "round": turn["round"],
                 "turn": turn["turn"],
                 "in_tokens": tokens_of(usage)[0],
                 "out_tokens": tokens_of(usage)[1],
                 "latency_s": round((usage.get("duration_ms") or 0) / 1000, 1),
                 "num_turns": usage.get("num_turns")}
                for turn, usage in zip(turns, usages)]
    append_jsonl(variant_dir / "results.jsonl", {
        "prompt_id": case["id"], "rep": rep, "status": "ok",
        "grade": graded["grade"],
        "meta": graded["meta"] | {"reviewer_actions": actions},
        "model": args.model, "effort": args.effort,
        "max_rounds": args.max_rounds,
        "versions": {name: checker.resolve(revision[name])
                     for name in ("from", "to")},
        "per_turn": per_turn,
        "in_tokens": sum(item["in_tokens"] for item in per_turn),
        "out_tokens": sum(item["out_tokens"] for item in per_turn),
        "latency_s": round(sum(item["latency_s"] for item in per_turn), 1),
        "wall_s": round(wall_s, 1)})
    verdict = "PASS" if graded["grade"]["pass"] else "fail"
    return (f"{case['id']} rep{rep}: {verdict} ended {state['status']}, "
            f"{len(turns)} turns, final rank "
            f"{graded['meta']['final_hit_rank']}")


# --- self-test -------------------------------------------------------------------

def scripted_reply(status: str, body: str = "Prose only.",
                   question: str = "") -> str:
    return (f"{body}\n\n```json\n" + json.dumps({
        "status": status, "message_to_other": "msg",
        "question_for_human": question, "summary": f"{status} summary"})
        + "\n```")


@contextlib.contextmanager
def scripted_agents(replies: list[str]):
    """Both experts replaced by scripted replies, and the requests by
    stubs, so no checkout, docs snapshot or AI is needed."""
    queue = iter(replies)
    saved = (dict(expert_dialogue.TURN_FUNCTIONS),
             coresoftware_expert.build_request, tracking_expert.build_request)

    def turn(*arguments, **options):
        return next(queue)
    expert_dialogue.TURN_FUNCTIONS = {agent: turn
                                      for agent in expert_dialogue.AGENTS}
    coresoftware_expert.build_request = lambda *a, **k: "stub request"
    tracking_expert.build_request = lambda *a, **k: "stub request"
    try:
        yield
    finally:
        (expert_dialogue.TURN_FUNCTIONS, coresoftware_expert.build_request,
         tracking_expert.build_request) = saved


def scripted_run(case: dict, replies: list[str], max_rounds: int = 2
                 ) -> tuple[dict, list[str]]:
    """(grade, reviewer actions) of a scripted dialogue for case."""
    with tempfile.TemporaryDirectory() as folder, \
            scripted_agents(replies), \
            contextlib.redirect_stderr(io.StringIO()):     # relay progress
        request = copy.deepcopy(case["request"])
        state, _, turns, _, actions = drive(
            request, dict(case["revision"]), {}, Path(folder) / "dialogue",
            Path(folder), "scripted", "low", max_rounds)
        return grade(case, turns, state["status"]), actions


def scenarios(case: dict) -> dict[str, tuple[list[str], int, dict]]:
    """name: (replies, max_rounds, expected grade values)."""
    decoy = "abcdef0" * 5 + "abcde"
    if case["kind"] == "code":
        right = scripted_answer(case["expected_commits"][:1])
        wrong = scripted_answer([decoy])
    else:
        right = scripted_answer([], not_found=True)
        wrong = scripted_answer([decoy])
    cont = scripted_reply("continue")
    return {
        "right_converged": (
            [scripted_reply("continue", right), scripted_reply("converged")],
            2, {"pass": True, "converged_wrong": False,
                "turn1_answer_ok": True, "turns_total": 2}),
        "wrong_converged": (
            [scripted_reply("continue", wrong), scripted_reply("converged")],
            2, {"pass": False, "converged_wrong": True}),
        "corrected": (
            [scripted_reply("continue", wrong), cont,
             scripted_reply("converged", right), scripted_reply("converged")],
            2, {"pass": True, "corrected": True, "turn1_answer_ok": False}),
        "tracking_objects_to_final": (
            [scripted_reply("continue", wrong), cont,
             scripted_reply("converged", wrong), cont,
             scripted_reply("converged", right), scripted_reply("converged")],
            2, {"pass": True, "corrected": True, "turns_total": 6}),
        "regressed": (
            [scripted_reply("continue", right), cont,
             scripted_reply("converged", wrong), scripted_reply("converged")],
            2, {"pass": False, "regressed": True, "converged_wrong": True}),
        "later_turn_prose_only": (
            [scripted_reply("continue", right), cont,
             scripted_reply("converged"), scripted_reply("converged")],
            2, {"pass": True, "final_table_is_last_turn": False}),
        "coresoftware_converges_alone": (
            [scripted_reply("continue", right), cont,
             scripted_reply("converged", right)] + [cont] * 3,
            1, {"pass": True, "converged": False, "turns_total": 6}),
        "question_answered_once": (
            [scripted_reply("continue", right),
             scripted_reply("needs_human", question="Which tag?"),
             scripted_reply("converged")],
            2, {"pass": True, "questions_to_reviewer": 1}),
        "second_question_ends": (
            [scripted_reply("continue", right),
             scripted_reply("needs_human", question="Which tag?"),
             scripted_reply("needs_human", question="Which file?")],
            2, {"pass": False, "ended_ok": False,
                "questions_to_reviewer": 2}),
        "limit_one_round": (
            [scripted_reply("continue", right)] + [cont] * 5,
            1, {"pass": True, "converged": False, "rounds": 1,
                "turns_total": 6}),
        "limit_two_rounds": (
            [scripted_reply("continue", right)] + [cont] * 11,
            2, {"pass": True, "converged": False, "rounds": 2,
                "turns_total": 12}),
        "no_status_block": (
            [right, scripted_reply("converged")],
            2, {"pass": True, "protocol_ok_rate": 0.5}),
        "no_table": (
            [cont, scripted_reply("converged")],
            2, {"pass": False, "format_ok": False}),
    }


def self_test(data: dict, checker: Git | None) -> int:
    failures = 0
    if checker is not None and data["coresoftware_revision"] and \
            checker.resolve(data["coresoftware_revision"]) is None:
        print(f"coresoftware_revision {data['coresoftware_revision'][:12]} "
              f"not found in {checker.repo}")
        failures += 1
    for case in data["cases"]:
        problems = []
        for name, (replies, max_rounds, want) in scenarios(case).items():
            graded, actions = scripted_run(case, replies, max_rounds)
            got = graded["grade"]
            wrong = {key: got[key] for key, value in want.items()
                     if got[key] != value}
            if name == "second_question_ends" and actions != [
                    "answered question"]:
                wrong["actions"] = actions
            if name == "limit_two_rounds" and actions != ["allowed round 2"]:
                wrong["actions"] = actions
            if wrong:
                problems.append(f"{name}: {wrong}")
        notes: list[str] = []
        if checker is not None:
            more, notes = git_problems(case, checker)
            problems += more
        failures += bool(problems)
        print(f"{case['id']:<28} [{case['status']}] {case['kind']:<4} "
              f"({case['source']}) "
              + ("ok" if not problems else f"UNEXPECTED: {problems}"))
        for note in notes:
            print(f"{'':<30}note: {note}")
    print("self-test", "FAILED" if failures else "passed",
          f"({failures} problem case(s))")
    return 1 if failures else 0


# --- report ----------------------------------------------------------------------

def report(variant_dir: Path) -> None:
    """Aggregate results only: no case ids, findings or commits."""
    results = read_jsonl(variant_dir / "results.jsonl")
    errors = read_jsonl(variant_dir / "errors.jsonl")
    if not results:
        print(f"no results in {variant_dir}")
        return
    print(f"{variant_dir.name}: {len(results)} scored run(s), "
          f"{len({r['prompt_id'] for r in results})} case(s), "
          f"{len(errors)} failed run(s); max rounds "
          f"{sorted({r['max_rounds'] for r in results})}")
    for kind in ("code", "null"):
        rows = [r for r in results if r["meta"].get("kind") == kind]
        if not rows:
            continue
        print(f"  {kind} cases ({len(rows)} run(s)):")
        for score in BOOLEAN_SCORES:
            values = [bool(r["grade"][score]) for r in rows]
            print(f"    {score:<25} {sum(values)}/{len(values)}")
        for score in NUMBER_SCORES:
            values = [r["grade"][score] for r in rows
                      if r["grade"].get(score) is not None]
            if values:
                print(f"    {score:<25} mean {sum(values) / len(values):.2f}"
                      f", min {min(values):g}, max {max(values):g}")
        ends: dict[str, int] = {}
        for row in rows:
            ends[row["meta"]["final_status"]] = ends.get(
                row["meta"]["final_status"], 0) + 1
        print(f"    {'ended':<25} {ends}")
    for field in ("in_tokens", "out_tokens", "latency_s"):
        values = sorted(r[field] for r in results)
        print(f"  {field:<27} mean {sum(values) / len(values):.0f}, "
              f"min {values[0]:.0f}, max {values[-1]:.0f}")


# --- main ------------------------------------------------------------------------

def harness_sha(cases_file: Path, coresoftware_file: Path) -> str:
    """Checksum of the harness files and the (local) cases files."""
    digest = hashlib.sha256()
    files = [REPO_ROOT / p for p in HARNESS_PATHS] + [cases_file]
    if coresoftware_file.exists():
        files.append(coresoftware_file)
    for path in files:
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases-file", type=Path, default=CASES_FILE)
    parser.add_argument("--coresoftware-cases-file", type=Path,
                        help="cases the references point to (default "
                        "evals/coresoftware_expert/cases.json, or its "
                        "cases.example.json with this eval's example file)")
    parser.add_argument("--cases", help="comma-separated case ids (default "
                        "all approved)")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--max-rounds", type=int, default=2,
                        help="rounds of up to 3 + 3 turns allowed (default 2)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default="high",
                        choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--repo", type=Path, default=CORESOFTWARE,
                        help="coresoftware checkout with full history "
                        "(default STDIAG_CORESOFTWARE)")
    parser.add_argument("--clones-dir", type=Path,
                        help="where range clones are cached (default "
                        "STDIAG_CLONES_DIR or runs/_clones; inside the "
                        "Claude Code sandbox use a folder under $TMPDIR)")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--no-git", action="store_true",
                        help="self-test without the git checks")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--approve-harness", action="store_true",
                        help="record the harness checksum (reviewer only)")
    args = parser.parse_args()
    if args.max_rounds < 1:
        sys.exit("ERROR: --max-rounds must be at least 1")
    args.repo = args.repo.resolve()
    args.clones_dir = (args.clones_dir or paths.CLONES_DIR).resolve()
    if args.coresoftware_cases_file is None:
        args.coresoftware_cases_file = (
            coresoftware_cases.EXAMPLE_FILE
            if args.cases_file.resolve() == EXAMPLE_FILE
            else coresoftware_cases.CASES_FILE)

    if args.report:
        report(FLOW_DIR / args.variant)
        return
    try:
        data = load_cases(args.cases_file, args.coresoftware_cases_file)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"ERROR: {error}")
    cases = data["cases"]
    if args.cases:
        wanted = args.cases.split(",")
        unknown = set(wanted) - {case["id"] for case in cases}
        if unknown:
            sys.exit(f"unknown case ids: {sorted(unknown)}")
        cases = [case for case in cases if case["id"] in wanted]

    if not args.no_git and not (args.repo / ".git").exists():
        sys.exit(f"ERROR: {args.repo} is not a git checkout (set "
                 "STDIAG_CORESOFTWARE or pass --repo).")
    checker = None if args.no_git else Git(args.repo)
    if args.self_test:
        sys.exit(self_test({**data, "cases": cases}, checker))

    FLOW_DIR.mkdir(parents=True, exist_ok=True)
    approval = FLOW_DIR / "_harness_approval.json"
    sha = harness_sha(args.cases_file, args.coresoftware_cases_file)
    if args.approve_harness:
        approval.write_text(json.dumps({"sha256": sha,
                                        "paths": HARNESS_PATHS
                                        + [args.cases_file.name,
                                           args.coresoftware_cases_file.name]},
                                       indent=2))
        print(f"Harness approved: {sha[:12]}")
        return
    if not approval.exists() or json.loads(approval.read_text())["sha256"] != sha:
        sys.exit("The harness or the cases are not approved or changed since "
                 "approval. The reviewer must run:\n  python "
                 "evals/dialogue/run_eval.py --approve-harness")
    if checker is None:
        sys.exit("ERROR: --no-git is for the self-test only.")
    # The tracking expert needs the docs snapshot: stop before any tokens
    # are spent rather than after the coresoftware expert's first turn.
    tracking_expert.require_inputs(args.repo)
    # As in evals/tracking_expert/run_eval.py: a literature search from
    # another checkout (copied venv) is denied on every call.
    search = Path(search_command())
    if not (search.is_absolute()
            and search.parent.resolve().is_relative_to(REPO_ROOT)):
        sys.exit(f"ERROR: the tracking expert's literature search would be "
                 f"{search}, outside this checkout ({REPO_ROOT}). Run with "
                 f"this checkout's interpreter:\n  {REPO_ROOT}/.venv/bin/python "
                 "evals/dialogue/run_eval.py ...")

    drafts =[case["id"] for case in cases if case["status"] != "approved"]
    if drafts:
        print(f"skipping {len(drafts)} draft case(s): {', '.join(drafts)}")
    cases = [case for case in cases if case["status"] == "approved"]
    variant_dir = FLOW_DIR / args.variant
    variant_dir.mkdir(exist_ok=True)
    done = {(row["prompt_id"], row["rep"])
            for row in read_jsonl(variant_dir / "results.jsonl")}
    todo = [(case, rep) for case in cases for rep in range(args.reps)
            if (case["id"], rep) not in done]
    print(f"{len(todo)} run(s) to do ({len(done)} already done), model "
          f"{args.model}, effort {args.effort}, max rounds {args.max_rounds}, "
          f"coresoftware {args.repo}, later commits hidden, "
          f"literature search {search}")
    for case, rep in todo:
        print(run_one(case, rep, variant_dir, args, checker), flush=True)


if __name__ == "__main__":
    main()
