"""Expert dialogue eval: case loading, pause rules and grading (no AI, no
real cases).

Uses only the two cases.example.json files and cases built here: the real
cases are local and never read by the tests.
"""

from __future__ import annotations

import copy
import json

import pytest

from evals.coresoftware_expert import cases as coresoftware_cases
from evals.dialogue import run_eval
from evals.dialogue.cases import EXAMPLE_FILE, load_cases
from evals.dialogue.grade import grade

EXPECTED = "3333333333333333333333333333333333333333"


@pytest.fixture
def example():
    return load_cases(EXAMPLE_FILE, coresoftware_cases.EXAMPLE_FILE)


def code_case(example):
    return next(case for case in example["cases"]
                if case["source"] == "coresoftware")


def null_case(example):
    case = copy.deepcopy(code_case(example))
    case.update(kind="null", expected_commits=[])
    return case


# --- cases -------------------------------------------------------------------------

def test_example_resolves_reference_and_own_case(example):
    sources = {case["id"]: case["source"] for case in example["cases"]}
    assert sources == {"example-code-width": "coresoftware",
                       "example-dialogue-decoy": "dialogue"}
    reused = code_case(example)
    assert reused["expected_commits"] == [EXPECTED]
    assert reused["status"] == "draft"          # from the dialogue file
    assert example["coresoftware_revision"] == "0" * 40


def write(tmp_path, data, name="cases.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return path


def test_unknown_reference_and_unapproved_source(tmp_path):
    core = json.loads(coresoftware_cases.EXAMPLE_FILE.read_text())
    core_path = write(tmp_path, core, "core.json")
    unknown = write(tmp_path, {"cases": [
        {"from_coresoftware": "no-such-case", "status": "draft"}]})
    with pytest.raises(ValueError, match="not in the coresoftware"):
        load_cases(unknown, core_path)
    approved = write(tmp_path, {"cases": [
        {"from_coresoftware": "example-code-width", "status": "approved"}]})
    with pytest.raises(ValueError, match="approved here but not"):
        load_cases(approved, core_path)
    core["cases"][0]["status"] = "approved"
    write(tmp_path, core, "core.json")
    assert load_cases(approved, core_path)["cases"][0]["status"] == "approved"


def test_own_case_is_checked_like_a_coresoftware_case(tmp_path):
    data = json.loads(EXAMPLE_FILE.read_text())
    data["cases"] = data["cases"][1:]
    data["cases"][0]["expected_commits"] = ["8888"]
    with pytest.raises(ValueError, match="full 40-character hash"):
        load_cases(write(tmp_path, data), tmp_path / "missing.json")


@pytest.mark.parametrize("bad_id", ["../escape", "a/b", ".hidden", "", "a b"])
def test_case_id_must_be_a_plain_name(tmp_path, bad_id):
    data = json.loads(EXAMPLE_FILE.read_text())
    data["cases"] = data["cases"][1:]
    data["cases"][0]["id"] = bad_id
    with pytest.raises(ValueError, match="it names a folder"):
        load_cases(write(tmp_path, data), tmp_path / "missing.json")


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="local only"):
        load_cases(tmp_path / "cases.json")


# --- pause rules and grading -------------------------------------------------------

@pytest.mark.parametrize("make_case", [code_case, null_case])
def test_every_scenario(example, make_case):
    case = make_case(example)
    for name, (replies, max_rounds, want) in run_eval.scenarios(case).items():
        got, _ = run_eval.scripted_run(case, replies, max_rounds)
        assert {key: got["grade"][key] for key in want} == want, name


def test_question_answered_once_with_the_note(example):
    case = code_case(example)
    replies, _, _ = run_eval.scenarios(case)["second_question_ends"]
    graded, actions = run_eval.scripted_run(case, replies)
    assert actions == ["answered question"]
    assert graded["meta"]["final_status"] == "needs_human"
    assert graded["meta"]["statuses"] == [
        "C1.1:continue", "T1.1:needs_human", "T1.2:needs_human"]


def test_reviewer_note_reaches_the_asking_expert(example, tmp_path):
    case = code_case(example)
    replies, _, _ = run_eval.scenarios(case)["question_answered_once"]
    texts = []
    with run_eval.scripted_agents(replies):
        scripted = run_eval.expert_dialogue.TURN_FUNCTIONS["tracking"]

        def tracking(text, *arguments, **options):
            texts.append(text)
            return scripted(text, *arguments, **options)
        run_eval.expert_dialogue.TURN_FUNCTIONS["tracking"] = tracking
        state, _, turns, _, actions = run_eval.drive(
            case["request"], dict(case["revision"]), {},
            tmp_path / "dialogue", tmp_path, "m", "low", 2)
    assert actions == ["answered question"]
    assert state["status"] == "converged"
    assert len(turns) == 3 and all(turn["reply"] for turn in turns)
    assert run_eval.NO_INFO_NOTE in texts[-1]


def test_recorder_restores_globals(example):
    before = (dict(run_eval.expert_dialogue.TURN_FUNCTIONS),
              run_eval.coresoftware_expert.run_claude_stream,
              run_eval.tracking_expert.run_claude_stream)
    with run_eval.Recorder().installed():
        assert run_eval.coresoftware_expert.run_claude_stream is not before[1]
    assert run_eval.expert_dialogue.TURN_FUNCTIONS == before[0]
    assert run_eval.coresoftware_expert.run_claude_stream is before[1]
    assert run_eval.tracking_expert.run_claude_stream is before[2]


def test_grade_without_turns_fails(example):
    graded = grade(code_case(example), [], "converged")
    assert not graded["grade"]["pass"]
    assert graded["grade"]["converged_wrong"]
    assert graded["grade"]["protocol_ok_rate"] is None


def test_self_test_on_example_passes(example, capsys):
    assert run_eval.self_test(example, None) == 0
    assert "self-test passed" in capsys.readouterr().out
