"""review.py and the expert dialogue with scripted agents (no AI calls)."""

from __future__ import annotations

import contextlib
import io
import json
import sys

import pytest

from stdiag import expert_dialogue, review


def reply(status, message="msg", question="", body="Body."):
    return (f"{body}\n\n```json\n" + json.dumps({
        "status": status, "message_to_other": message,
        "question_for_human": question, "summary": f"{status} summary"})
        + "\n```")


@pytest.fixture()
def scripted(monkeypatch):
    """Replace both experts with scripted replies; records every call."""
    calls = []

    def install(replies):
        queue = iter(replies)

        def make(agent):
            def turn(text, session_id, resume, repo, model, effort,
                     **options):
                calls.append({"agent": agent, "text": text,
                              "session": session_id, "resume": resume,
                              "options": options})
                return next(queue)
            return turn
        monkeypatch.setattr(expert_dialogue, "TURN_FUNCTIONS",
                            {agent: make(agent) for agent in expert_dialogue.AGENTS})
        return calls
    return install


def cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["review", "--reviewer", "tester", *argv])
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            review.main()
    except SystemExit as error:
        output.write(f"[exit] {error}")
    return output.getvalue()


def latest_state(findings_file):
    events = json.loads(findings_file.with_name(
        "review_Iter0_vs_Iter1.json").read_text())
    dialogue = [event for event in events if event["type"] == "dialogue"][-1]
    return json.loads(findings_file.with_name(dialogue["state_file"]).read_text())


def turns(state):
    return [f"{entry['agent'][0].upper()}{entry['turn']}:{entry['status']}"
            for entry in state["turn_log"]]


def ask(monkeypatch, findings_file, finding, repo, commits):
    return cli(monkeypatch, "ask", str(findings_file), finding, "--repo",
               str(repo), "--from", commits[0], "--to", commits[1])


def test_converges(monkeypatch, findings_file, git_repo, scripted):
    repo, commits = git_repo
    calls = scripted([reply("continue", body="Hypothesis H1"),
                      reply("continue"), reply("converged", body="Final H1"),
                      reply("converged")])
    ask(monkeypatch, findings_file, "F1", repo, commits)
    state = latest_state(findings_file)
    assert state["status"] == "converged"
    assert turns(state) == ["C1:continue", "T1:continue", "C2:converged",
                            "T2:converged"]
    assert [call["resume"] for call in calls] == [False, False, True, True]
    assert "Hypothesis H1" in calls[1]["text"]
    # The tracking expert confirms the full final answer, not the summary.
    assert "## Final position of the coresoftware expert" in calls[3]["text"]
    assert "Final H1" in calls[3]["text"]
    assert not state["confirm_requested"]


def test_both_experts_get_the_fit_definition(monkeypatch, findings_file,
                                             git_repo, scripted):
    repo, commits = git_repo
    calls = scripted([reply("continue"), reply("converged")])
    ask(monkeypatch, findings_file, "F1", repo, commits)
    # The INTT z sigma is the RMS of the box fit, sqrt(L^2/12 + s^2): both
    # requests say so right after the finding.
    for call in calls:
        text = call["text"]
        assert "## How the residual widths were fitted" in text
        assert "sqrt(L^2/12 + s^2)" in text
        assert text.index("## Finding") < text.index("## How the residual")


def test_tracking_must_confirm_convergence(monkeypatch, findings_file,
                                           git_repo, scripted):
    repo, commits = git_repo
    calls = scripted([reply("continue", body="H1 first"), reply("continue"),
                      reply("converged", body="H1 final"),
                      reply("continue", message="Mechanism does not hold"),
                      reply("converged", body="Not found final"),
                      reply("converged")])
    ask(monkeypatch, findings_file, "F1", repo, commits)
    state = latest_state(findings_file)
    # A coresoftware "converged" never ends the dialogue: the tracking
    # expert objected once, then agreed with the revised final position.
    assert turns(state) == ["C1:continue", "T1:continue", "C2:converged",
                            "T2:continue", "C3:converged", "T3:converged"]
    assert state["status"] == "converged"
    assert "H1 final" in calls[3]["text"]
    assert "Mechanism does not hold" in calls[4]["text"]
    assert "## Final position" not in calls[4]["text"]
    assert "Not found final" in calls[5]["text"]
    assert "## Final position" in calls[5]["text"]


def test_final_position_waits_at_the_limit(monkeypatch, findings_file,
                                           git_repo, scripted):
    repo, commits = git_repo
    # The tracking expert spends a turn on a question to the reviewer, so it
    # has no turn left when the coresoftware expert converges: the dialogue
    # pauses at the limit, and the confirmation comes in round 2.
    calls = scripted([reply("continue"),
                      reply("needs_human", question="Which tag?"),
                      reply("continue"), reply("continue"), reply("continue"),
                      reply("converged", body="Final answer"),
                      reply("converged")])
    ask(monkeypatch, findings_file, "F2", repo, commits)
    assert latest_state(findings_file)["status"] == "needs_human"
    cli(monkeypatch, "continue", str(findings_file), "F2", "--note", "tag X")
    state = latest_state(findings_file)
    assert state["status"] == "paused_at_limit"
    assert turns(state) == ["C1:continue", "T1:needs_human", "T2:continue",
                            "C2:continue", "T3:continue", "C3:converged"]
    assert state["confirm_requested"]
    cli(monkeypatch, "continue", str(findings_file), "F2")
    state = latest_state(findings_file)
    assert (state["status"], state["round"]) == ("converged", 2)
    assert "## Final position" in calls[-1]["text"]
    assert "Final answer" in calls[-1]["text"]


def test_same_build_needs_a_configuration_difference(monkeypatch,
                                                      findings_file, git_repo,
                                                      scripted):
    repo, commits = git_repo
    same = (commits[1], commits[1])
    assert "pass --config-diff" in ask(monkeypatch, findings_file, "F1",
                                       repo, same)

    config = findings_file.with_name("config.md")
    config.write_text("Reference: FLAG_A=0 selects module A.\n"
                      "Comparison: FLAG_A=1 selects module B.\n")
    calls = scripted([reply("continue", body="Hypothesis: module B"),
                      reply("continue"), reply("converged"),
                      reply("converged")])
    cli(monkeypatch, "ask", str(findings_file), "F1", "--repo", str(repo),
        "--from", same[0], "--to", same[1], "--config-diff", str(config))
    state = latest_state(findings_file)
    assert state["initial"]["revision"]["mode"] == "configuration"
    # The coresoftware expert gets the configuration prompt on every turn,
    # the tracking expert never; both see the configuration difference.
    assert [call["options"] for call in calls] == [
        {"configuration": True}, {}, {"configuration": True}, {}]
    assert "## Configuration difference" in calls[0]["text"]
    assert "FLAG_A=1 selects module B" in calls[0]["text"]
    assert "## Configuration difference" in calls[1]["text"]
    assert "Tier 3 paths" in calls[0]["text"]

    # check passes the recorded configuration difference on as well.
    monkeypatch.setattr(review, "check_answer",
                        lambda request, *rest: json.dumps(request))
    printed = cli(monkeypatch, "check", str(findings_file), "F1", "--dry-run")
    assert "FLAG_A=1 selects module B" in printed


def test_fun4all_macros_from_labels(monkeypatch, findings_file, git_repo,
                                    scripted):
    repo, commits = git_repo
    folder = findings_file.parent
    (folder / "steer_a.C").write_text("FLAG_A = false;\nRun();\n")
    (folder / "steer_b.C").write_text("Run();\n")
    labels = folder / "labels_macros.csv"

    def write_labels(steer_b):
        labels.write_text(
            "label,coresoftware_commit,steering_macro\n"
            f"Iter0,{commits[1]},steer_a.C\nIter1,{commits[1]},{steer_b}\n")

    # Same build, identical steering macros: nothing can explain it.
    write_labels("steer_a.C")
    assert "give the Fun4All macros" in cli(
        monkeypatch, "ask", str(findings_file), "F1", "--repo", str(repo),
        "--labels", str(labels))

    # Same build, steering macros differ: configuration mode without
    # --config-diff; both experts get the macros part on every turn.
    write_labels("steer_b.C")
    calls = scripted([reply("continue", body="Hypothesis: FLAG_A"),
                      reply("continue"), reply("converged"),
                      reply("converged")])
    cli(monkeypatch, "ask", str(findings_file), "F1", "--repo", str(repo),
        "--labels", str(labels))
    state = latest_state(findings_file)
    assert state["initial"]["revision"]["mode"] == "configuration"
    assert [sorted(call["options"]) for call in calls] == [
        ["configuration", "macros"], ["macros"], ["configuration", "macros"],
        ["macros"]]
    assert "-FLAG_A = false;" in calls[0]["text"]
    assert "## Fun4All macros of the inputs" in calls[1]["text"]

    # check passes the recorded macros part on as well.
    monkeypatch.setattr(review, "check_answer",
                        lambda request, *rest: json.dumps(request))
    printed = cli(monkeypatch, "check", str(findings_file), "F1", "--dry-run")
    assert "FLAG_A = false" in printed


def test_limit_pause_and_continue(monkeypatch, findings_file, git_repo,
                                  scripted):
    repo, commits = git_repo
    calls = scripted([reply("continue")] * 6 + [reply("converged")] * 2)
    ask(monkeypatch, findings_file, "F1", repo, commits)
    state = latest_state(findings_file)
    assert state["status"] == "paused_at_limit"
    assert state["turns_this_round"] == {"coresoftware": 3, "tracking": 3}
    assert "awaiting your approval" in cli(monkeypatch, "list", str(findings_file))

    cli(monkeypatch, "continue", str(findings_file), "F1", "--note", "Focus X")
    state = latest_state(findings_file)
    assert (state["status"], state["round"]) == ("converged", 2)
    assert "Focus X" in calls[-1]["text"]
    # Round 2 resumes both sessions; the tracking expert has the last word.
    assert calls[-2]["session"] == calls[0]["session"]
    assert calls[-1]["session"] == calls[1]["session"]
    assert "not paused" in cli(monkeypatch, "continue", str(findings_file), "F1")


def test_question_for_reviewer(monkeypatch, findings_file, git_repo,
                               scripted):
    repo, commits = git_repo
    calls = scripted([reply("continue"),
                      reply("needs_human", question="Which CDB tag?"),
                      reply("converged")])
    ask(monkeypatch, findings_file, "F2", repo, commits)
    state = latest_state(findings_file)
    assert (state["status"], state["next_agent"]) == ("needs_human", "tracking")
    cli(monkeypatch, "continue", str(findings_file), "F2", "--note", "tag X")
    assert latest_state(findings_file)["status"] == "converged"
    assert "tag X" in calls[-1]["text"]
    assert "Message from the" not in calls[-1]["text"]


def test_missing_status_block_and_early_convergence(monkeypatch, findings_file,
                                                    git_repo, scripted):
    repo, commits = git_repo
    scripted(["Plain answer", reply("continue"), reply("converged"),
              reply("converged")])
    ask(monkeypatch, findings_file, "F1", repo, commits)
    state = latest_state(findings_file)
    assert [entry["protocol_ok"] for entry in state["turn_log"]] == [
        False, True, True, True]

    scripted([reply("converged"), reply("converged")])
    ask(monkeypatch, findings_file, "F1", repo, commits)
    assert turns(latest_state(findings_file)) == ["C1:converged", "T1:converged"]


def test_bad_revision_and_missing_range(monkeypatch, findings_file, git_repo):
    repo, commits = git_repo
    assert "is not a commit" in cli(monkeypatch, "ask", str(findings_file),
                                    "F1", "--repo", str(repo), "--from",
                                    "nosuchrev", "--to", commits[1])
    assert "pass --since" in cli(monkeypatch, "ask", str(findings_file), "F1",
                                 "--repo", str(repo), "--labels",
                                 str(findings_file.with_name("none.csv")))


def test_output_names_unique_with_dotted_labels(tmp_path):
    findings = tmp_path / "findings_ana.499_vs_ana.500.json"
    first = review.new_output_base(findings, "dialogue", "F1")
    first.with_name(first.name + ".md").write_text("x")
    second = review.new_output_base(findings, "dialogue", "F1")
    assert first.name.startswith("dialogue_ana.499_vs_ana.500_F1_")
    assert second.name == first.name + "_2"


def test_decide_is_logged(monkeypatch, findings_file):
    cli(monkeypatch, "decide", str(findings_file), "F2", "needs-info",
        "--note", "check cluster size")
    assert "[needs-info]" in cli(monkeypatch, "list", str(findings_file))
    log = findings_file.with_name("review_Iter0_vs_Iter1.md").read_text()
    assert "check cluster size" in log
    assert not findings_file.with_name("review_Iter0_vs_Iter1.txt").exists()


def test_decide_with_export(monkeypatch, findings_file):
    pytest.importorskip("markdown_it")
    output = cli(monkeypatch, "--export", "txt", "decide", str(findings_file),
                 "F2", "accept", "--note", "looks fine")
    text = findings_file.with_name("review_Iter0_vs_Iter1.txt").read_text()
    assert "review_Iter0_vs_Iter1.txt" in output
    assert "looks fine" in text and "**" not in text


def test_status_block_after_an_earlier_json_block():
    earlier = 'Quoted output:\n```json\n{"hypotheses": []}\n```\n'
    body, control, protocol_ok = expert_dialogue.parse_reply(
        reply("converged", body=earlier + "Body."))
    assert protocol_ok
    assert control["status"] == "converged"
    assert body == earlier + "Body."
