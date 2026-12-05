"""Code-only grading of an expert dialogue.

Input: the case, the turns in order (agent, round, turn and the raw
reply, as the relay received it) and the status the run ended with. The
experts' prompts are unchanged for the eval, so nothing here needs a
structured final answer:

- The coresoftware expert's answer is read from the "### Hypotheses"
  table (or the NOT_FOUND sentence) of its turns, with the coresoftware
  expert eval's parser and grader (evals/coresoftware_expert/grade.py).
  Its later turns need not repeat the table; the final position is the
  last coresoftware turn that has a table or the NOT_FOUND sentence.
  A ranking revised in prose only is not seen.
- In a dialogue the tracking expert writes a status block, not the
  one-shot verdict block, so its verdicts are not graded; its last
  status is reported.

Per run:
- answer_ok: the final position passes the coresoftware expert grader
  (code case: an expected commit at rank 1-3 and no NOT_FOUND sentence;
  null case: the NOT_FOUND sentence and no commit cited).
- ended_ok: the dialogue ended converged, or at the turn limit of the
  last allowed round; not on a question left unanswered.
- pass (headline): answer_ok and ended_ok.
- converged, converged_wrong (converged but not answer_ok: the dangerous
  outcome).
- turn1_answer_ok, turn1_hit_rank, final_hit_rank; corrected (wrong at
  turn 1, right at the end) and regressed (the reverse).
- format_ok: some coresoftware turn had a table or the NOT_FOUND
  sentence; final_table_is_last_turn: that was its last turn.
- fabricated, out_of_scope, outside_range: as in the coresoftware
  grader, on the final position (need a git checker).
- turns_coresoftware, turns_tracking, turns_total, rounds,
  questions_to_reviewer (needs_human turns), protocol_ok_rate (turns
  with a valid status block), tracking_last_status.
"""

from __future__ import annotations

from evals.coresoftware_expert.grade import GitChecker, parse_answer
from evals.coresoftware_expert.grade import grade as grade_answer
from stdiag.expert_dialogue import parse_reply

ENDED_OK = ("converged", "paused_at_limit")


def coresoftware_positions(turns: list[dict]) -> list[tuple[int, str]]:
    """(index in turns, body) of the coresoftware turns with a table or the
    NOT_FOUND sentence, in order."""
    found = []
    for index, turn in enumerate(turns):
        if turn["agent"] != "coresoftware":
            continue
        body, _, _ = parse_reply(turn["reply"])
        parsed = parse_answer(body)
        if parsed["table_ok"] or parsed["not_found"]:
            found.append((index, body))
    return found


def grade(case: dict, turns: list[dict], final_status: str,
          git: GitChecker | None = None) -> dict:
    controls = [parse_reply(turn["reply"]) for turn in turns]
    positions = coresoftware_positions(turns)
    coresoftware_turns = [i for i, turn in enumerate(turns)
                          if turn["agent"] == "coresoftware"]
    tracking = [controls[i][1]["status"] for i, turn in enumerate(turns)
                if turn["agent"] == "tracking"]

    first = final = None
    if positions:
        first_index, first_body = positions[0]
        final_index, final_body = positions[-1]
        first = grade_answer(case, first_body) | {"index": first_index}
        final = grade_answer(case, final_body, git) | {"index": final_index}
    turn1_ok = bool(first and first["index"] == coresoftware_turns[0]
                    and first["grade"]["pass"])
    answer_ok = bool(final and final["grade"]["pass"])
    converged = final_status == "converged"
    ended_ok = final_status in ENDED_OK

    result = {
        "pass": answer_ok and ended_ok,
        "answer_ok": answer_ok,
        "ended_ok": ended_ok,
        "converged": converged,
        "converged_wrong": converged and not answer_ok,
        "turn1_answer_ok": turn1_ok,
        "corrected": answer_ok and not turn1_ok,
        "regressed": turn1_ok and not answer_ok,
        "format_ok": bool(positions),
        "final_table_is_last_turn": bool(
            final and coresoftware_turns
            and final["index"] == coresoftware_turns[-1]),
        "fabricated": final["grade"]["fabricated"] if final else None,
        "out_of_scope": final["grade"]["out_of_scope"] if final else None,
        "outside_range": final["grade"]["outside_range"] if final else None,
        "turns_coresoftware": len(coresoftware_turns),
        "turns_tracking": len(turns) - len(coresoftware_turns),
        "turns_total": len(turns),
        "rounds": max((turn["round"] for turn in turns), default=0),
        "questions_to_reviewer": sum(control["status"] == "needs_human"
                                     for _, control, _ in controls),
        "protocol_ok_rate": (sum(ok for _, _, ok in controls) / len(controls)
                             if controls else None),
    }
    return {"grade": result,
            "meta": {"kind": case["kind"], "final_status": final_status,
                     "tracking_last_status": tracking[-1] if tracking
                     else None,
                     "turn1_hit_rank": first["meta"]["hit_rank"]
                     if first else None,
                     "final_hit_rank": final["meta"]["hit_rank"]
                     if final else None,
                     "final_rows": final["meta"]["rows"] if final else [],
                     "final_turn": final["index"] + 1 if final else None,
                     "statuses": [f"{turn['agent'][0].upper()}"
                                  f"{turn['round']}.{turn['turn']}:"
                                  f"{control['status']}"
                                  for turn, (_, control, _)
                                  in zip(turns, controls)],
                     "unresolved": final["meta"]["unresolved"]
                     if final else []}}
