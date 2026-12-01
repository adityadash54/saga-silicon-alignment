"""Triage output handling with canned AI responses (no AI calls)."""

from __future__ import annotations

import json
import sys

import pytest

from stdiag import triage_agent

STAVE = [{"detector": "MVTX", "layer": 1, "stave": 4, "chip": chip,
          "coord": "rphi"} for chip in range(9)]
REST = [{"detector": "MVTX", "layer": 0, "stave": 2, "chip": 5, "coord": "rphi"},
        {"detector": "MVTX", "layer": 0, "stave": 2, "chip": 5, "coord": "z"},
        {"detector": "MVTX", "layer": 2, "stave": 10, "chip": 3, "coord": "z"},
        {"detector": "INTT", "layer": 4, "stave": 6, "chip": 1, "coord": "rphi"}]
# Entries flags: the INTT ladder missing from Iter1 (-100%) and one MVTX chip
# whose cluster count moved by Poisson noise beyond z = 3 (seed 20261001).
COVERAGE = ([{"detector": "INTT", "layer": 5, "stave": 9, "chip": chip,
              "coord": coord} for chip in range(4) for coord in ("rphi", "z")]
            + [{"detector": "MVTX", "layer": 2, "stave": 13, "chip": 6,
                "coord": coord} for coord in ("rphi", "z")])
GOOD = [{"id": "F1", "group": "A", "title": "stave shift", "priority": 1,
         "entries": STAVE},
        {"id": "F2", "group": "B", "title": "the rest", "priority": 2,
         "entries": REST},
        {"id": "F3", "group": "E", "title": "entries changes", "priority": 3,
         "entries": COVERAGE}]
GHOST = {"id": "F4", "group": "B", "title": "ghost", "priority": 4,
         "entries": [{"detector": "MVTX", "layer": 9, "stave": 0, "chip": 0,
                      "coord": "z"}]}


def response(findings):
    return ("### Overview\nText.\n\n```json\n"
            + json.dumps({"findings": findings}) + "\n```\n")


@pytest.mark.parametrize("text, passed, unassigned, unknown, invalid", [
    (response(GOOD), True, 0, 0, 0),
    (response(GOOD[:1]), False, 4 + 10, 0, 0),
    (response(GOOD + [GHOST]), False, 0, 1, 0),
    (response([GOOD[0], {**GOOD[1], "group": "not_comparable"}, GOOD[2]]),
     False, 0, 0, 1),
    ("### Overview\nNo block.", False, 0, 0, 0),
    (response([{**GOOD[0], "entries": [{**entry, "chip": float(entry["chip"])}
                                       for entry in STAVE]}, *GOOD[1:]]),
     True, 0, 0, 0),
    (response([GOOD[0], {**GOOD[1], "entries": REST + STAVE[:1]}, GOOD[2]]),
     False, 0, 0, 0),
])
def test_findings_validation(tmp_path, synthetic_outputs, monkeypatch, text,
                             passed, unassigned, unknown, invalid):
    for name in ("flags_Iter0_vs_Iter1.csv", "summary_Iter0_vs_Iter1.json"):
        (tmp_path / name).write_bytes((synthetic_outputs / name).read_bytes())
    monkeypatch.setattr(triage_agent, "run_triage_claude_code",
                        lambda summary, model, effort: (text, "canned", {}))
    monkeypatch.setattr(sys, "argv", [
        "triage_agent", str(tmp_path / "flags_Iter0_vs_Iter1.csv"),
        str(tmp_path / "summary_Iter0_vs_Iter1.json"),
        "--backend", "claude-code"])
    triage_agent.main()

    findings = json.loads((tmp_path / "findings_Iter0_vs_Iter1.json").read_text())
    validation = findings["validation"]
    assert validation["passed"] is passed
    assert len(validation.get("unassigned_flagged", [])) == unassigned
    assert len(validation.get("unknown_entries", [])) == unknown
    assert len(validation.get("invalid_groups", [])) == invalid
    report = (tmp_path / "triage_report_Iter0_vs_Iter1.md").read_text()
    assert "```json" not in report
    assert ("validation passed" in report) is passed


def run_triage(tmp_path, synthetic_outputs, monkeypatch, text):
    """Run triage_agent.main() on the synthetic flags with a canned reply
    and return the written findings JSON."""
    for name in ("flags_Iter0_vs_Iter1.csv", "summary_Iter0_vs_Iter1.json"):
        (tmp_path / name).write_bytes((synthetic_outputs / name).read_bytes())
    monkeypatch.setattr(triage_agent, "run_triage_claude_code",
                        lambda summary, model, effort: (text, "canned", {}))
    monkeypatch.setattr(sys, "argv", [
        "triage_agent", str(tmp_path / "flags_Iter0_vs_Iter1.csv"),
        str(tmp_path / "summary_Iter0_vs_Iter1.json"),
        "--backend", "claude-code"])
    triage_agent.main()
    return json.loads((tmp_path / "findings_Iter0_vs_Iter1.json").read_text())


def keys(entries):
    return {triage_agent.entry_key(entry[column]
                                   for column in triage_agent.ENTRY_KEYS)
            for entry in entries}


WHOLE_STAVE = {"detector": "MVTX", "layer": 1, "stave": 4, "chip": "all",
               "coord": "rphi"}
COMPACT = [{**GOOD[0], "entries": [WHOLE_STAVE]},
           GOOD[1],
           {**GOOD[2], "entries": [
               {"detector": "intt", "layer": 5, "stave": 9, "chip": "0-3",
                "coord": ["rphi", "Z"]},
               {"detector": "MVTX", "layer": 2, "stave": 13, "chip": [6],
                "coord": "all"}]}]


def test_compact_selectors_expand_to_flagged_rows(tmp_path, synthetic_outputs,
                                                  monkeypatch):
    written = run_triage(tmp_path, synthetic_outputs, monkeypatch,
                         response(COMPACT))
    assert written["validation"]["passed"]
    for compact, good, expanded in zip(COMPACT, GOOD, written["findings"]):
        assert keys(expanded["entries"]) == keys(good["entries"])
        if compact is GOOD[1]:
            assert "entry_selectors" not in expanded
        else:
            assert expanded["entry_selectors"] == compact["entries"]
    # Plain ints, so review.py can merge the entries with the flags table.
    assert all(type(entry[key]) is int for entry in written["findings"][0][
        "entries"] for key in ("layer", "stave", "chip"))


def test_all_selector_takes_only_flagged_rows(synthetic_outputs, monkeypatch):
    import pandas as pd

    monkeypatch.setattr(triage_agent.ComparisonData, "flags", pd.read_csv(
        synthetic_outputs / "flags_Iter0_vs_Iter1.csv",
        dtype={"detector": str, "coord": str, "reason": str}))
    layer = {**WHOLE_STAVE, "stave": "all"}
    expanded, unmatched = triage_agent.expand_entries(
        {"findings": [{**GOOD[0], "entries": [layer]}]})
    assert keys(expanded["findings"][0]["entries"]) == keys(STAVE)
    assert unmatched == []
    # Expanding again changes nothing.
    assert triage_agent.expand_entries(expanded) == (expanded, [])


@pytest.mark.parametrize("extra, unknown, duplicated", [
    # A selector that matches no flagged row is reported, not dropped.
    ({"id": "F4", "group": "E", "title": "nothing", "priority": 4,
      "entries": [{"detector": "MVTX", "layer": 6, "stave": "all",
                   "chip": "all", "coord": "rphi"}]}, 1, 0),
    # "all" in one finding overlapping an explicit chip in another.
    ({"id": "F4", "group": "B", "title": "overlap", "priority": 4,
      "entries": [STAVE[0]]}, 0, 1),
])
def test_bad_compact_selectors_fail_validation(tmp_path, synthetic_outputs,
                                               monkeypatch, extra, unknown,
                                               duplicated):
    validation = run_triage(tmp_path, synthetic_outputs, monkeypatch,
                            response(COMPACT + [extra]))["validation"]
    assert not validation["passed"]
    assert len(validation["unknown_entries"]) == unknown
    assert len(validation["flagged_in_several_findings"]) == duplicated


def test_findings_table_rendered_by_code(tmp_path, synthetic_outputs,
                                         monkeypatch):
    findings = [{**COMPACT[0], "evidence": "dmu = +8 um | all 9 chips"},
                GOOD[1], GOOD[2]]
    text = ("### Overview\nText.\n\n### Inspect first\n1. Stave 4\n\n"
            "```json\n" + json.dumps({"findings": findings}) + "\n```\n")
    run_triage(tmp_path, synthetic_outputs, monkeypatch, text)
    report = (tmp_path / "triage_report_Iter0_vs_Iter1.md").read_text()
    overview, rest = report.split("### Grouped findings")
    assert "### Overview" in overview and "### Inspect first" in rest
    table = rest.split("### Inspect first")[0]
    # Selectors as written; single entries grouped by stave, chips compressed.
    assert ("| F1: stave shift | A. Coherent stave/ladder-wide mean shift | "
            "MVTX L1 stave 4, all chips, rphi (9 entries) | "
            "dmu = +8 um \\| all 9 chips |") in table
    assert "MVTX L0 stave 2, chip 5, rphi, z" in table
    assert "INTT L5 ladder 9, sensors 0-3, rphi, z" in table


def test_findings_table_without_findings():
    report = triage_agent.with_findings_table("### Overview\nNo block.", None)
    assert report.endswith("### Grouped findings\n\nNo structured findings; "
                           "see the validation line above.")


def test_export_txt(tmp_path, synthetic_outputs, monkeypatch):
    pytest.importorskip("markdown_it")
    for name in ("flags_Iter0_vs_Iter1.csv", "summary_Iter0_vs_Iter1.json"):
        (tmp_path / name).write_bytes((synthetic_outputs / name).read_bytes())
    monkeypatch.setattr(triage_agent, "run_triage_claude_code",
                        lambda summary, model, effort: (response(GOOD),
                                                        "canned", {}))
    monkeypatch.setattr(sys, "argv", [
        "triage_agent", str(tmp_path / "flags_Iter0_vs_Iter1.csv"),
        str(tmp_path / "summary_Iter0_vs_Iter1.json"),
        "--backend", "claude-code", "--export", "txt"])
    triage_agent.main()

    text = (tmp_path / "triage_report_Iter0_vs_Iter1.txt").read_text()
    assert text.startswith("AI TRIAGE: ITER1 VS ITER0\n")
    assert "validation passed" in text
    assert "|" not in text.split("CRITERIA")[0]
    assert (tmp_path / "triage_report_Iter0_vs_Iter1.md").exists()


@pytest.mark.parametrize("reply, expected_text, expected_models", [
    ({"type": "result", "result": "Report text", "is_error": False,
      "modelUsage": {"claude-opus-5-5": {}},
      "usage": {"input_tokens": 10, "output_tokens": 5},
      "total_cost_usd": 0.01, "duration_ms": 1200,
      "num_turns": 1, "subtype": "success", "tool_calls": 0},
     "Report text", ["claude-opus-5-5"]),
    ({"type": "result", "result": " Plain text answer \n", "tool_calls": 0},
     "Plain text answer", []),
])
def test_claude_code_output_parsing(monkeypatch, synthetic_outputs, reply,
                                    expected_text, expected_models):
    triage_agent.ComparisonData.flags = __import__("pandas").read_csv(
        synthetic_outputs / "flags_Iter0_vs_Iter1.csv")
    summary = json.loads(
        (synthetic_outputs / "summary_Iter0_vs_Iter1.json").read_text())
    monkeypatch.setattr(triage_agent.shutil, "which", lambda name: "claude")
    monkeypatch.setattr(triage_agent, "stream_claude",
                        lambda *args, **kwargs: reply)
    text, label, usage = triage_agent.run_triage_claude_code(
        summary, "claude-opus-5-5", None)
    assert text == expected_text
    assert usage["models"] == expected_models
    assert label == "claude-opus-5-5 via Claude Code CLI"


def test_notable_unflagged_with_nothing_notable(monkeypatch,
                                                synthetic_outputs):
    """No notable rows (as in a no-change comparison) gives an empty list,
    not an error (pandas >= 3 returns a DataFrame from an empty apply)."""
    flags = __import__("pandas").read_csv(
        synthetic_outputs / "flags_Iter0_vs_Iter1.csv",
        dtype={"detector": str, "coord": str, "reason": str})
    quiet = flags.loc[
        flags["comparable"] & ~flags["flagged"]
        & (flags["mu_z"] <= triage_agent.NOTABLE_MU_Z)
        & (flags["sigma_rel_significance"]
           <= triage_agent.NOTABLE_WIDTH_SIGNIFICANCE)
        & (flags[["entries_1", "entries_2"]].min(axis=1)
           >= triage_agent.NOTABLE_LOW_ENTRIES)]
    monkeypatch.setattr(triage_agent.ComparisonData, "flags", quiet)
    result = json.loads(triage_agent.list_notable_unflagged())
    assert result["total_matching"] == 0 and result["rows"] == []


@pytest.mark.parametrize("effort", ["xhigh", None])
def test_claude_code_effort_flag(monkeypatch, synthetic_outputs, effort):
    commands = []

    def stream(command, *args, **kwargs):
        commands.append(command)
        return {"type": "result", "result": "Report text", "is_error": False,
                "tool_calls": 0}

    triage_agent.ComparisonData.flags = __import__("pandas").read_csv(
        synthetic_outputs / "flags_Iter0_vs_Iter1.csv")
    summary = json.loads(
        (synthetic_outputs / "summary_Iter0_vs_Iter1.json").read_text())
    monkeypatch.setattr(triage_agent.shutil, "which", lambda name: "claude")
    monkeypatch.setattr(triage_agent, "stream_claude", stream)
    _, _, usage = triage_agent.run_triage_claude_code(
        summary, "claude-opus-5-5", effort)
    command = commands[0]
    if effort is None:
        assert "--effort" not in command
    else:
        assert command[command.index("--effort") + 1] == effort
    assert command[command.index("--output-format") + 1] == "stream-json"
    assert "--verbose" in command
    assert usage["effort"] == effort


def test_binned_vertex_rows_reach_the_tools(monkeypatch,
                                            binned_vertex_tables):
    from stdiag.compare_runs import DEFAULT_MIN_SHIFT_MM, compare_tables

    flags = compare_tables(*binned_vertex_tables, 0.10, 1.96,
                           DEFAULT_MIN_SHIFT_MM,
                           entries_normalization="detector")
    monkeypatch.setattr(triage_agent.ComparisonData, "flags",
                        triage_agent.with_entries_columns(flags))
    rows = json.loads(triage_agent.list_flagged_chips(
        detector="VERTEX", coord="dca_z_vs_eta"))["rows"]
    assert [(row["chip"], row["bin_low"]) for row in rows] == [
        (0, pytest.approx(-1.5))]
    # One overview group per coord, so each variable is its own group.
    overview = json.loads(triage_agent.get_stave_overview(
        detector="VERTEX", only_with_flags=False))
    assert {row["coord"] for row in overview} == {
        f"dca_{coord}_vs_{variable}" for coord in ("xy", "z")
        for variable in ("eta", "pt")}
    assert len(json.loads(triage_agent.get_stave_rows(-1, -1))["rows"]) == 48

    entries = [{"detector": "VERTEX", "layer": -1, "stave": -1, "chip": 0,
                "coord": coord} for coord in ("dca_xy_vs_eta", "dca_z_vs_eta")]
    findings = {"findings": [{"id": "F1", "group": "E", "priority": 1,
                              "title": "fewer tracks at eta < -1.29",
                              "entries": entries}]}
    assert triage_agent.validate_findings(findings)["passed"]


def test_old_flags_without_bin_columns(monkeypatch, synthetic_outputs):
    import pandas as pd

    flags = pd.read_csv(synthetic_outputs / "flags_Iter0_vs_Iter1.csv",
                        dtype={"detector": str, "coord": str, "reason": str})
    old = flags.drop(columns=["bin_low", "bin_high"])
    monkeypatch.setattr(triage_agent.ComparisonData, "flags",
                        triage_agent.with_entries_columns(old))
    rows = json.loads(triage_agent.list_flagged_chips(limit=3))["rows"]
    assert rows and all(row["bin_low"] is None for row in rows)


def test_stave_overview_keeps_stave_row_apart(monkeypatch,
                                              flags_with_stave_rows):
    flags, quiet = flags_with_stave_rows
    keys = ["detector", "layer", "stave", "coord"]

    def overview(table, **kwargs):
        monkeypatch.setattr(triage_agent.ComparisonData, "flags", table)
        rows = json.loads(triage_agent.get_stave_overview(**kwargs))
        return {tuple(row[key] for key in keys): row for row in rows}

    with_stave = overview(flags, detector="MVTX", only_with_flags=False)
    without_stave = overview(flags.loc[flags["chip"] >= 0], detector="MVTX",
                             only_with_flags=False)
    stave = with_stave[("MVTX", 1, 4, "rphi")]
    reference = without_stave[("MVTX", 1, 4, "rphi")]
    for column in ("chips", "comparable", "flagged", "median_delta_mu_mm",
                   "std_delta_mu_mm", "fraction_positive_shift"):
        assert stave[column] == reference[column], column
    assert stave["stave_flagged"] is True
    assert stave["stave_delta_mu_mm"] == pytest.approx(0.012)
    assert reference["stave_flagged"] is False
    assert reference["stave_delta_mu_mm"] is None

    # A stave whose only flag is its stave row is still listed.
    flagged_only = overview(flags, detector="MVTX")
    quiet_key = tuple(value.item() if hasattr(value, "item") else value
                      for value in quiet)
    assert flagged_only[quiet_key]["flagged"] == 0
    assert flagged_only[quiet_key]["stave_flagged"] is True


def test_dry_run_sends_no_injection_truth(synthetic_outputs, capsys,
                                          monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "triage_agent", str(synthetic_outputs / "flags_Iter0_vs_Iter1.csv"),
        str(synthetic_outputs / "summary_Iter0_vs_Iter1.json"),
        "--backend", "claude-code", "--dry-run"])
    triage_agent.main()
    prompt = capsys.readouterr().out
    assert "list_notable_unflagged" in prompt
    for leaked in ("inject", "stave_shift_rphi", "synthetic"):
        assert leaked not in prompt.lower()


@pytest.mark.parametrize("prefix, suffix", [
    ("", ""),
    ('Example:\n```json\n{"example": 1}\n```\n', ""),
    ("", "\n\n"),
])
def test_split_findings_takes_the_final_block(prefix, suffix):
    report, findings = triage_agent.split_findings(
        prefix + response(GOOD) + suffix)
    assert findings == {"findings": GOOD}
    assert report.startswith(prefix.rstrip())
    assert report.endswith("Text.")


def test_split_findings_keeps_fences_inside_strings():
    tricky = [{**GOOD[0], "evidence": "see ```json``` above"}, GOOD[1]]
    assert triage_agent.split_findings(response(tricky))[1] == {
        "findings": tricky}
