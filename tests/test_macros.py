"""Fun4All macros given to the experts (stdiag/macros.py), with a synthetic
macros repository and made-up macros only."""

from __future__ import annotations

import os
import subprocess

import pytest

from stdiag import coresoftware_expert as ce
from stdiag import macros as mc
from stdiag import paths, tracking_expert

UPSTREAM = """\
#include "G4Setup_sPHENIX.C"
int Fun4All_G4_sPHENIX()
{
  Tracking_Reco();
  return 0;
}
"""


def git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t",
         "-c", "commit.gpgSign=false", *args],
        cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo, message, files, date="2026-10-01T12:00:00"):
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        git(repo, "add", name)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t",
                    "-c", "commit.gpgSign=false", "commit", "-q", "-m",
                    message], cwd=repo, check=True,
                   env={**os.environ, "GIT_AUTHOR_DATE": date,
                        "GIT_COMMITTER_DATE": date})
    return git(repo, "rev-parse", "--short", "HEAD")


@pytest.fixture
def macros_repo(tmp_path):
    """Two macros commits: the second changes a tier M file and a file
    outside the macro scope."""
    repo = tmp_path / "macros"
    repo.mkdir()
    git(repo, "init", "-q")
    first = commit(repo, "base", {
        "common/GlobalVariables.C": "bool flag_a = true;\n",
        "common/Trkr_Reco.C": "void Tracking_Reco() { ChainA(); }\n",
        "detectors/sPHENIX/Fun4All_G4_sPHENIX.C": UPSTREAM,
        "detectors/sPHENIX/G4Setup_sPHENIX.C": "void G4Setup() {}\n",
        "calibrations/notes.txt": "x\n"})
    second = commit(repo, "switch the default chain", {
        "common/Trkr_Reco.C": "void Tracking_Reco() { ChainB(); }\n",
        "calibrations/notes.txt": "y\n"}, date="2026-10-02T12:00:00")
    return repo, first, second


@pytest.fixture
def local_macros(tmp_path):
    """Made-up local macros next to a labels.csv folder."""
    folder = tmp_path / "work"
    (folder / "macros").mkdir(parents=True)
    files = {
        "steer_a.C": UPSTREAM.replace("  Tracking_Reco();",
                                      "  flag_a = false;\n  Tracking_Reco();"),
        "steer_b.C": UPSTREAM,
        # An absolute include of a file that is not provided.
        "align.C": f'#include "{tmp_path / "private" / "Helper.C"}"\n'
                   '#include "Pruner.h"\nvoid Align() { cut = 20; }\n',
        "align_other.C": '#include "Pruner.h"\nvoid Align() { cut = 30; }\n',
        "Pruner.h": "// pruner\n",
    }
    for name, text in files.items():
        (folder / "macros" / name).write_text(text)
    return folder


def labels(commits, steering, alignment):
    return {label: {"macros_commit": c, "steering_macro": s,
                    "alignment_macros": a}
            for label, c, s, a in zip(("A", "B"), commits, steering,
                                      alignment)}


def test_two_macro_commits_steering_and_includes(macros_repo, local_macros,
                                                 tmp_path):
    repo, first, second = macros_repo
    part = mc.prepare_macros(
        labels((first, second), ("macros/steer_a.C", "macros/steer_b.C"),
               ("macros/align.C;macros/Pruner.h",) * 2),
        local_macros, "A", "B", repo, tmp_path / "clones")
    text = part["section"]
    assert part["differs"] and (tmp_path / "clones" / "macros").is_dir()
    assert part["clone"] and (os.path.isdir(part["clone"]))
    # The tier M commit is listed with its side; the outside file is not.
    assert f"- {second} [comparison only]" in text
    assert "ChainB" in text and "calibrations/notes.txt" not in text
    # Steering macros: their diff, and the local copy against upstream.
    assert "### Steering macros: reference vs comparison" in text
    assert "+  flag_a = false;" in text
    assert "A: steering macro macros/steer_a.C vs upstream" in text
    # Includes: next to the upstream macro or provided -> fine; the
    # private absolute include is flagged.
    helper = tmp_path / "private" / "Helper.C"
    assert f"{helper} (included by align.C)" in text
    assert "G4Setup_sPHENIX.C (included" not in text
    assert "Pruner.h (included" not in text
    assert "align.C: identical for both inputs" in text
    assert part["read_dirs"] == [str((local_macros / "macros").resolve())]


def test_same_macros_and_files_do_not_differ(macros_repo, local_macros,
                                             tmp_path):
    repo, first, _ = macros_repo
    part = mc.prepare_macros(
        labels((first, first), ("macros/steer_b.C",) * 2,
               ("macros/align.C",) * 2),
        local_macros, "A", "B", repo, tmp_path / "clones")
    assert not part["differs"]
    assert "None (same macros commit" in part["section"]
    assert "Identical." in part["section"]


def test_alignment_macros_that_differ_are_diffed(macros_repo, local_macros,
                                                 tmp_path):
    repo, first, _ = macros_repo
    part = mc.prepare_macros(
        {"A": {"alignment_macros": "macros/align.C"},
         "B": {"alignment_macros": "macros/align_other.C"}},
        local_macros, "A", "B", repo, tmp_path / "clones")
    assert part["differs"] and part["clone"] is None
    assert "align.C: only in A" in part["section"]
    assert "align_other.C: only in B" in part["section"]
    # Same file name, different content -> a diff.
    (local_macros / "other").mkdir()
    (local_macros / "other" / "align.C").write_text("void Align() {}\n")
    part = mc.prepare_macros(
        {"A": {"alignment_macros": "macros/align.C"},
         "B": {"alignment_macros": "other/align.C"}},
        local_macros, "A", "B", repo, tmp_path / "clones")
    assert "align.C: differs between the inputs" in part["section"]


def test_steering_macro_from_the_repository(macros_repo, tmp_path):
    repo, first, second = macros_repo
    part = mc.prepare_macros(
        labels((first, second), (mc.DEFAULT_UPSTREAM,) * 2, ("", "")),
        tmp_path, "A", "B", repo, tmp_path / "clones")
    assert "(macros repository)" in part["section"]
    assert "Identical." in part["section"]       # same upstream file


def test_steering_macro_of_one_label_only_warns(macros_repo, local_macros,
                                                tmp_path, capsys):
    repo, first, _ = macros_repo
    part = mc.prepare_macros(
        labels((first, first), ("macros/steer_a.C", ""), ("", "")),
        local_macros, "A", "B", repo, tmp_path / "clones")
    assert "given for 'A' but not for 'B'" in capsys.readouterr().err
    assert "### Steering macro of B unknown" in part["section"]
    assert "Unknown is not the same as identical" in part["section"]
    # Unknown is not a difference: no configuration mode from it alone.
    assert not part["differs"]
    assert "### Steering macros: reference vs comparison" not in part["section"]


def test_nothing_given_and_input_errors(macros_repo, local_macros, tmp_path):
    repo, first, _ = macros_repo
    clones = tmp_path / "clones"
    assert mc.prepare_macros({"A": {}, "B": {}}, local_macros, "A", "B",
                             repo, clones) is None
    with pytest.raises(mc.MacrosError, match="for one label only"):
        mc.prepare_macros({"A": {"macros_commit": first}, "B": {}},
                          local_macros, "A", "B", repo, clones)
    with pytest.raises(mc.MacrosError, match="not a commit"):
        mc.prepare_macros(labels(("nope", first), ("", ""), ("", "")),
                          local_macros, "A", "B", repo, clones)
    with pytest.raises(mc.MacrosError, match="alignment_macros file"):
        mc.prepare_macros({"A": {"alignment_macros": "missing.C"}, "B": {}},
                          local_macros, "A", "B", repo, clones)
    with pytest.raises(mc.MacrosError, match="steering_macro of 'A'"):
        mc.prepare_macros(labels((first, first), ("nowhere.C", ""), ("", "")),
                          local_macros, "A", "B", repo, clones)
    with pytest.raises(mc.MacrosError, match="both --macros-from"):
        mc.prepare_macros({"A": {}, "B": {}}, local_macros, "A", "B", repo,
                          clones, from_rev=first)


def test_access_rules_are_limited_to_the_clone(tmp_path):
    clone = str(tmp_path / "clones" / "x_y")
    work = str(tmp_path / "work")
    part = {"clone": clone, "read_dirs": [work]}
    add_dirs, allow, deny = ce.macros_access(part)
    assert add_dirs == ["--add-dir", clone, "--add-dir", work]
    assert f"Bash(git -C {clone} log *)" in allow
    assert all(rule.startswith(f"Bash(git -C {clone} ")
               for rule in allow + deny)
    assert f"Bash(git -C {clone} diff * --output*)" in deny
    assert ce.macros_access(None) == ([], [], [])
    command = ce.claude_command("claude", "m", "high", macros=part)
    assert command[-1].startswith(ce.EXPERT_PROMPT)
    assert ce.MACROS_PROMPT in command[-1]
    assert "--add-dir" in command
    assert ce.MACROS_PROMPT not in ce.claude_command("claude", "m",
                                                     "high")[-1]


def test_macros_switch_on_configuration_mode_and_reach_both_requests(
        tmp_path):
    part = {"section": "## Fun4All macros of the inputs\nFLAG_A differs",
            "clone": None, "read_dirs": [], "differs": True}
    same = {"from": "abc", "to": "abc"}
    assert "labels.csv" in ce.set_configuration(dict(same), {}, None)
    request = {"finding": {"id": "F1"}, ce.MACROS_KEY: part}
    assert ce.set_configuration(same, request, None) is None
    assert same["mode"] == "configuration"
    not_differing = {ce.MACROS_KEY: dict(part, differs=False)}
    assert ce.set_configuration({"from": "a", "to": "a"}, not_differing,
                                None) is not None
    text = ce.build_request(request, {"from": "abc", "to": "abc"}, {},
                            tmp_path)
    assert "FLAG_A differs" in text
    assert ce.MACROS_KEY not in text.split("## Versions to compare")[0]
    checked = tracking_expert.build_request(request, "answer")
    assert "FLAG_A differs" in checked


def test_macro_scope_paths_exist_in_the_real_checkout():
    if not (paths.MACROS / ".git").exists():
        pytest.skip("no sPHENIX macros checkout")
    missing = [path for path in mc.scope_paths()
               if not (paths.MACROS / path).exists()]
    assert missing == []
