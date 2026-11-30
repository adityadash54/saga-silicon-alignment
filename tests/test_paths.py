"""Printed paths are relative to the repository root."""

from __future__ import annotations

from pathlib import Path

from stdiag import coresoftware_expert
from stdiag.paths import REPO_ROOT, relative_to_repo

HOME = str(Path.home())


def test_paths_under_home_become_relative():
    text = (f"Would run in {REPO_ROOT}/runs/_clones/abc (x)\n"
            f"'Bash({REPO_ROOT}/.venv/bin/stdiag-literature search *)'\n"
            f"file: {REPO_ROOT}/docs/TrackingLiterature/Some paper.pdf\n"
            f"--add-dir {REPO_ROOT.parent}/coresoftware\n"
            f"root {REPO_ROOT}")
    shown = relative_to_repo(text)
    assert HOME not in shown
    assert "Would run in runs/_clones/abc (x)" in shown
    assert "'Bash(.venv/bin/stdiag-literature search *)'" in shown
    assert "file: docs/TrackingLiterature/Some paper.pdf" in shown
    assert "--add-dir ../coresoftware" in shown
    assert shown.endswith("root .")


def test_text_without_local_paths_is_unchanged():
    text = "see https://github.com/x/y and 26.88/29.24 um, /usr/bin/git"
    assert relative_to_repo(text) == text


def test_dry_run_printout_has_no_local_path():
    command = ["claude", "-p", "--add-dir", str(REPO_ROOT / "tracking_docs"),
               "--append-system-prompt", "prompt"]
    shown = coresoftware_expert.describe_dry_run(
        "prompt", f"request mentioning {REPO_ROOT}/x",
        REPO_ROOT / "runs" / "_clones" / "a_b", command)
    assert HOME not in shown
    assert "=== Would run in runs/_clones/a_b (request on stdin) ===" in shown
    assert "--add-dir tracking_docs" in shown
    assert shown.startswith("(Paths are shown relative to the repository root")
