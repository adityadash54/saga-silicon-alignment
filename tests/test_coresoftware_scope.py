"""Coresoftware expert scope: commits traced back from MakeMilleFiles.cc."""

from __future__ import annotations

import os
import subprocess

import pytest

from stdiag import coresoftware_expert as ce

FILES = {
    "tier1": "offline/packages/TrackerMillepedeAlignment/MakeMilleFiles.cc",
    "tier2": "offline/packages/trackbase/ClusterErrorPara.cc",
    "both": "offline/packages/TrackerMillepedeAlignment/AlignmentDefs.h",
    "outside": "offline/packages/tpc/TpcClusterizer.cc",
}


def git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t",
         "-c", "commit.gpgSign=false", *args],
        cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo, message, *names, date="2026-10-01T12:00:00"):
    for name in names:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.read_text() + message + "\n"
                        if path.exists() else message + "\n")
        git(repo, "add", name)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t",
                    "-c", "commit.gpgSign=false", "commit", "-q", "-m",
                    message], cwd=repo, check=True,
                   env={**os.environ, "GIT_AUTHOR_DATE": date,
                        "GIT_COMMITTER_DATE": date})
    return git(repo, "rev-parse", "--short", "HEAD")


@pytest.fixture
def scoped_repo(tmp_path):
    repo = tmp_path / "coresoftware"
    repo.mkdir()
    git(repo, "init", "-q")
    base = commit(repo, "base", *FILES.values(), date="2026-01-01T12:00:00")
    hashes = {
        "outside": commit(repo, "tpc change", FILES["outside"]),
        "tier2": commit(repo, "error change", FILES["tier2"]),
        "tier1": commit(repo, "ntp change", FILES["tier1"]),
        "both": commit(repo, "labels and errors", FILES["both"],
                       FILES["tier2"]),
    }
    return repo, base, hashes


@pytest.mark.parametrize("revision", ["range", "window"])
def test_commits_are_split_by_tier(scoped_repo, revision):
    repo, base, hashes = scoped_repo
    rev = ({"from": base, "to": "HEAD"} if revision == "range"
           else {"since": "2026-06-01", "until": "now"})
    found = ce.traced_commits(repo, rev)
    tier1 = [item["commit"] for item in found["tier 1"]]
    tier2 = [item["commit"] for item in found["tier 2"]]
    assert tier1 == [hashes["both"], hashes["tier1"]]       # newest first
    assert tier2 == [hashes["tier2"]]                       # no duplicate
    assert hashes["outside"] not in tier1 + tier2
    both = found["tier 1"][0]
    assert sorted(both["files"]) == [FILES["both"]]         # tier-1 files only
    assert both["subject"] == "labels and errors"


def test_window_end_excludes_later_commits(scoped_repo):
    repo, _, _ = scoped_repo
    found = ce.traced_commits(repo, {"since": "2025-01-01",
                                     "until": "2026-06-01"})
    assert [item["subject"] for item in found["tier 1"]] == ["base"]
    assert found["tier 2"] == []


def test_request_lists_scope_commits_and_not_found_rule(scoped_repo):
    repo, base, hashes = scoped_repo
    text = ce.build_request({"id": "F1"}, {"from": base, "to": "HEAD"}, {},
                            repo)
    assert "## Scope and commits along the MakeMilleFiles chain" in text
    assert f"- {hashes['tier1']} " in text and f"- {hashes['tier2']} " in text
    assert hashes["outside"] not in text
    assert "offline/packages/TrackerMillepedeAlignment" in text
    assert ce.NOT_FOUND in ce.EXPERT_PROMPT
    assert "{not_found}" not in ce.EXPERT_PROMPT


def test_bad_revision_gives_a_note_not_a_crash(scoped_repo):
    repo, _, _ = scoped_repo
    text = ce.traced_commits_section(repo, {"from": "nope", "to": "HEAD"})
    assert "could not be made" in text


def test_scope_paths_exist_in_the_real_checkout():
    if not (ce.DEFAULT_REPO / ".git").exists():
        pytest.skip("no coresoftware checkout")
    missing = [path for entries in ce.TRACE_SCOPE.values()
               for path, _ in entries if not (ce.DEFAULT_REPO / path).exists()]
    assert missing == []


def test_config_scope_paths_exist_in_the_real_checkout():
    if not (ce.DEFAULT_REPO / ".git").exists():
        pytest.skip("no coresoftware checkout")
    if not (ce.DEFAULT_REPO / "offline/packages/tpctrackreco").exists():
        pytest.skip("coresoftware checkout older than the tier 3 packages")
    missing = [path for entries in ce.CONFIG_SCOPE.values()
               for path, _ in entries if not (ce.DEFAULT_REPO / path).exists()]
    assert missing == []


def test_set_configuration(tmp_path):
    config = tmp_path / "config.md"
    config.write_text("FLAG_A=0 vs FLAG_A=1\n")
    same = {"from": "abc", "to": "abc"}
    assert "pass --config-diff" in ce.set_configuration(dict(same), {}, None)
    assert "not found" in ce.set_configuration(dict(same), {},
                                               tmp_path / "missing.md")
    request = {}
    assert ce.set_configuration(same, request, config) is None
    assert same["mode"] == "configuration"
    assert request[ce.CONFIGURATION_KEY] == "FLAG_A=0 vs FLAG_A=1\n"
    # Two builds: the difference is only extra information, no mode change.
    two, request = {"from": "abc", "to": "def"}, {}
    assert ce.set_configuration(two, request, config) is None
    assert "mode" not in two and ce.CONFIGURATION_KEY in request
    window = {"since": "2026-06-01", "until": "now"}
    assert ce.set_configuration(window, {}, None) is None


def test_configuration_request_has_tier_3_and_no_commit_list(scoped_repo):
    repo, base, hashes = scoped_repo
    finding = {"id": "F1",
               ce.CONFIGURATION_KEY: "# Chains\nFLAG_A=0 vs FLAG_A=1"}
    revision = {"from": "HEAD", "to": "HEAD", "mode": "configuration"}
    text = ce.build_request(finding, revision, {}, repo)
    assert "## Configuration difference" in text
    assert "FLAG_A=0 vs FLAG_A=1" in text
    assert "\n### Chains\n" in text                         # heading demoted
    assert "### Tier 3 paths" in text
    assert "`offline/packages/tpctrackreco`" in text
    assert "## Scope and commits along" not in text
    assert not any(f"- {short} " in text for short in hashes.values())
    # The difference is a section of its own, not part of the finding JSON.
    finding_json = text.split("## Versions to compare")[0]
    assert ce.CONFIGURATION_KEY not in finding_json


def test_prompt_follows_the_mode():
    configuration = {"from": "a", "to": "a", "mode": "configuration"}
    assert ce.expert_prompt(configuration) is ce.CONFIG_PROMPT
    assert ce.expert_prompt({"from": "a", "to": "b"}) is ce.EXPERT_PROMPT
    command = ce.claude_command("claude", "m", "high", configuration=True)
    assert command[-1] == ce.CONFIG_PROMPT
    assert ce.claude_command("claude", "m", "high")[-1] == ce.EXPERT_PROMPT
    assert ce.CONFIG_NOT_FOUND in ce.CONFIG_PROMPT
    assert "{not_found}" not in ce.CONFIG_PROMPT
    # Tier 3 local changes are kept only in configuration mode.
    diff = ("diff --git a/offline/packages/trackreco/PHCASeeding.cc "
            "b/offline/packages/trackreco/PHCASeeding.cc\n+change\n")
    assert ce.filter_diff(diff)[0] == ""
    assert "+change" in ce.filter_diff(diff, with_config=True)[0]
