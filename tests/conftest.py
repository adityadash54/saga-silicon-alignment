"""Shared fixtures: synthetic comparison outputs and a scratch git repository."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def scratch_clones_dir(tmp_path, monkeypatch):
    """Range clones go to a temporary folder, never to runs/_clones."""
    from stdiag import paths
    clones = tmp_path / "range_clones"
    monkeypatch.setattr(paths, "CLONES_DIR", clones)
    monkeypatch.setenv("STDIAG_CLONES_DIR", str(clones))
    return clones


def run_module(module: str, *args: str, cwd: Path | None = None,
               env: dict[str, str] | None = None,
               check: bool = True) -> subprocess.CompletedProcess | str:
    """Run `python -m module`; return stdout, or the whole result with
    check=False."""
    result = subprocess.run(
        [sys.executable, "-m", module, *args], cwd=cwd or REPO_ROOT,
        capture_output=True, text=True,
        env={"PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1",
             "PATH": "/usr/bin:/bin", **(env or {})})
    if not check:
        return result
    assert result.returncode == 0, result.stderr
    return result.stdout


ETA_EDGES = [-1.5 + 3.0 * edge / 14 for edge in range(15)]
PT_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 3.0, 5.5]


def binned_vertex_table(label: str, eta_counts: list[float],
                        pt_counts: list[float], with_bin_columns: bool = True):
    """A fit table with only VERTEX dca_xy/dca_z rows in bins of eta (14)
    and pT (10), as plot_fits_overlaid_stavechip.C writes them: every fit ok,
    mu = 0, so only the entries test can fire."""
    import pandas as pd

    rows = []
    for variable, counts, edges in (("eta", eta_counts, ETA_EDGES),
                                    ("pt", pt_counts, PT_EDGES)):
        for chip, entries in enumerate(counts):
            for coord in ("dca_xy", "dca_z"):
                row = {"label": label, "listfile": f"list_{label}.txt",
                       "detector": "VERTEX", "layer": -1, "stave": -1,
                       "chip": chip, "coord": f"{coord}_vs_{variable}",
                       "entries": entries, "entries_in_fit_window": entries,
                       "populated_bins": 50, "fit_status": "ok", "mu_mm": 0.0,
                       "mu_err_mm": 0.001, "sigma_mm": 0.05,
                       "sigma_err_mm": 0.0005, "chi2": 40.0, "ndf": 45,
                       "fit_low_mm": -0.1, "fit_high_mm": 0.1}
                if with_bin_columns:
                    row.update(bin_low=edges[chip], bin_high=edges[chip + 1])
                rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture()
def binned_vertex_tables():
    """(reference, comparison): the comparison has 20% more tracks
    everywhere and loses 30% of its tracks in eta bin 0 only."""
    eta = [10000.0] * 14
    pt = [5000.0, 30000.0, 25000.0, 20000.0, 18000.0, 30000.0, 20000.0,
          20000.0, 15000.0, 1500.0]
    eta_comparison = [1.2 * count for count in eta]
    eta_comparison[0] *= 0.7
    return (binned_vertex_table("Iter0", eta, pt),
            binned_vertex_table("Iter1", eta_comparison,
                                [1.2 * count for count in pt]))


@pytest.fixture(scope="session")
def synthetic_outputs(tmp_path_factory) -> Path:
    """Synthetic fit tables (seed 20261001) compared by compare_runs."""
    out = tmp_path_factory.mktemp("synthetic")
    run_module("synthetic.make_synthetic_fit_tables", "--out-dir", str(out))
    run_module("stdiag.compare_runs", *(str(out / f"residual_fits_{label}.csv")
                                        for label in ("Iter0", "Iter1", "Iter2")),
               "--out-dir", str(out))
    return out


@pytest.fixture()
def flags_with_stave_rows(synthetic_outputs):
    """Iter0 vs Iter1 flags plus two MVTX stave rows (chip -1): a flagged one
    on a stave with flagged chips (layer 1, stave 4, rphi) and a flagged one
    on a stave without chip flags. Returns (flags, quiet stave key)."""
    import pandas as pd

    flags = pd.read_csv(synthetic_outputs / "flags_Iter0_vs_Iter1.csv",
                        dtype={"detector": str, "coord": str, "reason": str})
    keys = ["detector", "layer", "stave", "coord"]
    mvtx = flags.loc[flags["detector"] == "MVTX"]
    quiet = (mvtx.groupby(keys)["flagged"].sum()
             .loc[lambda counts: counts == 0].index[0])
    rows = []
    for key, delta in (((("MVTX", 1, 4, "rphi")), 0.012), (quiet, 0.007)):
        row = flags.loc[(flags[keys] == key).all(axis=1)].iloc[0].copy()
        row["chip"] = -1
        row["delta_mu_mm"] = delta
        row[["comparable", "flagged", "flag_mean"]] = True
        row[["flag_width", "flag_entries"]] = False
        rows.append(row)
    return pd.concat([flags, pd.DataFrame(rows)], ignore_index=True), quiet


@pytest.fixture()
def findings_file(tmp_path, synthetic_outputs) -> Path:
    """A findings file covering two Iter1 findings, next to its flags table."""
    flags = synthetic_outputs / "flags_Iter0_vs_Iter1.csv"
    (tmp_path / flags.name).write_bytes(flags.read_bytes())
    findings = {
        "reference": {"label": "Iter0", "listfile": "ntuple_list1.txt"},
        "comparison": {"label": "Iter1", "listfile": "ntuple_list2.txt"},
        "source": {"flags": flags.name}, "validation": {"passed": True},
        "findings": [
            {"id": "F1", "group": "A", "priority": 1,
             "title": "MVTX L1 stave 4 r-phi shift",
             "entries": [{"detector": "MVTX", "layer": 1, "stave": 4,
                          "chip": chip, "coord": "rphi"} for chip in range(9)]},
            {"id": "F2", "group": "C", "priority": 2,
             "title": "MVTX L0 stave 2 chip 5 wider",
             "entries": [{"detector": "MVTX", "layer": 0, "stave": 2,
                          "chip": 5, "coord": coord}
                         for coord in ("rphi", "z")]},
        ],
    }
    path = tmp_path / "findings_Iter0_vs_Iter1.json"
    path.write_text(json.dumps(findings))
    return path


@pytest.fixture()
def git_repo(tmp_path) -> tuple[Path, list[str]]:
    """A scratch git repository with two commits."""
    repo = tmp_path / "repo"
    repo.mkdir()
    commits = []
    for index in range(2):
        (repo / "file.txt").write_text(f"version {index}\n")
        for command in (["git", "init", "-q"] if index == 0 else [],
                        ["git", "add", "file.txt"],
                        ["git", "-c", "user.name=t", "-c", "user.email=t@t",
                         "commit", "-q", "-m", f"commit {index}"]):
            if command:
                subprocess.run(command, cwd=repo, check=True)
        commits.append(subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, check=True,
            capture_output=True, text=True).stdout.strip())
    return repo, commits


@pytest.fixture(autouse=True)
def no_real_literature_index(monkeypatch, tmp_path):
    """Keep tests independent of a locally built literature index and of
    Ollama: the tracking expert sees no index unless a test provides one."""
    from stdiag import tracking_expert
    monkeypatch.setattr(tracking_expert, "LITERATURE_INDEX",
                        tmp_path / "no_literature_index.sqlite")
