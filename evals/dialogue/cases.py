"""Load and check the expert dialogue eval cases.

The real cases are the evaluation set and stay local (cases.json and
PROPOSED_CASES.md are git-ignored); cases.example.json shows the format
with made-up content. File layout:

{
  "coresoftware_revision": "<full hash>",   # optional; needed only for
                                            # full cases (default: the
                                            # coresoftware expert file's)
  "cases": [
    # a case of the coresoftware expert eval, reused as it is
    {"from_coresoftware": "<id in evals/coresoftware_expert/cases.json>",
     "status": "draft" | "approved"},
    # a case of its own, in the coresoftware expert eval format
    # (evals/coresoftware_expert/cases.py)
    {"id": "...", "status": ..., "kind": "code" | "null", "request": {...},
     "revision": {...}, "labels": {...}, "expected_commits": [...],
     "signature": ..., "why": "..."}
  ]
}

A reused case is approved for this eval by its own "status" here; an
approved reference must also be approved in the coresoftware expert file
(the reviewer already agreed its expected commit there). Only "request", "revision"
and "labels" are sent to the agents. The git checks are in
run_eval.py --self-test.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from evals.coresoftware_expert import cases as coresoftware_cases

HERE = Path(__file__).resolve().parent
CASES_FILE = HERE / "cases.json"
EXAMPLE_FILE = HERE / "cases.example.json"
REFERENCE_KEY = "from_coresoftware"
# A case id names its work folder (runs/<variant>/work/<id>_rep<k>), so it
# must be a plain name: no path separators, no leading dot.
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def resolve(data: dict, coresoftware: dict | None) -> tuple[dict, list[str]]:
    """The dialogue file with every reference replaced by its case, and
    the reference problems found on the way."""
    problems, resolved = [], []
    by_id = {case.get("id"): case
             for case in (coresoftware or {}).get("cases", [])}
    for entry in data.get("cases") or []:
        if REFERENCE_KEY not in entry:
            resolved.append({**copy.deepcopy(entry), "source": "dialogue"})
            continue
        name = entry[REFERENCE_KEY]
        where = f"reference {name!r}"
        if coresoftware is None:
            problems.append(f"{where}: no coresoftware expert cases file")
            continue
        if name not in by_id:
            problems.append(f"{where}: not in the coresoftware expert cases")
            continue
        if (entry.get("status") == "approved"
                and by_id[name].get("status") != "approved"):
            problems.append(f"{where}: approved here but not in the "
                            "coresoftware expert cases")
        resolved.append({**copy.deepcopy(by_id[name]),
                         "status": entry.get("status"),
                         "source": "coresoftware"})
    revision = (data.get("coresoftware_revision")
                or (coresoftware or {}).get("coresoftware_revision"))
    return {"coresoftware_revision": revision, "cases": resolved}, problems


def load_cases(path: Path = CASES_FILE,
               coresoftware_file: Path = coresoftware_cases.CASES_FILE
               ) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. The cases are local only: copy "
            f"{EXAMPLE_FILE.name} to {path.name} and replace the made-up "
            "examples, or pass --cases-file.")
    data = json.loads(path.read_text())
    coresoftware = None
    if any(REFERENCE_KEY in entry for entry in data.get("cases") or []):
        coresoftware = coresoftware_cases.load_cases(coresoftware_file)
    merged, problems = resolve(data, coresoftware)
    problems += [f"case id {case.get('id')!r}: use letters, digits, '.', '_' "
                 "and '-' only (it names a folder)"
                 for case in merged["cases"]
                 if not SAFE_ID.match(str(case.get("id", "")))]
    if merged["cases"]:
        problems += coresoftware_cases.problems_in(merged)
    elif not problems:
        problems.append("no cases")
    if problems:
        raise ValueError(f"{path}:\n  " + "\n  ".join(problems))
    return merged
