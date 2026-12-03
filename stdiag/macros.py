"""The Fun4All macros behind each input, prepared for the experts.

sPHENIX residual files come from Fun4All macros: a steering macro (for
example Fun4All_G4_sPHENIX.C or a production macro), the common/ macros of
the sPHENIX macros repository at some commit, and often the user's own
macros of the alignment chain. Per label, labels.csv can give:

  macros_commit      sPHENIX macros commit whose common/ the run used
  steering_macro     the steering macro actually run: a local file (path
                     relative to labels.csv) or a path in the macros
                     repository (read at macros_commit)
  steering_upstream  the upstream file a local steering macro was copied
                     from (default detectors/sPHENIX/Fun4All_G4_sPHENIX.C)
  macros_local_diff  `git diff` of uncommitted edits in the macros
                     checkout the run used (path relative to labels.csv)
  alignment_macros   ';'-separated local files of the chain that produced
                     the residuals (paths relative to labels.csv)

prepare_macros() turns these into one request section (MACROS_KEY): the
diff between the two steering macros, each local steering macro against
its upstream file, the macro commits in one build but not the other (a
range clone of the macros repository, like the coresoftware one), the
local edits, and the alignment macros. It also gives the folders the
experts may read. Every difference listed is a candidate cause.
"""

from __future__ import annotations

import difflib
import re
import sys
from pathlib import Path

from stdiag.coresoftware_expert import (commit_line, logged_commits,
                                        revision_arguments)
from stdiag.range_clone import RangeCloneError, git, range_clone, resolve

DEFAULT_UPSTREAM = "detectors/sPHENIX/Fun4All_G4_sPHENIX.C"
MAX_PART_CHARS = 20000
MAX_COMMITS = 60
COLUMNS = ("macros_commit", "steering_macro", "steering_upstream",
           "macros_local_diff", "alignment_macros")

# Macro files that set up tracking and the detectors it uses; commits
# touching them are candidates.
MACRO_SCOPE = {
    "tier M": [
        ("detectors/sPHENIX/Fun4All_G4_sPHENIX.C",
         "upstream simulation steering macro: which modules and flags run"),
        ("common/GlobalVariables.C",
         "global flags (TRACKING::*, G4TRACKING::*), e.g. TRACKING::polyseed"),
        ("common/Trkr_Reco.C",
         "tracking chains: Tracking_Reco, seeding (CA, PolySeed), "
         "matching, fit, vertexing and their settings"),
        ("common/Trkr_RecoInit.C", "TrackingInit: geometry, ACTS, alignment"),
        ("common/Trkr_Clustering.C",
         "MVTX/INTT/TPC/TPOT clustering and their settings"),
        ("common/Trkr_TpcReadoutInit.C", "TPC readout setup"),
        ("common/Trkr_TruthReco.C", "truth seeding and truth tracks"),
        ("common/G4_TrkrSimulation.C",
         "MVTX/INTT/TPC/TPOT simulation and digitisation"),
        ("common/G4_TrkrVariables.C", "tracker simulation variables"),
        ("common/G4_Magnet.C", "magnetic field map and scale"),
        ("common/G4_Global.C", "global vertexing"),
        ("common/G4_Input.C", "event generators and beam parameters"),
        ("common/G4_Production.C", "DST output"),
        ("TrackingProduction", "production steering macros for tracking"),
    ],
}


class MacrosError(RuntimeError):
    pass


def scope_paths() -> list[str]:
    return [path for entries in MACRO_SCOPE.values() for path, _ in entries]


def cap(text: str, limit: int = MAX_PART_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... cut at {limit} characters\n"


def unified(old: str, new: str, old_name: str, new_name: str) -> str:
    return "".join(difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True),
        old_name, new_name))


def show(repo: Path, commit: str, path: str) -> str | None:
    result = git(repo, "show", f"{commit}:{path}", check=False)
    return result.stdout if result.returncode == 0 else None


def local_file(base: Path, name: str) -> Path:
    path = Path(name).expanduser()
    return path if path.is_absolute() else base / path


def side_inputs(row: dict, base: Path, label: str, repo: Path,
                commit_override: str | None) -> dict:
    """One label's macros: commit, steering macro, local diff, alignment
    macros, read from labels.csv (files relative to base)."""
    row = row or {}
    side = {"label": label,
            "commit": (commit_override or row.get("macros_commit")
                       or "").strip()}
    steering = (row.get("steering_macro") or "").strip()
    upstream = (row.get("steering_upstream") or "").strip()
    side["steering"] = None
    if steering:
        path = local_file(base, steering)
        if path.is_file():
            side["steering"] = {"name": steering, "local": str(path.resolve()),
                                "text": path.read_text(errors="replace"),
                                "upstream": upstream or DEFAULT_UPSTREAM}
        elif side["commit"] and repo.is_dir():
            text = show(repo, side["commit"], steering)
            if text is None:
                raise MacrosError(
                    f"steering_macro of '{label}' is neither a file next to "
                    f"labels.csv ({path}) nor {steering} at macros commit "
                    f"{side['commit']}")
            side["steering"] = {"name": steering, "local": None,
                                "text": text, "upstream": None}
        else:
            raise MacrosError(f"steering_macro of '{label}' not found: {path}")
    diff_name = (row.get("macros_local_diff") or "").strip()
    side["local_diff"] = None
    if diff_name:
        path = local_file(base, diff_name)
        if not path.is_file():
            raise MacrosError(
                f"macros_local_diff of '{label}' not found: {path}")
        side["local_diff"] = path.read_text(errors="replace")
    side["alignment"] = []
    for name in filter(None, (part.strip() for part in
                              (row.get("alignment_macros") or "").split(";"))):
        path = local_file(base, name)
        if not path.is_file():
            raise MacrosError(
                f"alignment_macros file of '{label}' not found: {path}")
        side["alignment"].append({"name": name, "local": str(path.resolve()),
                                  "text": path.read_text(errors="replace")})
    return side


def given(side: dict) -> bool:
    return bool(side["commit"] or side["steering"] or side["local_diff"]
                or side["alignment"])


def macro_commits(clone: Path, from_rev: str, to_rev: str
                  ) -> tuple[list[dict], str]:
    """Tier M commits in one build but not the other, and their diffs."""
    found = logged_commits(clone, revision_arguments(
        {"from": from_rev, "to": to_rev}), scope_paths())
    diffs = []
    for item in found[:MAX_COMMITS]:
        diff = git(clone, "show", "--format=%h %ad %an: %s", "--date=short",
                   item["commit"], "--", *scope_paths(), check=False).stdout
        diffs.append(diff)
    return found, cap("\n".join(diffs), 3 * MAX_PART_CHARS)


def steering_section(reference: dict, comparison: dict, repo: Path
                     ) -> tuple[list[str], bool]:
    lines, differs = [], False
    ref_steer, comp_steer = reference["steering"], comparison["steering"]
    if ref_steer and comp_steer:
        diff = unified(ref_steer["text"], comp_steer["text"],
                       f"{reference['label']}: {ref_steer['name']}",
                       f"{comparison['label']}: {comp_steer['name']}")
        differs = bool(diff)
        lines.append("### Steering macros: reference vs comparison")
        lines.append(f"```diff\n{cap(diff)}```" if diff
                     else "Identical.")
    for side in (reference, comparison):
        steer = side["steering"]
        if not (steer and steer["local"]):
            continue
        lines.append(f"\n### {side['label']}: steering macro "
                     f"{steer['name']} vs upstream {steer['upstream']}"
                     + (f" at macros {side['commit']}" if side["commit"]
                        else ""))
        upstream = (show(repo, side["commit"], steer["upstream"])
                    if side["commit"] and repo.is_dir() else None)
        if upstream is None:
            lines.append("Upstream file not available (no macros_commit, or "
                         "the file is not at that commit).")
            continue
        diff = unified(upstream, steer["text"],
                       f"upstream {steer['upstream']}", steer["name"])
        lines.append("Local customisations of the upstream macro (also "
                     "shows upstream changes the copy does not have):")
        lines.append(f"```diff\n{cap(diff)}```" if diff else "Identical.")
    return lines, differs


def alignment_section(reference: dict, comparison: dict
                      ) -> tuple[list[str], bool]:
    ref_files = {Path(item["name"]).name: item for item in reference["alignment"]}
    comp_files = {Path(item["name"]).name: item
                  for item in comparison["alignment"]}
    if not ref_files and not comp_files:
        return [], False
    lines = ["\n### Alignment macros (the chain that produced the residuals)"]
    differs = False
    for name in sorted(set(ref_files) | set(comp_files)):
        ref_item, comp_item = ref_files.get(name), comp_files.get(name)
        if ref_item and comp_item:
            diff = unified(ref_item["text"], comp_item["text"],
                           f"{reference['label']}: {ref_item['name']}",
                           f"{comparison['label']}: {comp_item['name']}")
            if diff:
                differs = True
                lines.append(f"- {name}: differs between the inputs\n"
                             f"```diff\n{cap(diff)}```")
            else:
                lines.append(f"- {name}: identical for both inputs; read it "
                             f"at {comp_item['local']}")
        else:
            differs = True
            item = ref_item or comp_item
            owner = reference if ref_item else comparison
            lines.append(f"- {name}: only in {owner['label']}; read it at "
                         f"{item['local']}")
    return lines, differs


def comparison_or_reference(sides: list[dict], side: dict) -> dict:
    """The other side of the two."""
    return sides[1] if side is sides[0] else sides[0]


INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)


def missing_includes(sides: list[dict], repo: Path) -> dict[str, list[str]]:
    """Quoted #includes of the local macros (steering and alignment) whose
    file (by name) is not among the provided local macros, nor (for a
    local steering macro) next to its upstream file at the macros commit."""
    provided = {Path(item["name"]).name for side in sides
                for item in side["alignment"]}
    provided |= {Path(side["steering"]["name"]).name for side in sides
                 if side["steering"]}
    missing: dict[str, list[str]] = {}
    for side in sides:
        steering = side["steering"] if (side["steering"]
                                        and side["steering"]["local"]) else None
        files = side["alignment"] + ([steering] if steering else [])
        for item in files:
            for include in INCLUDE.findall(item["text"]):
                if Path(include).name in provided:
                    continue
                if (item is steering and side["commit"] and repo.is_dir()
                        and not Path(include).is_absolute()
                        and show(repo, side["commit"], str(
                            Path(steering["upstream"]).parent / include))
                        is not None):
                    continue
                users = missing.setdefault(include, [])
                name = Path(item["name"]).name
                if name not in users:
                    users.append(name)
    return missing


def prepare_macros(labels: dict, labels_dir: Path, reference: str,
                   comparison: str, repo: Path, clones_dir: Path,
                   from_rev: str | None = None,
                   to_rev: str | None = None) -> dict | None:
    """The macros request part, or None when no label gives macros.

    Returns {"section": Markdown, "clone": path or None, "read_dirs":
    [...], "differs": bool}. Raises MacrosError for missing inputs.
    """
    repo = Path(repo)
    if bool(from_rev) != bool(to_rev):
        raise MacrosError("give both --macros-from and --macros-to")
    sides = [side_inputs(labels.get(label, {}), labels_dir, label, repo,
                         override)
             for label, override in ((reference, from_rev),
                                     (comparison, to_rev))]
    ref_side, comp_side = sides
    if not any(given(side) for side in sides):
        return None
    if bool(ref_side["commit"]) != bool(comp_side["commit"]):
        raise MacrosError("macros_commit is given for one label only; give "
                          "it for both (or --macros-from/--macros-to)")

    clone, differs = None, False
    lines = ["## Fun4All macros of the inputs",
             "Candidate causes, like coresoftware commits: the macro commits "
             "below (tier M), each label's steering macro and local macro "
             "edits, and differences in the alignment macros.", "",
             "| label | macros commit | steering macro | local edits | "
             "alignment macros |", "|---|---|---|---|---|"]
    for side in sides:
        steer = side["steering"]
        lines.append(
            f"| {side['label']} | {side['commit'] or 'unknown'} | "
            + (f"{steer['name']} ({'local copy of ' + steer['upstream'] if steer['local'] else 'macros repository'})"
               if steer else "unknown")
            + f" | {'yes' if side['local_diff'] else 'none given'} | "
            + (", ".join(item["name"] for item in side["alignment"])
               or "none given") + " |")

    if ref_side["commit"]:
        if not repo.is_dir():
            raise MacrosError(f"macros repository not found: {repo} "
                              "(set STDIAG_MACROS or --macros-repo)")
        for side in sides:
            full = resolve(repo, side["commit"])
            if full is None:
                raise MacrosError(f"'{side['commit']}' is not a commit in "
                                  f"{repo}; git fetch first")
            side["commit"] = full[:12]
        try:
            clone = range_clone(repo, ref_side["commit"], comp_side["commit"],
                                Path(clones_dir) / "macros", later=False)
        except RangeCloneError as error:
            raise MacrosError(str(error)) from error
        found, diffs = macro_commits(clone, ref_side["commit"],
                                     comp_side["commit"])
        differs |= bool(found) or ref_side["commit"] != comp_side["commit"]
        lines += ["", f"Macros repository clone (read-only): {clone}. Its "
                  "work tree is the comparison's macros commit; refs "
                  "`reference` and `comparison` point to the two commits; "
                  "history both share is cut. Read it with Read/Grep, and "
                  f"use `git -C {clone} log|show|diff|blame ...`.",
                  "\n### Macro scope (tier M)"]
        lines += [f"- `{path}`: {reason}" for path, reason
                  in MACRO_SCOPE["tier M"]]
        lines.append(f"\n### Macro commits in one build but not the other "
                     f"(tier M; {len(found)}, newest first)")
        lines += ([commit_line(item) for item in found[:MAX_COMMITS]]
                  or ["None (same macros commit, or no tier M changes)."])
        if found:
            lines.append(f"```diff\n{diffs}```")

    steering_lines, steering_differs = steering_section(ref_side, comp_side,
                                                        repo)
    lines += [""] + steering_lines
    differs |= steering_differs
    given_steering = [side for side in sides if side["steering"]]
    if len(given_steering) == 1:
        known = given_steering[0]
        unknown = comparison_or_reference(sides, known)
        print(f"WARNING: steering_macro is given for '{known['label']}' but "
              f"not for '{unknown['label']}'; the steering macros cannot be "
              "compared (the request says so).", file=sys.stderr, flush=True)
        lines.append(
            f"\n### Steering macro of {unknown['label']} unknown\n"
            f"Only {known['label']}'s steering macro was given, so the two "
            "cannot be compared. Unknown is not the same as identical: do "
            f"not assume {unknown['label']} ran the same steering macro, "
            "flags or modules. Hypotheses that depend on it need the "
            f"reviewer to provide {unknown['label']}'s steering macro; "
            "say so as a question for the reviewer.")
    for side in sides:
        if side["local_diff"]:
            differs = True
            lines.append(f"\n### Local edits in the macros checkout of "
                         f"{side['label']} (part of that run only)\n"
                         f"```diff\n{cap(side['local_diff'])}```")
    alignment_lines, alignment_differs = alignment_section(ref_side, comp_side)
    lines += alignment_lines
    differs |= alignment_differs
    missing = missing_includes(sides, repo)
    if missing:
        lines.append("\n### Local includes not provided (content unknown)")
        lines += [f"- {include} (included by {', '.join(users)}): not "
                  "given in alignment_macros, so its content cannot be read; "
                  "do not assume it equals the upstream file of the same "
                  "name" for include, users in missing.items()]

    read_dirs = sorted({str(Path(path).parent) for side in sides
                        for path in ([side["steering"]["local"]]
                                     if side["steering"]
                                     and side["steering"]["local"] else [])
                        + [item["local"] for item in side["alignment"]]})
    if read_dirs:
        lines.append("\nLocal macro folders you may read: "
                     + ", ".join(read_dirs))
    return {"section": "\n".join(lines), "clone": str(clone) if clone else None,
            "read_dirs": read_dirs, "differs": differs}


def recorded_macros_ok(macros: dict | None) -> bool:
    """A recorded macros part whose clone still exists (or has none)."""
    if not macros:
        return False
    clone = macros.get("clone")
    return clone is None or (Path(clone) / ".git").exists()
