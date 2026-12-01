#!/usr/bin/env python3
"""Layer 3: AI triage of the flags produced by compare_runs.py.

Reads only layer-2 outputs (flags_<A>_vs_<B>.csv and summary_<A>_vs_<B>.json)
and asks Claude to group and interpret the flagged chips. The deterministic
flags are never changed; Claude only interprets them.

Backends:
  --backend api (default): Anthropic Python SDK tool runner. Claude calls the
      read-only tools below. Sends the summary JSON (labels, list-file names,
      thresholds, counts) and the per-chip fit-summary rows Claude requests.
      Credentials: ANTHROPIC_API_KEY, or a profile from `ant auth login`.
  --backend claude-code: runs the Claude Code CLI (`claude -p`) on the
      user's Claude Code login; no API key needed. The CLI cannot call Python
      tools, so their outputs (summary, flagged rows, per-stave overview of
      every layer with a flag, every row of each flagged stave,
      not-comparable rows, notable unflagged rows) are computed locally and
      sent in one prompt. It runs with no tools and no MCP connectors from an
      empty temporary directory, so it cannot read project files; other
      user-level ~/.claude settings may still load. --no-fallback is
      ignored; --effort (default high) is passed to `claude -p`.
No ROOT files, hits or tracks are read or sent by either backend. Use
--dry-run to print what would be sent without contacting anything.

Usage:
  python -m stdiag.triage_agent flags_Iter0_vs_Iter1.csv summary_Iter0_vs_Iter1.json
  python -m stdiag.triage_agent flags_Iter0_vs_Iter1.csv summary_Iter0_vs_Iter1.json --dry-run
  python -m stdiag.triage_agent flags_Iter0_vs_Iter1.csv summary_Iter0_vs_Iter1.json \
      --backend claude-code
Add --export pdf (or txt, repeatable) for a copy of the Markdown report
(stdiag/export_report.py).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import inspect
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from stdiag import agent_stream
from stdiag.agent_stream import progress, stream_claude
from stdiag.compare_runs import stave_row_mask
from stdiag.export_report import try_export
from stdiag.json_block import final_json_block

DEFAULT_MODEL = "claude-opus-5-5"
# chip is the chip/sensor id for MVTX/INTT (-1 = whole stave/ladder); for
# VERTEX rows it is the track-phi bin (coord dca_xy/dca_z: -1 = all tracks,
# 0-13 = phi bins over [-pi, pi)) or the bin of track pT, p or eta (coord
# dca_xy_vs_<v>/dca_z_vs_<v>), whose edges are bin_low/bin_high.
ROW_COLUMNS = [
    "detector", "layer", "stave", "chip", "coord", "bin_low", "bin_high",
    "comparison_status", "flag_mean", "flag_width", "flag_entries",
    "delta_mu_mm", "mu_z", "separation", "min_shift_mm", "sigma_1_mm",
    "sigma_2_mm", "sigma_rel", "sigma_rel_significance", "entries_1",
    "entries_2", "entries_rel", "entries_z", "fit_status_1", "fit_status_2",
    "reason",
]

SYSTEM_PROMPT = """\
You are assisting an sPHENIX silicon-tracking expert who is checking MVTX and \
INTT alignment and detector stability. A deterministic program has fitted the \
local residual distribution of every MVTX chip (9 per stave, layers 0-2) and \
INTT sensor (4 per ladder, layers 3-6), in local r-phi and local z, for a \
reference input and a comparison input: a core Gaussian, except for INTT z, \
where the residual is dominated by the 16 or 20 mm strip length and the fit \
is a box convolved with a Gaussian. There mu is the box centre and sigma is \
the RMS of the fitted shape, so the width test means the same for both. It \
has flagged entries using fixed criteria that you can read with \
get_comparison_summary.

MVTX and INTT rows with chip = -1 are stave rows: the same fit applied to the \
sum of all chips/sensors of that stave/ladder. They are not chips and not \
independent of the chip rows of their stave; never count them as chips. A \
single chip shifted within the core of the stave distribution moves the \
stave mean by about its share of the stave entries (about 1/9 of its shift \
for MVTX, 1/4 for INTT); a chip shifted beyond the core barely moves it. \
INTT z stave rows are only indicative.

The tables may also contain detector "VERTEX" rows: Gaussian fits to the \
track-to-vertex residuals -DCA_xy (coord "dca_xy") and -DCA_z (coord \
"dca_z"), with layer = -1 and stave = -1. These are not chips. chip = -1 is \
the distribution of all tracks; chip = 0-13 are 14 equal bins of track phi \
over [-pi, pi) (bin k covers -pi + k*2pi/14 to -pi + (k+1)*2pi/14). Track \
phi is the momentum azimuth at the point of closest approach, so a phi bin \
selects tracks through that azimuthal sector of the silicon. The phi bins \
and chip -1 use the same tracks, so they are not independent.

VERTEX rows with coord "dca_xy_vs_pt", "dca_z_vs_pt", "dca_xy_vs_p", \
"dca_z_vs_p", "dca_xy_vs_eta" or "dca_z_vs_eta" are the same -DCA fits in \
bins of track pT, momentum p (= pT cosh eta) or pseudorapidity eta: chip is \
the bin, and bin_low and bin_high are its edges (GeV/c for pT and p). Each \
bin is compared like a chip. The dca_xy and dca_z rows of a bin hold the \
same tracks, so their entries are identical and an entries change flags \
both. All variables (and the phi bins) use the same tracks, so one change \
can show up in several variables; correlated variables also move together \
(for example, losing tracks at large eta changes the pT and p mix). With \
the detector or layer entries normalization, each bin is compared as its \
share of all tracks of that coord, so a large loss in a few bins raises the \
share of every other bin by the same factor: then the bins with the largest \
|entries_rel| of the opposite sign are the real change and the uniform \
small shift of the rest is its consequence. The DCA \
width falls steeply with pT because of multiple scattering, so a width \
change confined to low pT points to material or scattering, and one at high \
pT to resolution or alignment. A -DCA_z mean that changes linearly with \
sinh eta (= cot theta, close to eta here) is what a radial offset or radius \
scale error of the silicon gives (dz = dr cot theta), whereas a z offset \
between the silicon and the vertex shifts all eta bins equally; describe \
the trend rather than single bins.

Besides the mean and width tests there is an entries test (flag_entries): \
the number of clusters on the chip (entries_1, entries_2) changed by more \
than the threshold and significantly beyond Poisson fluctuation \
(entries_rel = relative change, entries_z = significance). Depending on the \
criteria it compares raw counts or each row's share of its detector or layer \
total; with raw counts, a different number of events in the two inputs \
changes every row together. Unlike the other tests it also applies to \
not-comparable rows, and a row missing from one input counts as 0 entries, \
so a vanished stave or ladder is flagged as an entries loss of -100%.

The flags are final. Never recompute, add or remove flags. Your job is to \
interpret them using the tools, which read the comparison tables.

Group the flagged entries into:
A. Coherent stave/ladder-wide mean shifts (most chips of one stave shift in \
the same direction, and the stave row shifts with them): likely stave-level \
misalignment.
B. Isolated chip/sensor mean shifts (the stave row unchanged, or shifted by \
only about the chip's share of the entries): likely chip-level misalignment, \
or a local hardware/calibration change.
C. Width-only changes: the width test already requires a significant \
change (sigma_rel_significance above the threshold in the criteria); quote \
sigma_rel and its significance.
D. Mean and width changes together.
E. Statistics, fit or coverage issues: entries near the statistics limit or \
with suspicious fits, not-comparable entries (missing, low statistics or a \
failed fit in either input), notable-unflagged entries, and entries-only \
flags (a change in the number of clusters with no mean or width flag: for \
example a dead, masked or newly active region, or a change in acceptance).
An entries flag together with a mean shift goes in the group of the shift \
(A, B or D); mention the entries change as evidence, because clusters lost \
from the track association window can accompany a misalignment.
Also report patterns across layers, staves, coordinates and the \
not-comparable entries (for example a whole stave missing in one input). \
Use list_notable_unflagged for entries that are noteworthy but not flagged \
(significant shifts below the minimum shift, highly significant small width \
changes, low statistics); mention them, but they stay unflagged.
Put a flagged stave row in the same finding as the chips of its stave that \
show the same effect; on its own it goes in the group that fits its chips.

VERTEX entries go in their own findings, never mixed with chip entries. Put \
chip -1 and the phi bins that show the same effect in one finding. Use group \
A when most phi bins shift coherently (in dca_xy a transverse offset between \
the silicon and the vertex or beam position gives a sinusoidal shift versus \
phi that can average to almost zero in chip -1; describe its amplitude and \
phase), B for a shift in only one or two phi bins, and C, D and E as for \
chips.
For the pT, p and eta bins, keep each variable in its own findings: group A \
when most bins of the variable shift coherently or follow a smooth trend \
(quote the trend, e.g. the slope versus eta), B for one or two bins, C and \
D as for chips. Entries-only flags of these bins go in group E as a change \
in the track distribution (kinematic acceptance, track selection or \
efficiency), not alignment. If the same effect is visible in several \
variables, say so in the evidence, but put every flagged entry in exactly \
one finding.

Rules:
- Base every statement on tool output. Quote layer, stave, chip, coordinate \
and numbers. Report shifts and widths in micrometres for MVTX, INTT r-phi \
and VERTEX, and in millimetres for INTT z.
- INTT z fits use the box model above, which is newer and less tested than \
the Gaussian, so treat INTT z results as indicative only.
- The event vertex is reconstructed from tracks that include the measured \
one, which biases VERTEX residuals toward zero. A VERTEX change can come from \
the silicon alignment, the vertex finding or the beam position; do not \
attribute it to one cause.
- Refer to the inputs only by their labels. You do not know the detector \
configuration behind a label; never guess it. The user records \
configurations by hand.
- State uncertainty plainly. Do not recommend changes to detector operation; \
recommend checks.

Finish with a Markdown report (no top-level title) with these sections:
### Overview  (including the patterns across layers, staves and coordinates)
### Inspect first  (prioritised list of staves/chips with the reason)
### Likely statistical or benign
### Suggested follow-up checks

After the report, end with one fenced ```json block and nothing after it:
{"findings": [{"id": "F1", "group": "A", "title": "...", "priority": 1,
  "entries": [{"detector": "MVTX", "layer": 1, "stave": 4, "chip": "all",
  "coord": "rphi"}],
  "evidence": "the key numbers and what the pattern suggests, at most five sentences"}]}
Do not write a table of the findings in the report: the code renders the \
Grouped findings table from this block (title, group, entries, evidence).
Each entry is a selector. "layer", "stave" and "chip" may be a number, a \
list such as [2, 5], a range string such as "0-8", or "all"; "coord" may be \
one coordinate or a list such as ["rphi", "z"]. A selector with a list, a \
range or "all" stands for the FLAGGED rows of the flags table that match it \
(including the stave row, chip -1, when it is flagged); a selector with \
single values stands for exactly that row, flagged or not, so name \
unflagged entries that way. Use the fewest selectors that cover exactly \
the entries of the finding, for example {"detector": "MVTX", "layer": 1, \
"stave": "all", "chip": "all", "coord": "rphi"} for a whole flagged layer \
instead of one object per chip.
Number the ids F1, F2, ... in priority order. "group" must be exactly one \
letter: A, B, C, D or E. Every flagged entry must appear in exactly one \
finding, so selectors of different findings must not overlap. \
Not-comparable or notable-unflagged entries may form findings of their \
own, in group E.
"""


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class ComparisonData:
    """Holds the layer-2 tables that the tools read."""

    flags = pd.DataFrame()
    summary: dict = {}


def to_json(payload) -> str:
    return json.dumps(payload, default=str)


def with_entries_columns(flags: pd.DataFrame) -> pd.DataFrame:
    """Flags tables written before the entries test lack its columns, and
    those written before the binned VERTEX rows lack the bin edges."""
    defaults = {"flag_entries": False, "entries_rel": np.nan,
                "entries_z": np.nan, "bin_low": np.nan, "bin_high": np.nan}
    return flags.assign(**{column: value for column, value in defaults.items()
                           if column not in flags.columns})


def frame_rows(frame: pd.DataFrame, limit: int) -> str:
    limited = frame.head(max(limit, 0))
    rows = json.loads(limited[ROW_COLUMNS].to_json(
        orient="records", double_precision=6))
    return to_json({"total_matching": int(len(frame)),
                    "returned": len(rows), "rows": rows})


def filter_rows(detector: str = "", layer: int = -1,
                coord: str = "") -> pd.DataFrame:
    flags = ComparisonData.flags
    mask = pd.Series(True, index=flags.index)
    if detector:
        mask &= flags["detector"].str.upper() == detector.upper()
    if layer >= 0:
        mask &= flags["layer"] == layer
    if coord:
        mask &= flags["coord"] == coord
    return flags.loc[mask]


def get_comparison_summary() -> str:
    """Return the comparison summary: input labels and list files, flagging
    criteria and thresholds, and flag counts per detector, layer and
    coordinate."""
    return to_json(ComparisonData.summary)


def list_flagged_chips(detector: str = "", layer: int = -1, coord: str = "",
                       limit: int = 200) -> str:
    """List flagged entries with their fit comparison metrics.

    Args:
        detector: "MVTX", "INTT" or "VERTEX"; empty for all.
        layer: Layer number 0-6; -1 for all layers (VERTEX rows have layer
            -1; select them with detector="VERTEX").
        coord: "rphi" or "z" (MVTX/INTT); "dca_xy" or "dca_z" (VERTEX phi
            bins), or "dca_xy_vs_pt", "dca_z_vs_pt", "dca_xy_vs_p",
            "dca_z_vs_p", "dca_xy_vs_eta", "dca_z_vs_eta" (VERTEX bins of
            track pT, p, eta); empty for all.
        limit: Maximum number of rows to return.
    """
    frame = filter_rows(detector, layer, coord)
    return frame_rows(frame.loc[frame["flagged"]], limit)


def get_stave_overview(detector: str = "", coord: str = "",
                       only_with_flags: bool = True, layer: int = -1) -> str:
    """Summarise each stave/ladder: comparable and flagged chip counts and the
    spread of mean shifts, to separate stave-wide shifts from single chips.
    The chip counts and shift statistics use the chip rows only; the stave
    row (chip -1) is reported separately as stave_delta_mu_mm (null if it is
    absent or not comparable) and stave_flagged. VERTEX rows form one group
    per coord (layer -1, stave -1): for dca_xy/dca_z the "chips" are chip -1
    and the 14 track-phi bins, for dca_*_vs_<v> the bins of track pT, p or
    eta; they have no stave row.

    Args:
        detector: "MVTX", "INTT" or "VERTEX"; empty for all.
        coord: "rphi" or "z" (MVTX/INTT); "dca_xy", "dca_z" or
            "dca_xy_vs_<v>", "dca_z_vs_<v>" with v = pt, p, eta (VERTEX);
            empty for all.
        only_with_flags: If true, return only staves with at least one flag
            (chip or stave row).
        layer: Layer number 0-6; -1 for all layers (VERTEX rows have layer
            -1; select them with detector="VERTEX").
    """
    keys = ["detector", "layer", "stave", "coord"]
    frame = filter_rows(detector, layer, coord)
    is_stave_row = stave_row_mask(frame)
    stave_rows = frame.loc[is_stave_row].set_index(keys)
    chips = frame.loc[~is_stave_row]
    comparable = chips.loc[chips["comparable"]]
    shifts = comparable.groupby(keys)["delta_mu_mm"]
    by_stave = chips.groupby(keys)
    overview = pd.DataFrame({
        "chips": by_stave.size(),
        "comparable": comparable.groupby(keys).size(),
        "flagged": by_stave["flagged"].sum(),
        "flag_mean": by_stave["flag_mean"].sum(),
        "flag_width": by_stave["flag_width"].sum(),
        "flag_entries": by_stave["flag_entries"].sum(),
        "median_delta_mu_mm": shifts.median(),
        "std_delta_mu_mm": shifts.std(),
        "fraction_positive_shift": shifts.apply(
            lambda values: float(np.mean(values > 0))),
        "stave_delta_mu_mm": stave_rows["delta_mu_mm"].where(
            stave_rows["comparable"]),
        "stave_flagged": stave_rows["flagged"].astype(float),
    }).fillna({"chips": 0, "comparable": 0, "flagged": 0, "flag_mean": 0,
               "flag_width": 0, "flag_entries": 0,
               "stave_flagged": 0}).reset_index()
    overview["stave_flagged"] = overview["stave_flagged"].astype(bool)
    if only_with_flags:
        overview = overview.loc[(overview["flagged"] > 0)
                                | overview["stave_flagged"]]
    overview = overview.sort_values(
        ["flagged", "stave_flagged", "detector", "layer", "stave"],
        ascending=[False, False, True, True, True])
    return to_json(json.loads(overview.to_json(orient="records",
                                               double_precision=6)))


def get_stave_rows(layer: int, stave: int) -> str:
    """Return every chip/sensor row (both coordinates) of one stave/ladder,
    including its stave row (chip -1) when the table has one. layer -1 with
    stave -1 returns every VERTEX row (chip -1, the 14 track-phi bins and the
    pT, p and eta bins, all coordinates).

    Args:
        layer: Layer number 0-6, or -1 for VERTEX.
        stave: Stave (MVTX) or ladder (INTT) number, or -1 for VERTEX.
    """
    flags = ComparisonData.flags
    frame = flags.loc[(flags["layer"] == layer) & (flags["stave"] == stave)]
    # VERTEX (-1, -1) has 98 rows with the pT, p and eta bins.
    return frame_rows(frame, 200)


def list_not_comparable(detector: str = "", limit: int = 200) -> str:
    """List entries that could not be compared (missing, low statistics or
    failed fit in either input).

    Args:
        detector: "MVTX", "INTT" or "VERTEX"; empty for all.
        limit: Maximum number of rows to return.
    """
    frame = filter_rows(detector)
    return frame_rows(frame.loc[~frame["comparable"]], limit)


NOTABLE_MU_Z = 5.0
NOTABLE_WIDTH_SIGNIFICANCE = 4.0
NOTABLE_LOW_ENTRIES = 200


def list_notable_unflagged(detector: str = "", limit: int = 200) -> str:
    """List comparable entries that are not flagged but worth knowing about:
    mean shift with z > 5 (significant but below the minimum shift), width
    change with significance > 4, or fewer than 200 entries in either input.
    The reason column says which.

    Args:
        detector: "MVTX", "INTT" or "VERTEX"; empty for all.
        limit: Maximum number of rows to return.
    """
    frame = filter_rows(detector)
    frame = frame.loc[frame["comparable"] & ~frame["flagged"]]
    significant_shift = frame["mu_z"] > NOTABLE_MU_Z
    significant_width = (frame["sigma_rel_significance"]
                         > NOTABLE_WIDTH_SIGNIFICANCE)
    low_entries = (frame[["entries_1", "entries_2"]].min(axis=1)
                   < NOTABLE_LOW_ENTRIES)
    notes = pd.DataFrame({
        f"significant shift below minimum (z > {NOTABLE_MU_Z:g})":
            significant_shift,
        f"width change significance > {NOTABLE_WIDTH_SIGNIFICANCE:g}":
            significant_width,
        f"low statistics (N < {NOTABLE_LOW_ENTRIES})": low_entries,
    })
    notable = notes.any(axis=1)
    # Built as a plain list: DataFrame.apply on an empty selection returns a
    # DataFrame in pandas >= 3, which assign() cannot store as one column.
    reasons = pd.Series(["; ".join(notes.columns[row]) for row in
                         notes.loc[notable].to_numpy()],
                        index=notes.index[notable], dtype=object)
    return frame_rows(frame.loc[notable].assign(reason=reasons), limit)


TOOL_FUNCTIONS = [get_comparison_summary, list_flagged_chips,
                  get_stave_overview, get_stave_rows, list_not_comparable,
                  list_notable_unflagged]


def user_message(summary: dict) -> str:
    reference = summary["inputs"]["reference"]["label"]
    comparison = summary["inputs"]["comparison"]["label"]
    return (f"Triage the comparison of '{comparison}' against the reference "
            f"'{reference}'. Start with get_comparison_summary, then "
            "investigate the flagged entries and write the report.")


def print_dry_run(summary: dict) -> None:
    print("=== System prompt ===\n" + SYSTEM_PROMPT)
    print("=== First user message ===\n" + user_message(summary) + "\n")
    print("=== Tools (Claude chooses which to call; outputs come from the "
          "local tables) ===")
    for function in TOOL_FUNCTIONS:
        print(f"- {function.__name__}{inspect.signature(function)}: "
              f"{inspect.getdoc(function).splitlines()[0]}")
    print("\n=== Sample tool output: get_comparison_summary() ===")
    print(get_comparison_summary())
    print("\n=== Sample tool output: list_flagged_chips(limit=5) ===")
    print(list_flagged_chips(limit=5))
    print("\nDry run only; nothing was sent.")


def run_triage(summary: dict, model: str, effort: str,
               use_fallback: bool) -> tuple[str, str]:
    import anthropic
    from anthropic import beta_tool

    request = {
        "model": model,
        "max_tokens": 16000,
        "system": SYSTEM_PROMPT,
        "tools": [beta_tool(function) for function in TOOL_FUNCTIONS],
        "messages": [{"role": "user", "content": user_message(summary)}],
        "output_config": {"effort": effort},
    }
    if use_fallback:
        # Server-side fallback reruns a safety-declined request on
        # Anthropic's recommended fallback model.
        request["betas"] = ["server-side-fallback-2026-07-01"]
        request["extra_body"] = {"fallbacks": "default"}

    client = anthropic.Anthropic()
    final_message = None
    try:
        for message in client.beta.messages.tool_runner(**request):
            final_message = message
            for block in message.content:
                if block.type == "tool_use":
                    print(f"  tool call: {block.name}"
                          f"({json.dumps(block.input)})", file=sys.stderr)
    except anthropic.AuthenticationError:
        sys.exit("ERROR: authentication failed. Set ANTHROPIC_API_KEY or run "
                 "`ant auth login`.")
    except anthropic.BadRequestError as error:
        sys.exit(f"ERROR: request rejected: {error.message} "
                 "(if it mentions fallbacks, retry with --no-fallback)")
    except anthropic.RateLimitError:
        sys.exit("ERROR: rate limited; retry later.")
    except anthropic.APIStatusError as error:
        sys.exit(f"ERROR: API error {error.status_code}: {error.message}")
    except anthropic.APIConnectionError:
        sys.exit("ERROR: could not reach the Anthropic API.")

    if final_message is None:
        sys.exit("ERROR: no response received.")
    if final_message.stop_reason == "refusal":
        sys.exit("ERROR: the request was declined; no report written.")
    if final_message.stop_reason == "max_tokens":
        print("WARNING: response hit max_tokens; the report may be "
              "truncated.", file=sys.stderr)

    text = "\n".join(block.text for block in final_message.content
                     if block.type == "text").strip()
    return text, final_message.model


OFFLINE_NOTE = """
In this run you have no tools. The outputs of the tools named above
(get_comparison_summary, list_flagged_chips, get_stave_overview for every
stave of each layer that has a flag, get_stave_rows for every stave with a
flag, list_not_comparable, list_notable_unflagged) are given in the user
message; use only that data.
"""


def build_offline_context(summary: dict) -> str:
    flags = ComparisonData.flags
    flagged_staves = (
        flags.loc[flags["flagged"], ["detector", "layer", "stave"]]
        .drop_duplicates().sort_values(["detector", "layer", "stave"]))
    flagged_layers = flagged_staves[["detector", "layer"]].drop_duplicates()
    blocks = [
        user_message(summary).replace(
            "Start with get_comparison_summary, then investigate",
            "Use the tool outputs below to investigate"),
        "## get_comparison_summary()\n" + get_comparison_summary(),
        "## list_flagged_chips(limit=2000)\n" + list_flagged_chips(limit=2000),
    ]
    # The detector filter matters for VERTEX: its layer -1 would otherwise
    # mean "all layers" and return every stave.
    blocks += [f"## get_stave_overview(detector=\"{detector}\", "
               f"only_with_flags=False, layer={layer})\n"
               + get_stave_overview(detector=detector, only_with_flags=False,
                                    layer=int(layer))
               for detector, layer in flagged_layers.itertuples(index=False)]
    blocks += [f"## get_stave_rows(layer={layer}, stave={stave})\n"
               + get_stave_rows(int(layer), int(stave))
               for _, layer, stave in flagged_staves.itertuples(index=False)]
    blocks.append("## list_not_comparable(limit=2000)\n"
                  + list_not_comparable(limit=2000))
    blocks.append("## list_notable_unflagged(limit=2000)\n"
                  + list_notable_unflagged(limit=2000))
    return "\n\n".join(blocks)


def run_triage_claude_code(summary: dict, model: str,
                           effort: str | None) -> tuple[str, str, dict]:
    claude = shutil.which("claude")
    if claude is None:
        sys.exit("ERROR: the Claude Code CLI 'claude' was not found on PATH.")

    # stream-json (with --verbose) lets agent_stream print progress while
    # the triage runs; its final event has the fields of --output-format json.
    command = [claude, "-p", "--output-format", "stream-json", "--verbose",
               "--model", model,
               "--tools", "", "--strict-mcp-config", "--no-session-persistence",
               "--system-prompt", SYSTEM_PROMPT + OFFLINE_NOTE]
    if effort is not None:
        command += ["--effort", effort]
    # An empty working directory keeps project files (and any synthetic
    # truth) out of the CLI's context.
    progress(f"triage ({model}, effort {effort or 'default'})")
    with tempfile.TemporaryDirectory() as empty_directory:
        reply = stream_claude(command, build_offline_context(summary),
                              Path(empty_directory), "triage", timeout=1800)
    text = str(reply.get("result", "")).strip()
    usage = {"models": sorted(reply.get("modelUsage") or {}),
             "effort": effort,
             "usage": reply.get("usage", {}),
             "total_cost_usd": reply.get("total_cost_usd"),
             "duration_ms": reply.get("duration_ms"),
             "num_turns": reply.get("num_turns"),
             "subtype": reply.get("subtype")}
    return text, f"{model} via Claude Code CLI", usage


# chip: chip/sensor id for MVTX/INTT (-1 = whole stave/ladder), track-phi bin
# for VERTEX rows.
ENTRY_KEYS = ["detector", "layer", "stave", "chip", "coord"]
GROUPS = {"A", "B", "C", "D", "E"}


def split_findings(triage_text: str) -> tuple[str, dict | None]:
    start, findings = final_json_block(triage_text)
    if start is None:
        return triage_text, None
    return triage_text[:start].rstrip(), findings


def as_index(value):
    """layer/stave/chip as int, so 1, "1" and 1.0 give the same key."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return int(number) if number.is_integer() else str(value)


def entry_key(values) -> tuple:
    detector, layer, stave, chip, coord = values
    return (str(detector).upper(), as_index(layer), as_index(stave),
            as_index(chip), str(coord).lower())


RANGE = re.compile(r"^\s*(-?\d+)\s*-\s*(-?\d+)\s*$")
INDEX_KEYS = ("layer", "stave", "chip")


def is_wide(value, index: bool) -> bool:
    """A selector value that stands for several rows: a list, "all" or (for
    layer/stave/chip) a range string such as "0-8"."""
    if isinstance(value, list):
        return True
    if isinstance(value, str):
        return value.strip().lower() == "all" or (
            index and RANGE.match(value) is not None)
    return False


def allowed(value, index: bool):
    """The set of values a selector field accepts; None for "all"."""
    if isinstance(value, str) and value.strip().lower() == "all":
        return None
    values: set = set()
    for item in value if isinstance(value, list) else [value]:
        match = RANGE.match(item) if index and isinstance(item, str) else None
        if match:
            low, high = sorted(int(group) for group in match.groups())
            values.update(range(low, high + 1))
        elif index:
            values.add(as_index(item))
        else:
            values.add(str(item))
    return values


def expand_entries(findings: dict | None) -> tuple[dict | None, list]:
    """Expand the selectors of each finding into the rows of the flags table.

    A selector with a list, a range or "all" in any field stands for the
    flagged rows that match it; a selector with single values is kept as
    it is (it may name an unflagged row). Returns the findings with
    expanded "entries" (the selectors as written are kept in
    "entry_selectors" when any was expanded) and the selectors that match
    no flagged row. Expanding expanded findings changes nothing.
    """
    if not findings or not isinstance(findings.get("findings"), list):
        return findings, []
    flags = ComparisonData.flags
    flagged = [entry_key(row) for row in
               flags.loc[flags["flagged"], ENTRY_KEYS].itertuples(index=False)]
    unmatched: list = []
    expanded_findings = []
    for finding in findings["findings"]:
        if not isinstance(finding, dict):
            expanded_findings.append(finding)
            continue
        selectors = finding.get("entries") or []
        entries, wide_any = [], False
        for selector in selectors:
            if not isinstance(selector, dict) or not any(
                    is_wide(selector.get(key), key in INDEX_KEYS)
                    for key in ENTRY_KEYS):
                entries.append(selector)
                continue
            wide_any = True
            accepted = [allowed(selector.get(key), key in INDEX_KEYS)
                        for key in ENTRY_KEYS]
            # Detector and coord compare case-insensitively, as in entry_key.
            for position, case in ((0, str.upper), (4, str.lower)):
                if accepted[position] is not None:
                    accepted[position] = {case(value)
                                          for value in accepted[position]}
            matches = [key for key in flagged
                       if all(values is None or part in values
                              for part, values in zip(key, accepted))]
            if not matches:
                unmatched.append(selector)
            entries += [dict(zip(ENTRY_KEYS, key)) for key in matches]
        if wide_any:
            finding = {**finding, "entries": entries,
                       "entry_selectors": selectors}
        expanded_findings.append(finding)
    return {**findings, "findings": expanded_findings}, unmatched


def validate_findings(findings: dict | None) -> dict:
    if not findings or not isinstance(findings.get("findings"), list):
        return {"passed": False,
                "problem": "no findings JSON block in the response"}

    findings, unmatched = expand_entries(findings)
    flags = ComparisonData.flags
    known = {entry_key(row)
             for row in flags[ENTRY_KEYS].itertuples(index=False)}
    flagged = {entry_key(row) for row in
               flags.loc[flags["flagged"], ENTRY_KEYS].itertuples(index=False)}
    assigned: dict[tuple, list[str]] = {}
    unknown = []
    for finding in findings["findings"]:
        for entry in finding.get("entries", []):
            key = entry_key(entry.get(column) for column in ENTRY_KEYS)
            if key not in known:
                unknown.append(list(key))
            assigned.setdefault(key, []).append(str(finding.get("id")))
    # Range/list/"all" selectors that matched no flagged row.
    unknown += unmatched

    invalid_groups = [f"{finding.get('id')}: {finding.get('group')!r}"
                      for finding in findings["findings"]
                      if finding.get("group") not in GROUPS]
    unassigned = sorted(flagged - assigned.keys())
    duplicated = {" ".join(map(str, key)): ids
                  for key, ids in assigned.items()
                  if key in flagged and len(ids) > 1}
    return {"passed": (not unassigned and not unknown and not invalid_groups
                       and not duplicated),
            "unassigned_flagged": [list(key) for key in unassigned],
            "unknown_entries": unknown,
            "invalid_groups": invalid_groups,
            "flagged_in_several_findings": duplicated}


def validation_line(findings_name: str, validation: dict) -> str:
    if validation["passed"]:
        return f"Structured findings: {findings_name}, validation passed."
    if "problem" in validation:
        return (f"Structured findings: {findings_name}, validation FAILED: "
                f"{validation['problem']}.")
    return (f"Structured findings: {findings_name}, validation FAILED: "
            f"{len(validation['unassigned_flagged'])} flagged entries not in "
            f"any finding, {len(validation['unknown_entries'])} unknown "
            f"entries, {len(validation.get('invalid_groups', []))} findings "
            "with a group other than A-E, "
            f"{len(validation.get('flagged_in_several_findings', {}))} "
            "flagged entries in more than one finding.")


# Short names of the groups defined in SYSTEM_PROMPT.
GROUP_NAMES = {"A": "Coherent stave/ladder-wide mean shift",
               "B": "Isolated chip/sensor mean shift",
               "C": "Width-only change",
               "D": "Mean and width change",
               "E": "Statistics, fit or coverage issue"}


def compress(numbers) -> str:
    """Sorted numbers as ranges: [0, 1, 2, 5] -> "0-2, 5"."""
    # Numbers first in order; anything else (a malformed value) after them.
    values = sorted(set(numbers), key=lambda value: (
        (1, 0, str(value)) if isinstance(value, str) else (0, value, "")))
    parts: list[str] = []
    start = previous = None
    for value in values + [None]:
        if (isinstance(value, int) and isinstance(previous, int)
                and value == previous + 1):
            previous = value
            continue
        if start is not None:
            parts.append(str(start) if start == previous
                         else f"{start}-{previous}")
        start = previous = value
    return ", ".join(parts)


def describe(detector: str, layer, stave, chips: str, coords: str) -> str:
    """One selector or group of entries in words, e.g.
    "MVTX L1 stave 4, chips 0-8, rphi"."""
    layer, stave, chips = str(layer), str(stave), str(chips)
    if detector == "VERTEX":
        bins = "all tracks" if chips == "-1" else f"bins {chips}"
        return f"VERTEX {coords}, {bins}"
    def several(word: str, values: str) -> str:
        """'chip 5' but 'chips 0-8' and 'chips 2, 5'."""
        plural = "," in values or re.search(r"\d\s*-\s*\d", values)
        return f"{word}{'s' if plural else ''} {values}"

    stave_word, chip_word = (("ladder", "sensor") if detector == "INTT"
                             else ("stave", "chip"))
    layer_text = "all layers" if layer == "all" else f"L{layer}"
    stave_text = (f"all {stave_word}s" if stave == "all"
                  else several(stave_word, stave))
    chip_text = {"all": f"all {chip_word}s",
                 "-1": f"{stave_word} row"}.get(chips,
                                                several(chip_word, chips))
    return f"{detector} {layer_text} {stave_text}, {chip_text}, {coords}"


def describe_entries(finding: dict) -> str:
    """The entries of a finding in words: selectors as the model wrote
    them, single entries grouped by stave with their chips compressed."""
    def text(value) -> str:
        if isinstance(value, list):
            return ", ".join(str(item) for item in value)
        return "all" if str(value).strip().lower() == "all" else str(value)

    selectors = finding.get("entry_selectors") or finding.get("entries") or []
    parts, singles = [], {}
    for selector in selectors:
        if not isinstance(selector, dict):
            continue
        if any(is_wide(selector.get(key), key in INDEX_KEYS)
               for key in ENTRY_KEYS):
            parts.append(describe(str(selector.get("detector")).upper(),
                                  text(selector.get("layer")),
                                  text(selector.get("stave")),
                                  text(selector.get("chip")),
                                  text(selector.get("coord"))))
            continue
        detector, layer, stave, chip, coord = entry_key(
            selector.get(key) for key in ENTRY_KEYS)
        singles.setdefault((detector, layer, stave, coord), set()).add(chip)
    # Staves with the same chips in several coordinates share one line.
    coords: dict[tuple, list[str]] = {}
    for (detector, layer, stave, coord), chips in singles.items():
        coords.setdefault((detector, layer, stave, compress(chips)),
                          []).append(coord)
    parts += [describe(detector, layer, stave, chips, ", ".join(coord_list))
              for (detector, layer, stave, chips), coord_list
              in coords.items()]
    count = len(finding.get("entries") or [])
    return "; ".join(parts) + f" ({count} entr{'y' if count == 1 else 'ies'})"


def grouped_findings_table(findings: dict | None) -> str:
    """The Grouped findings section, rendered from the findings block."""
    rows = [finding for finding in (findings or {}).get("findings") or []
            if isinstance(finding, dict)]
    if not rows:
        return ("### Grouped findings\n\nNo structured findings; see the "
                "validation line above.")

    def cell(value) -> str:
        return str(value).replace("|", "\\|").replace("\n", "<br>").strip()

    lines = ["### Grouped findings", "",
             "| Finding | Group | Entries | Evidence |", "|---|---|---|---|"]
    for finding in rows:
        group = finding.get("group")
        lines.append("| " + " | ".join(cell(value) for value in (
            f"{finding.get('id')}: {finding.get('title', '')}",
            f"{group}. {GROUP_NAMES.get(group, 'unknown group')}",
            describe_entries(finding),
            finding.get("evidence", ""))) + " |")
    return "\n".join(lines)


def with_findings_table(triage_text: str, findings: dict | None) -> str:
    """Insert the Grouped findings table before "### Inspect first", or at
    the end when the report has no such section."""
    table = grouped_findings_table(findings)
    match = re.search(r"^#+\s*Inspect first", triage_text, flags=re.MULTILINE)
    if match is None:
        return triage_text.rstrip() + "\n\n" + table
    return (triage_text[:match.start()].rstrip() + "\n\n" + table + "\n\n"
            + triage_text[match.start():])


def build_report(summary: dict, flags_path: Path, summary_path: Path,
                 model: str, triage_text: str, validation_text: str,
                 findings: dict | None = None) -> str:
    reference = summary["inputs"]["reference"]
    comparison = summary["inputs"]["comparison"]
    criteria = summary["criteria"]
    counts = summary["counts"]
    generated = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    min_shift = ", ".join(f"{key} {1000.0 * value:g} um"
                          for key, value in criteria["min_shift_mm"].items())
    return "\n\n".join([
        f"# AI triage: {comparison['label']} vs {reference['label']}",
        f"Generated {generated} by triage_agent.py with {model}. The "
        "interpretation below is AI-generated from the deterministic flags of "
        "compare_runs.py; verify it against the residual plots before acting.",
        "## Inputs and detector configuration",
        "Record the detector/reconstruction configuration of each label "
        "below.",
        "| Role | Label | List file | Detector configuration (fill in) |\n"
        "|---|---|---|---|\n"
        f"| reference | {reference['label']} | {reference['listfile']} | |\n"
        f"| comparison | {comparison['label']} | {comparison['listfile']} | |",
        f"Source: {flags_path.name} (sha256 {sha256sum(flags_path)[:12]}), "
        f"{summary_path.name} (sha256 {sha256sum(summary_path)[:12]}).",
        "## Criteria",
        f"- Width: |(sigma2 - sigma1)/sigma1| > "
        f"{criteria['sigma_rel_threshold']}"
        + (f" and its significance > "
           f"{criteria['width_significance_threshold']}"
           if "width_significance_threshold" in criteria else "")
        + "\n"
        f"- Mean: |mu2 - mu1| / sqrt(dmu1^2 + dmu2^2) > "
        f"{criteria['z_threshold']} and |mu2 - mu1| > minimum shift "
        f"({min_shift})\n"
        f"- Entries ({criteria.get('entries_normalization', 'raw')}): "
        f"|a2/a1 - 1| > {criteria.get('entries_rel_threshold', 0.05)} and "
        f"z > {criteria.get('entries_z_threshold', 3.0)}\n"
        "- Flagged if width OR mean OR entries fires.",
        f"Flagged {counts['flagged']} entries, {counts['comparable']} "
        f"comparable ({counts['flag_mean']} mean, {counts['flag_width']} "
        f"width, {counts.get('flag_entries', 0)} entries, "
        f"{counts['not_comparable']} not comparable).",
        validation_text,
        "## AI triage",
        with_findings_table(triage_text, findings),
    ]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flags", type=Path, help="flags_<A>_vs_<B>.csv")
    parser.add_argument("summary", type=Path, help="summary_<A>_vs_<B>.json")
    parser.add_argument("--out", type=Path,
                        help="report path (default triage_report_<A>_vs_<B>.md "
                             "next to the flags file)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default="high",
                        choices=["low", "medium", "high", "xhigh", "max"],
                        help="default high for both backends (passed to "
                             "`claude -p` with claude-code)")
    parser.add_argument("--no-fallback", action="store_true",
                        help="disable the server-side refusal fallback")
    parser.add_argument("--backend", default="api",
                        choices=["api", "claude-code"],
                        help="api: Anthropic SDK (API key); claude-code: the "
                             "`claude -p` CLI on your Claude Code login")
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would be sent and exit")
    parser.add_argument("--usage-out", type=Path,
                        help="write the run's model, tokens, cost and time "
                             "as JSON (claude-code backend)")
    parser.add_argument("--export", action="append", choices=["txt", "pdf"],
                        help="also write the report as .txt or .pdf next to "
                             "the .md (repeatable; needs the [report] extra)")
    parser.add_argument("--quiet", action="store_true",
                        help="do not print progress to stderr while the "
                             "claude-code backend runs")
    args = parser.parse_args()
    if args.quiet:
        agent_stream.PROGRESS = False

    ComparisonData.flags = with_entries_columns(pd.read_csv(
        args.flags, dtype={"detector": str, "coord": str, "reason": str}))
    ComparisonData.summary = json.loads(args.summary.read_text())

    if args.dry_run and args.backend == "claude-code":
        print("=== System prompt ===\n" + SYSTEM_PROMPT + OFFLINE_NOTE)
        print("=== User message (complete) ===\n"
              + build_offline_context(ComparisonData.summary))
        print("\nDry run only; nothing was sent.")
        return
    if args.dry_run:
        print_dry_run(ComparisonData.summary)
        return

    if args.backend == "claude-code":
        print("Note: --no-fallback does not apply to the claude-code "
              "backend.", file=sys.stderr)
        triage_text, served_model, usage = run_triage_claude_code(
            ComparisonData.summary, args.model, args.effort)
    else:
        triage_text, served_model = run_triage(
            ComparisonData.summary, args.model, args.effort,
            not args.no_fallback)
        usage = {}
    stem = args.flags.stem.removeprefix("flags_")
    out_path = args.out or args.flags.with_name(f"triage_report_{stem}.md")
    report_text, written = split_findings(triage_text)
    validation = validate_findings(written)
    findings, _ = expand_entries(written)
    findings_path = args.flags.with_name(f"findings_{stem}.json")
    inputs = ComparisonData.summary["inputs"]
    findings_path.write_text(json.dumps({
        "reference": {key: inputs["reference"][key]
                      for key in ("label", "listfile")},
        "comparison": {key: inputs["comparison"][key]
                       for key in ("label", "listfile")},
        "source": {"flags": args.flags.name, "summary": args.summary.name,
                   "report": out_path.name},
        "model": served_model,
        "validation": validation,
        "findings": (findings or {}).get("findings", []),
    }, indent=2) + "\n")
    out_path.write_text(build_report(
        ComparisonData.summary, args.flags, args.summary, served_model,
        report_text, validation_line(findings_path.name, validation),
        findings))
    print(f"Wrote {out_path} and {findings_path}")
    try_export(out_path, args.export)
    if args.usage_out:
        args.usage_out.write_text(json.dumps(usage, indent=2) + "\n")
    if not validation["passed"]:
        print(f"WARNING: {validation_line(findings_path.name, validation)}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
