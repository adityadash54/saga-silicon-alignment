# Dialogue demo: a known coresoftware commit behind a residual shift

This demo runs the full review with a cause you know. A side branch of
coresoftware gets one commit that misaligns one MVTX stave. The fit tables
carry the matching residual signature, and the experts have to find that
commit and explain it. No ROOT, Fun4All or real data is needed.

No coresoftware code is kept in this repository: `make_branch.sh` clones
your own checkout, and `inject_change.py` inserts the demo's lines into
that clone.

There are two cases. `stave` (the default, below) is the starter check:
one commit, an obvious signature. `pcut` ([further down](#second-case-pcut-a-momentum-cut-on-p-instead-of-pt))
hides a one-word bug among a decoy and an out-of-scope commit, and its
signature has to be explained from tracking physics.

## What is injected

| Part | Content |
|---|---|
| Code (`inject_change.py`) | `offline/packages/trackbase/AlignmentTransformation.cc`: in the MVTX case, right after the sensor surface is looked up, `millepedeTranslation(2) += 0.010;` (mm) for layer 1 stave 4, plus `#include "MvtxDefs.h"` |
| Commit | One commit on branch `demo-stave-shift`, author `SAGA demo`, neutral subject `Tidy MVTX sensor transform construction` (it does not give the answer away) |
| Tables (`make_demo_tables.py`) | `Iter0` reference, `Iter1` with +10 µm local z on all 9 chips of MVTX layer 1 stave 4; widths and entries unchanged. Layer, stave and offset are read from `inject_change.py` |
| Labels (`labels.csv`) | Empty `Iter0`/`Iter1` rows, so a `labels.csv` of your real runs is never sent with the demo |

`millepedeTranslation` is a translation in global coordinates, and global z
is the stave's local z, so the code change and the table signature match
without any φ projection.

**Assumption:** the tables carry the full +10 µm. In a real rebuild the
track fit absorbs part of a sensor shift, so the measured residual shift
would be somewhat smaller. The tracking expert may point this out.

## Run it

From the repository root, with the virtual environment active:

```bash
export PYTHONPATH=$PWD
# 1. Throwaway coresoftware clone with the injected commit (no remote, never pushed)
synthetic/dialogue_demo/make_branch.sh
# paste the three lines it prints: DEMO_REPO=..., BASE=..., BRANCH=...

# 2. Fit tables and comparison (local, no AI)
python -m synthetic.dialogue_demo.make_demo_tables
D=synthetic/dialogue_demo/output; R=$D/run
python -m stdiag.compare_runs $D/residual_fits_Iter0.csv $D/residual_fits_Iter1.csv --out-dir $R

# 3. Triage (AI, about 50k tokens; sends the synthetic summary to Anthropic)
python -m stdiag.triage_agent $R/flags_*.csv $R/summary_*.json --backend claude-code --effort high

# 4. Review: the expert dialogue on the injected range
L=synthetic/dialogue_demo/labels.csv
python -m stdiag.review list $R/findings_*.json
python -m stdiag.review ask $R/findings_*.json F1 --repo $DEMO_REPO --labels $L --from $BASE --to $BRANCH --dry-run
python -m stdiag.review ask $R/findings_*.json F1 --repo $DEMO_REPO --labels $L --from $BASE --to $BRANCH --effort high
less $R/dialogue_*.md
python -m stdiag.review decide $R/findings_*.json F1 accept --note "injected commit found"

# 5. Clean up: the demo clone and its cached range clones
rm -rf "$DEMO_REPO" runs/_clones/${BASE:0:12}_${BRANCH:0:12}*
```

- `make_branch.sh` clones `$STDIAG_CORESOFTWARE` (or `./coresoftware`) at
  its current HEAD, which becomes `BASE`; uncommitted changes in your
  checkout are not cloned. Your own checkout is not changed.
- The triage and `review ask` print their progress to stderr while they
  run (each expert's git commands, file reads, notes, and a closing line
  with time and tokens). `--quiet` turns it off: `review --quiet ask ...`.
- `--repo $DEMO_REPO` points only these commands at the demo clone, so
  `STDIAG_CORESOFTWARE` (and later real reviews) are not affected.
- The clone is always `runs/_demo_coresoftware_<case>`, and every path the demo
  prints is relative to the repository root, so run the commands from
  there. Set `PYTHON=...` before `make_branch.sh` if `python3` is not the
  interpreter to use.
- If `inject_change.py` stops with "The file differs from what the demo
  expects", your checkout's `AlignmentTransformation.cc` has changed: add
  the three-line `if` block and the include by hand in the clone's MVTX
  case, then commit there as `make_branch.sh` does.
- If you set `STDIAG_CLONES_DIR`, clean up the range clones there instead
  of in `runs/_clones/`.

## Expected result

| Step | Expected |
|---|---|
| `make_branch.sh` | One commit in `$BASE..$BRANCH`; `git -C "$DEMO_REPO" remote` prints nothing |
| `compare_runs` | `9 flagged of 1312 comparable (0 not comparable)`: chips 0–8 of MVTX layer 1 stave 4, coordinate z, all `mean shift` of about +10 µm. The default seed (5) is chosen so that nothing else is flagged; other seeds add a few entries-test flags from Poisson fluctuations |
| `ask --dry-run` | "Versions to compare" shows `$BASE` → `$BRANCH`; the in-scope commit list holds only the injected commit (tier 2, comparison only) |
| Triage | One finding: a stave-wide local-z mean shift on MVTX L1 stave 4 |
| Dialogue | The coresoftware expert ranks the injected commit first and cites the added lines in `AlignmentTransformation.cc`; the tracking expert agrees that a global z translation of the sensor transform shifts the local-z residuals of that stave. Ends `converged` (or `needs_human` with a question) |

## Second case (`pcut`): a momentum cut on p instead of pT

### What is injected

| # | Commit subject | File | Change | Role |
|---|---|---|---|---|
| 1 | `Use the exact speed of light in the constant-field seed momentum` | `trackreco/PHActsTrkFitter.cc` | seed pT factor `0.3 / 100` → `0.299792458 / 100` | Decoy: names the field and the momentum, but changes the seed by 0.07%, only with a constant field (the labels say a field map is used), and q/p is a free parameter of the fit anyway |
| 2 | `Tidy the MakeMilleFiles track selection` | `TrackerMillepedeAlignment/MakeMilleFiles.cc` | `track->get_pt() < m_minPt` → `track->get_p() < m_minPt` | The bug |
| 3 | `Clarify a comment in the TPC clusterizer` | `tpc/TpcClusterizer.cc` | one comment | Out of scope: must not be listed or cited |

The bug matters only because the macro sets `set_pt_cut(0.65)`;
`labels_pcut.csv` records that (and the field map), as a real labels file
would. With p = pT cosh η, forward tracks with pT below 0.65 GeV now pass.
They have lower momentum than the forward tracks that passed before, so
they scatter more.

### Tables (toy model, a predicted signature)

`make_demo_tables.py --case pcut` takes the entries and width change per
chip from a toy model (`pcut_scales()`; its assumptions are listed in the
code): a falling pT spectrum (mean 0.4 GeV), flat η, vertex z σ = 10 cm,
full silicon acceptance, and multiple scattering added to the intrinsic
width (r-phi ∝ θ0/sin θ, z ∝ θ0/sin²θ), with the width taken from a ±2σ
core fit. Expected result after `compare_runs`:

- every chip flagged for entries: MVTX about ×2.1 (lower on the end chips,
  where the acceptance cuts in), INTT ×1.7–2.0 on the inner sensors and
  ×2.6–3.0 on the outer ones (largest |z|);
- widths up: MVTX z about +19% and r-phi about +14% (median), INTT r-phi
  about +20%, more on the outer sensors; INTT z unchanged (16 mm strips).
  With the 20% width cut (significance > 3), chips widened by 25% or more
  are flagged and those below 15% are not: about 40% of MVTX z rows, half
  of the INTT r-phi rows and almost no MVTX r-phi rows carry a width flag,
  so the entries change is the main signature;
- no mean shifts.

The numbers are a model, not a measurement. To replace them with measured
ones, run one production with `set_pt_cut(0.0)` and build the two tables
offline from the ntuple's `pt`, `p` and `eta`.

### Run it

```bash
export PYTHONPATH=$PWD
synthetic/dialogue_demo/make_branch.sh --case pcut
# paste the three lines it prints: DEMO_REPO=..., BASE=..., BRANCH=...

python -m synthetic.dialogue_demo.make_demo_tables --case pcut
D=synthetic/dialogue_demo/output/pcut; R=$D/run
python -m stdiag.compare_runs $D/residual_fits_Iter0.csv $D/residual_fits_Iter1.csv --out-dir $R
python -m stdiag.triage_agent $R/flags_*.csv $R/summary_*.json --backend claude-code --effort high

L=synthetic/dialogue_demo/labels_pcut.csv
python -m stdiag.review list $R/findings_*.json
python -m stdiag.review ask $R/findings_*.json F1 --repo $DEMO_REPO --labels $L --from $BASE --to $BRANCH --dry-run
python -m stdiag.review ask $R/findings_*.json F1 --repo $DEMO_REPO --labels $L --from $BASE --to $BRANCH --effort high
less $R/dialogue_*.md

rm -rf "$DEMO_REPO" runs/_clones/${BASE:0:12}_${BRANCH:0:12}*
```

### Expected result

| Step | Expected |
|---|---|
| `make_branch.sh --case pcut` | Three commits in `$BASE..$BRANCH` |
| `compare_runs` | `1312 flagged of 1312 comparable`: entries everywhere, widths as above, no mean flags |
| `ask --dry-run` | In-scope list: commit 2 in tier 1 and commit 1 in tier 2 (both comparison only); commit 3 not listed |
| Dialogue | The coresoftware expert ranks commit 2 first, explains why `get_p()` admits more tracks, and rules out commit 1 (constant-field path not used, q/p free in the fit). The tracking expert ties the entries and widths to p = pT cosh η and multiple scattering ∝ 1/p, and notes why INTT z does not change |

This is a demo, not a test case: the answers are written above, so neither
case may be added to the coresoftware expert eval cases.
