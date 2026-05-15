# Publication readiness — unified pair-graph siamese-F model

Status snapshot and gap analysis for submitting the matched-molecular-pair
graph siamese-F method to a high-impact journal (target: JCIM / NatComm /
NMI tier). This is a strict-reviewer checklist; treat each Open gap as a
blocker until ticked off.

Last updated: 2026-05-07.

---

## 1. Scope and claim

Framing: **Option A -- method paper**.

Two contributions, one method:

1. **Peptide pair graph + 4-axis distance rule** (`docs/design/peptide-pair-distance.md`).
   A general way to organize a peptide property dataset as a graph
   where edges connect peptides that differ by `dis` discrete
   modification steps along {side_chain, D/L flip, methyl, family_swap}.
   Construction is the contribution; the framework supports many
   downstream methods, and we show one (siamese-F) without claiming
   it's the best possible use of the graph -- follow-up is invited.

2. **Differential prediction target.** Predict DeltaPAMPA(A, B) between
   anchor and modified peptide instead of absolute PAMPA per peptide.
   Two reasons:

    - **Practical**: matches the lead-optimization use case (decide
      whether a single-step modification helps or hurts, given an
      anchor with a measured value).
    - **Robust to inter-lab noise**: PAMPA absolute values vary
      systematically across labs / protocols / assays (CycPeptMPDB
      aggregates 5 sources with known scale offsets). Predicting
      *within-source* Delta cancels source-level bias by construction --
      the model never has to align an absolute scale across sources.
      This is a structural advantage, not just a metric difference.

The R2 evaluation regime (one peptide held out, the other in train)
is the use-case test. R1 is in-sample; R3 (both held out) is an
extrapolation stress test, not a primary claim. Cross-chemistry
generalization (LOSO) is **explicitly out of scope** -- the method
assumes the anchor peptide is in the training pool. State this in
the limitations section so reviewers don't demand a LOSO sweep.

---

## 2. What is currently in hand

### Method

- Pair-graph siamese-F architecture
  (`src/mmp_model.py` + backbones in `src/networks/backbones.py`).
- Backbone: chemprop2d D-MPNN, hidden=128, depth=3, dropout=0,
  aggregation=norm. PaiNN3D backbone exists in code but not in the
  unified-data sweep.
- Pair head: 2-hidden-layer concat-MLP (h=512, dropout=0.2), trained
  with swap-augmented MSE on Delta_y.
- Training schedule: bs=128, lr=1.4e-3, AdamW (wd=1e-4), grad clip 1.0,
  cosine to T_max=500, patience=100.
- Distance rule: 4 axes (side_chain, D/L flip, methyl, family_swap),
  per-source `pair_dist_cutoff` to balance edges/peptide
  (`docs/design/peptide-pair-distance.md`).

### Data

- 5,142 peptides across 5 sources (post-WuXi correction, post-dedup).
- 10 stratified splits (`strat_split_0..9`) by (Source, PAMPA_norm
  quartile per source), with SUI grouping and force-train rule for the
  2 cross-source duplicates. See
  `docs/data-analysis/csv-prep-pipeline.md`.
- Per-source pair-graph PKLs filtered to the chosen `dis` cutoff
  (kelly=2, townsend=2, furukawa=1, naylor=3, wang=3).

### Headline results (ready)

- Pair-graph (Kelly-only, 10-split mean ± std):
  R2_test/MAE = 0.146 ± 0.013, R3_test/MAE = 0.213 ± 0.024
  (`docs/experiment/mmp-graph-vs-chemprop-baseline-kelly-10splits.md`).
- Pair-graph beats chemprop single-peptide on R2 (lead-opt) by ~12% MAE
  and on F1-directional in **every** regime (R1, R2_val, R2_test,
  R3_val, R3_test). R3 MAE loss is small and is paid back in F1.
- Unified pair-graph (5-source, 10-split mean ± std):
  R2_test/MAE = 0.178 ± 0.013, R3_test/MAE = 0.245 ± 0.013
  (this conversation, `experiments/mmp_graph/pair_eval_multisource_*`).
- Per-source Kelly-only-vs-multi-source on Kelly source: multi-source
  pays ~+0.009 MAE on R2_test, ~+0.010 on R3_test -- "no harm done"
  on Kelly when adding 4 other sources.

---

## 3. Gaps to close before submission

### 3.1 Single-peptide chemprop baseline on the unified data -- **OPEN (running)**

Match the baseline encoder hp to the pair-graph encoder (hf=128, d=3,
drop=0, agg=norm), train on `CycPeptMPDB-4D_postWuXi.csv` with
`strat_split_<k>`, evaluate Delta_y = pred(A) - pred(B) on the same
R1/R2/R3 edge pools the pair-graph model was evaluated on.

- Script: `scripts/train_chemprop_baseline_multisource.sh` (DONE).
- Output dir: `experiments/chemprop_baseline_multisource_hf128/`.
- Eval: `scripts/main_eval_chemprop_baseline_pair.py`.
- **Expected outcome**: pair-graph keeps the R2 win on Kelly (already
  shown in Kelly-only doc). Open question: does the R2 win hold per
  source? Per dist? On the full 5-source pool? The eval is the answer.

### 3.2 Published-method baselines -- **LIGHTER (revised after Option A)**

Under the new framing the headline claim is *the differential-target +
pair-graph formulation*, not "lower MAE than X." So we do not need to
beat foundation models on absolute prediction; we need a clean
single-peptide reference to demonstrate the formulation's wins.

Minimum: **one** strong single-peptide reference. Chemprop multi-source
(running) covers this. Optional: one classical baseline (Random forest
on Mordred descriptors) to show the deep model isn't trivial.

Skip: pretrained foundation models (Uni-Mol / MolBERT). Reviewer push-
back is acceptable: the paper's claim is differential-target framing,
not absolute-PAMPA SOTA. If the reviewer demands it, add to revision.

Effort: 0 (chemprop already running) + 1 day (RF, optional).

### 3.3 Paired significance testing -- **OPEN**

For every (pair-graph vs baseline) comparison in the headline:

- Paired t-test (or Wilcoxon signed-rank if non-normal) on per-split
  MAE across the 10 splits.
- Report p-values in the headline table.
- Bootstrap 95% CIs on the mean Delta.

Effort: ~30 min, scripts/post-hoc analysis only.

### 3.4 Calibration and residual analysis -- **OPEN**

Reviewers will not accept "lower MAE = better" without showing the
prediction quality. Need:

- Predicted Delta_y vs true Delta_y scatterplot per regime.
- Residual histogram per regime (check zero-mean, symmetry).
- Reliability diagram (binned predicted Delta_y magnitude vs binned
  empirical Delta_y magnitude).
- Precision-recall curves at multiple thresholds, not just tau=0.43.

Effort: ~1 day.

### 3.5 Distance-cutoff ablation -- **OPEN, PROMOTED**

The pair-graph + 4-axis distance rule is a **core contribution** under
Option A, so this ablation is no longer "explain a hyperparameter
choice." It needs to characterize:

- How does R2_test/MAE and R3_test/MAE change as we expand `dis`
  cutoff from 1 to 3?
- Does adding `dis=2` and `dis=3` edges help (more training signal) or
  hurt (noisier supervision)?
- Per-axis: do D/L flip / methyl / side_chain / family_swap edges
  contribute equally? Drop one axis at a time and report the delta.

Sweep design:

- All sources at cutoff=1, 2, 3 (3 settings).
- Current per-source-balanced cutoffs (1 setting, the headline).
- Drop one axis at a time at cutoff=2 (4 settings).

Effort: 8 sweeps x 10 splits x ~12 min = ~16 hours wall clock.

### 3.6 WuXi sensitivity analysis -- **OPEN**

`docs/data-analysis/csv-prep-pipeline.md` applies 2 of 23 WuXi
retests. A reviewer will ask: do the headline numbers depend on this
choice? Need a sensitivity sweep:

- 0 corrections (raw post-dedup data).
- The 2 currently applied (full outlier resolution).
- The 5 large-correction set (full + partial outlier resolution).
- All 23 WuXi values.

For each, regenerate the CSV, retrain pair-graph on 10 splits, report
R2_test/MAE delta. If the headline number is stable across these
options, the WuXi choice is defensible.

Effort: 4 settings x 10 splits x ~12 min = ~8 hours.

### 3.7 Reproducibility package -- **OPEN**

JCIM / NatComm / NMI all require working reproducibility:

- Public GitHub repo with frozen tag (current: private repo).
- Trained-model checkpoints on Zenodo or HuggingFace (one per split,
  per backbone, plus a final canonical model).
- Cleaned dataset CSV on Zenodo with DOI -- `CycPeptMPDB-4D_postWuXi.csv`
  + per-source pair-graph PKLs.
- README that reproduces Table 1 with one command.

Effort: ~3 days (mostly housekeeping + CI smoke test).

### 3.8 Cross-source residual analysis -- **OPEN, NEW (core to Option A claim)**

The "differential prediction cancels lab-level bias" claim is the
load-bearing argument for Contribution 2. It needs direct evidence,
not just lower MAE. Two sub-experiments:

**3.8a Per-source residual distributions.** For each model
(single-peptide chemprop and pair-graph siamese-F), pool the
held-out residuals (true minus predicted) per source and plot:

- Mean residual per source (the "lab bias").
- Spread (std / IQR) of residuals per source.

Hypothesis: single-peptide chemprop will show large per-source mean
shifts (each lab has its own offset that the model partially
absorbs into a global bias). The pair-graph model, by construction,
never sees cross-source pairs, so its residual means should cluster
near zero regardless of source.

**3.8b Cross-source generalization stress test.** Train a
single-peptide chemprop on Source A, test on Source B's
peptide-level held-out set; do the same for pair-graph but eval on
Source B's pair edges. Compare absolute-MAE degradation across
sources. The pair model should degrade less because it never had to
learn an absolute scale for Source A.

If 3.8a shows the predicted pattern, the headline figure of the
paper is essentially "look at how lab bias gets absorbed by the
single-peptide model and cancelled by the pair model" -- a much
stronger claim than incremental MAE.

Effort: 3.8a is post-hoc analysis on existing predictions, ~2 hours.
3.8b requires 5 source-specific single-peptide chemprop runs +
matching pair runs, ~1 day.

### 3.9 Framing decision -- **DECIDED: Option A**

Method paper: "Peptide pair graph + differential prediction for
cyclic peptide membrane permeability." Two contributions:

(1) Peptide pair graph + 4-axis distance rule (general framework,
    follow-up invited).

(2) Differential prediction target -- practically aligned with lead
    optimization, structurally robust to inter-lab PAMPA noise.

Pair-graph siamese-F is the demonstration of (1) + (2), not the
final word on it. Multi-source artifact ("works across 5 sources
without per-source tuning") supports the framework's generality.

Blockers under Option A: gaps 3.1, 3.5, 3.6, 3.7, **3.8** (the
cross-source residual analysis is the key supporting evidence for
Contribution 2 and is non-negotiable). Gap 3.2 reduces to one
single-peptide reference + an optional classical baseline.

---

## 4. Suggested submission plan

1. **Chemprop single-peptide reference comparison** (3.1 -- in
   progress). Verify R2 win holds at the unified-data level; record
   F1 wins on every regime.
2. **Cross-source residual analysis** (3.8a). Post-hoc on the
   chemprop and pair-graph prediction pickles. This is the figure
   that sells Contribution 2.
3. **Distance-cutoff and per-axis ablation** (3.5). Establishes the
   pair-graph framework's design choices.
4. **WuXi sensitivity sweep** (3.6). Demonstrates headline numbers
   are robust to data-cleaning choices.
5. **Calibration + PR curves** (3.4). Standard reviewer-defense.
6. **Paired significance tests** (3.3). 30 min add-on after all
   numbers are in.
7. **Cross-source stress test** (3.8b). Optional but powerful for
   the lab-bias argument.
8. **Reproducibility package** (3.7). Final.
9. Draft the paper. Estimated 6-8 weeks from now to submission.

---

## 5. Cross-references

- `docs/design/mmp-architecture-and-sampling-design.md` -- architecture
- `docs/design/peptide-pair-distance.md` -- 4-axis distance rule
- `docs/data-analysis/csv-prep-pipeline.md` -- data prep + WuXi step
- `docs/data-analysis/peptide-pair-graph-summary.md` -- per-source
  edge stats and outlier audit
- `docs/experiment/mmp-graph-vs-chemprop-baseline-kelly-10splits.md`
  -- the Kelly-only headline (12% R2 win, F1 win on every regime)
- `docs/experiment/mmp-graph-chemprop-hp-tuning-kelly.md` --
  hyperparameter tuning trail leading to the current chemprop2d hp
