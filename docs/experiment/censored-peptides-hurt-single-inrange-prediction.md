# Detection-limit-censored peptides hurt single-peptide in-range prediction

**Date:** 2026-07-15 · **Mode:** Single · **Backbones:** chemprop2d, attentivefp, gin_vn, graphgps

## One-line result

For single-peptide (single-mode) in-range permeability prediction on this dataset,
**dropping the ~5.7% detection-limit-censored peptides from training beats every
way we tried to keep them** — plain MSE, a censored/Tobit loss, or balancing the
censored sides. It holds on all 4 2D backbones, every comparison significant
(paired t-test, p < 0.001). No mechanism is claimed; the effect is an observation.

## The censoring

`PAMPA_norm = clip(0.5 * PAMPA + 3, -1, 1)`. Of 5142 peptides, 291 (5.66%) are
censored — their recorded value is a clip bound, not a measurement:

- **lower** (norm == -1, raw PAMPA <= -8): 276 peptides
- **upper** (norm == +1, raw PAMPA >= -4): 15 peptides
- ratio 18.4 : 1, almost entirely lower-tail. Per source: townsend 198 low / 15
  high (only source with any upper), kelly 15 / 0, furukawa 47 / 0, wang 16 / 0,
  naylor 0 / 0.

The floor is a placeholder, not a measurement: independent WuXi re-measurement
moves every raw -10 peptide to a finite value (~-8). See
[pampa-clipping-effect-on-pair-graph-training.md](pampa-clipping-effect-on-pair-graph-training.md).

**Pool vs target.** Single training always uses the clipped `PAMPA_norm` target
(`main_train_single.py`, `target_col="PAMPA_norm"`). The clip/noclip lever only
changes *which peptides* are in the training pool: the clip pool includes the
censored peptides (at norm == +/-1); the noclip pool drops them (they have no
edges in the noclip pair graphs). So the clip vs noclip training pools differ by
~the 253 censored peptides per split and essentially nothing else.

## Setup

- 10 stratified splits, seed 42, `max_epochs=3000`, `patience=200`.
- **Eval universe:** `main_perf` always scores on the noclip pair-graph universe,
  which *excludes* the censored peptides. So all runs are measured on the
  identical ~4891 uncensored (in-range) test peptides — a fair, common yardstick.
- **Metric:** `y-level test` MAE (direct per-peptide prediction). Spearman and
  PR-AUC agree in every cell.
- Paired two-sided t-test (`scipy.stats.ttest_rel`, df=9). Delta = keep - drop;
  MAE Delta > 0 means keeping is worse. Stars: *** p<1e-3, ** p<1e-2, * p<5e-2.

## Conditions

| condition | pool | loss / trick | run name |
|---|---|---|---|
| drop (noclip) | noclip | plain MSE | `single_<bb>_noclip_ep3000` |
| keep, plain MSE | clip | plain MSE | `sp_<bb>_clip_ep3000` |
| keep, censored | clip | censored MSE (bounds) | `single_<bb>_censored_clip_ep3000` |
| keep, balanced | clip | plain MSE + upsample upper | `single_<bb>_balanced_censored_clip_ep3000` |

- **censored MSE** (`src/censored_loss.py`): one-sided squared hinge — for a target
  on a clip bound, only penalize predictions on the wrong side of the bound
  (predicting past the floor is free). This is the SparseChem "CensoredMSE" loss
  (Arany et al. 2022) and the L2 special case of a Tobit likelihood.
- **balanced**: duplicate the upper-censored (norm == +1) training peptides up to
  the lower-censored count in each split (`training.balance_censored_sides`).
  Note there are only ~13-15 unique upper-censored peptides, so this repeats those
  ~13 molecules ~16x — it balances *count*, not chemical diversity.

## Result — y-level test (per-peptide), source=all, 10 splits

Drop is the single best cell everywhere: **all 4 backbones x 3 keep-strategies x 3
metrics = 36 keep-vs-drop comparisons favor drop, every one significant** (paired
t-test, 10 splits). Stars vs drop; MAE lower = better, Spearman / PR-AUC higher =
better.

**MAE** (gap vs drop consistently ~0.012-0.024)
```
┌─────────────┬────────┬────────────┬────────────┬────────────┐
│ backbone    │ drop   │ keep,MSE   │ keep,cens. │ keep,bal.  │
├─────────────┼────────┼────────────┼────────────┼────────────┤
│ chemprop2d  │ 0.1216 │ 0.1418 *** │ 0.1403 *** │ 0.1427 *** │
│ attentivefp │ 0.1351 │ 0.1526 *** │ 0.1495 *** │ 0.1541 *** │
│ gin_vn      │ 0.1302 │ 0.1428 *** │ 0.1419 *** │ 0.1419 *** │
│ graphgps    │ 0.1302 │ 0.1520 *** │ 0.1500 *** │ 0.1542 *** │
└─────────────┴────────┴────────────┴────────────┴────────────┘
```

**Spearman**
```
┌─────────────┬────────┬────────────┬────────────┬────────────┐
│ backbone    │ drop   │ keep,MSE   │ keep,cens. │ keep,bal.  │
├─────────────┼────────┼────────────┼────────────┼────────────┤
│ chemprop2d  │ 0.8223 │ 0.7813 *** │ 0.7863 *** │ 0.7785 *** │
│ attentivefp │ 0.7838 │ 0.7355 *** │ 0.7459 *** │ 0.7311 *** │
│ gin_vn      │ 0.8110 │ 0.7740 *** │ 0.7716 *** │ 0.7775 *** │
│ graphgps    │ 0.8030 │ 0.7556 *** │ 0.7610 *** │ 0.7462 *** │
└─────────────┴────────┴────────────┴────────────┴────────────┘
```

**PR-AUC**
```
┌─────────────┬────────┬────────────┬────────────┬────────────┐
│ backbone    │ drop   │ keep,MSE   │ keep,cens. │ keep,bal.  │
├─────────────┼────────┼────────────┼────────────┼────────────┤
│ chemprop2d  │ 0.9510 │ 0.9421  ** │ 0.9428  ** │ 0.9363  ** │
│ attentivefp │ 0.9413 │ 0.9268  ** │ 0.9311  ** │ 0.9230 *** │
│ gin_vn      │ 0.9470 │ 0.9405   * │ 0.9368 *** │ 0.9348  ** │
│ graphgps    │ 0.9447 │ 0.9332  ** │ 0.9339 *** │ 0.9243  ** │
└─────────────┴────────┴────────────┴────────────┴────────────┘
```

**Drop wins on every backbone, every keep-strategy, every metric.** The
keep-variants are tied with each other (no strategy beats another); none
approaches dropping.

## What does NOT fix it

Three ways to keep the censored peptides without the penalty all failed:

1. **Censored / Tobit loss** — statistically tied with plain clip-MSE (ns between
   them), still worse than drop. Implements "Mitigation B (Tobit)" from the
   clipping doc: **negative result**.
2. **Balancing the censored sides** (upsample upper to match lower) — no help;
   marginally worse than plain clip-MSE.
3. **Constant bias-correction (recalibration)** — applying each run's optimal
   additive shift barely moves clip MAE (0.1420 -> 0.1417) and leaves the gap
   essentially unchanged (0.0204 -> 0.0202). So the harm is a genuine **per-peptide
   accuracy loss, not a correctable global bias.**

## Where the harm sits (chemprop2d, per y-bin, clip minus noclip)

The clip-minus-noclip MAE gap concentrates in the dense center of the target
distribution, not the sparse tails:

```
 y-bin (true)      n     drop MAE   gap(clip-drop)
 [-0.5, -0.25)    427     0.1901       +0.015
 [-0.25,  0.0)    900     0.1434       +0.023
 [ 0.0,  0.25)   1535     0.1044       +0.024   <- biggest
 [ 0.25, 0.5)    1564     0.0959       +0.020
 [ 0.5,  0.75)    281     0.1114       +0.004
```

So it is **not** a classic tail-imbalance effect (which would hit the sparse
extremes); the harm is largest where the data is densest.

## Mechanism — unresolved

Not established. What we ruled out:
- Not the target value being wrong/too extreme -> censored loss (treat +/-1 as a
  bound) does not help.
- Not the 18:1 one-sided skew -> balancing the sides does not help.
- Not a global calibration bias -> recalibration does not close the gap.
- Not classic tail-imbalance -> the harm is in the dense center.

Why fitting the censored points degrades per-peptide in-range predictions is
unresolved. No mechanism is claimed here.

## Relation to the literature

No verified paper reports this in-range-specific harm. The nearest is **Svensson
et al. 2025, "Enhancing uncertainty quantification in drug discovery with censored
regression labels," Artificial Intelligence in the Life Sciences 7:100128**
(arXiv:2409.04313; permeability/solubility/IC50 assays). Verified against the
primary text, it evaluates on the **full** test set and concludes censored labels
should be **kept** (they improve uncertainty calibration and full-set performance).
Classical statistics (Tobit; Helsel non-detects) and QSAR (SparseChem CensoredMSE)
likewise recommend keeping censored data. So this in-range-specific "drop wins"
observation runs **counter to the consensus** — but the consensus optimizes a
different objective (full-set accuracy / calibration), never isolating the
in-range subset.

Integrity note: an earlier AI literature summary hallucinated an "in-range harm"
finding and a "-30% MSE" figure for Svensson; neither exists in the primary text.
Cite the published version and verify any quote directly.

## Status and scope

**Settled** for 2D backbones on this dataset, in-range per-peptide MAE: 4/4
backbones, all p < 0.001, consistent across MAE / Spearman / PR-AUC.

**Open / out of scope:**
- painn3d (3D) not tested — needs a full 5-source 3D trajectory cache (only a
  kelly-only cache exists).
- Calibration and full-test-set metrics not measured. Because the literature says
  inclusion pays off on *those* axes, "drop is better" is **objective-specific**
  (in-range point accuracy), not a universal "censored data is bad."
- Effect is ~0.012-0.024 MAE against a ~0.11 assay same-lab reproducibility floor,
  so absolute stakes are small.

## Reproduce

- Loss: `src/censored_loss.py` (`censored_mse` / `censored_mae`).
- Balancing: `training.balance_censored_sides` in `config/train.yaml` +
  `_balance_censored_sides` in `scripts/main_train_single.py`.
- Sweeps: `scripts/train_single_chemprop_censored_clip_ep3000_all_splits.sh`,
  `scripts/train_single_chemprop_balanced_censored_clip_ep3000_all_splits.sh`,
  `scripts/train_single_censored_balanced_other_backbones_ep3000.sh`.
- Comparison: `scripts/compare_single_censored_loss.py`,
  `scripts/compare_single_balanced_censored.py`.
- Runs (per backbone `<bb>` in chemprop / attentivefp / gin_vn / graphgps):
  `experiments/single_<bb>_noclip_ep3000` (drop),
  `experiments/sp_<bb>_clip_ep3000` (keep MSE),
  `experiments/single_<bb>_censored_clip_ep3000` (keep censored),
  `experiments/single_<bb>_balanced_censored_clip_ep3000` (keep balanced).
