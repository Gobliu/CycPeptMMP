# Pair vs Single: directional confidence when the out-range data is kept

**TL;DR.** Reframe single-vs-pair from regression (a wash) to a *directional
confidence* task — predict `s = P(peptide i is more permeable than j)`. On a
10-split chemprop sweep (531k test edges), keeping the censored/out-range data
in both models, the **calibration-free metrics** — direction accuracy, ROC-AUC,
PR-AUC (average precision), which use no threshold and no recalibration — show the pair
model beating the single baseline **overall and in-range** (dir_acc 0.950 vs
0.917, AUC 0.987 vs 0.971, PR-AUC 0.988 vs 0.970) and **tying on the out-range
(clamp-vs-interior) edges**. That is the load-bearing result. Separately, once
both confidences are recalibrated (standard temperature scaling — optional
polish, not the headline), pair also wins the thresholded decision metric F1.
The original "single *cannot* express out-range confidence, pair can" hypothesis
is **not supported** — the clamp bucket is a tie on every metric; the pair win is
on the in-range bulk. The story: keep the out-range data (which you must) and
pair is the better model for it.

Scope: chemprop2d backbone only, 10 splits. Regression-metric single-vs-pair is
covered elsewhere; see [publication-readiness-pair-graph.md](../publication-readiness-pair-graph.md).
Prequel (why keeping out-range is a real cost for single):
[censored-peptides-hurt-single-inrange-prediction.md](censored-peptides-hurt-single-inrange-prediction.md).

---

## 1. Why this experiment

Two facts set it up:

1. **Single-vs-pair as regression is a wash** — on MAE / Spearman of the
   predicted value, pair does not reliably beat single.
2. **Keeping the out-range (detection-limit-censored, `|PAMPA_norm| == 1`)
   peptides *hurts* single's in-range prediction** (drop-beats-keep, 4
   backbones, p < 0.001 — the prequel doc). Yet you cannot simply drop them:
   lead optimization needs a direction for those molecules, and they expand the
   chemical space. So keeping them is a requirement, not a choice.

That reframes the question. Given both models **must keep** the out-range data,
which one uses it better — and on a metric that isn't the dead regression one?
We use a **directional confidence**: for a pair `(i, j)`, predict
`s = P(i more permeable than j)`.

Note on the comparison: the single baseline here is the *censored-clip* single
(trained with the out-range data). A single trained *without* it (noclip) is not
an admissible competitor — it has no prediction at all for the out-range
peptides, so it cannot rank pairs that involve them. Among models that solve the
full task, censored-clip single is single's best.

---

## 2. Task, models, data

**Directional confidence.** For an edge `(i, j)`, `s = P(i > j)` in permeability.
True direction is `sign(pampa_diff) = sign(pampa_i - pampa_j)` — reliable even
for a clamp edge (a clamped endpoint is truly beyond the floor, so its recorded
sign is correct; only its magnitude is a bound).

**Pair model** (`loss.kind = significance_bce`, `src/pair_significance_loss.py`):
the head emits a logit `z`; `s = sigmoid(z)`. Trained with swap-augmented BCE
toward a soft label `t = Phi(pampa_diff / se_diff)`, `se_diff = 0.13` (scaled
pampa_diff noise floor; `Phi` = standard-normal CDF). For a clamp-vs-interior
edge the loss is one-sided (censored): predicting even more extreme in the clamp
direction is free. Labels are smoothed to `[0.02, 0.98]` (`label_eps = 0.02`).
Eval confidence is the order-symmetrized
`combined_confidence = 0.5*(sigmoid(z_fwd) + (1 - sigmoid(z_swp)))`. Requires
CLIP pair graphs + the load-time out-range filter `clamp_min_absdiff = 0.21`
(keep in-range + significant clamp-vs-interior edges; drop both-clamped and
near-floor one-clamped).

**Single baseline** (`single_chemprop_censored_clip_ep3000`): per-peptide `y`
predictions post-processed into the same confidence,
`s = Phi((y_i - y_j) / se_diff)`, `se_diff = 0.13` — the same map, so the two
confidences are on the same scale.

**Data / buckets / metrics.** chemprop2d, 10 splits, 531,226 pooled test edges.
Each edge is bucketed:

- `in_range` — neither endpoint clamped (`|PAMPA_norm| < 1`); ~89% of edges.
- `clamp-vs-interior` — exactly one endpoint at the floor/ceiling (the out-range
  edges); ~11%.

Regimes: `R2_test` (one endpoint held out), `R3_test` (both held out). Metrics
on the *decisive* subset (`|pampa_diff| > 0.21`, the 90% noise-floor threshold
= `1.645 * 0.13`).

---

## 3. Headline result — calibration-free metrics (pooled, 10 splits)

These three metrics depend only on the **ranking** of the confidences, not their
absolute scale: direction accuracy (is the confident side the right side, at the
0.5 line), ROC-AUC, and PR-AUC (average precision). They use **no threshold and no
recalibration**, and they never touch the val set — so they are the clean,
load-bearing comparison.

```
┌───────────────────┬────────┬──────────┬────────┬────────┐
│ bucket            │ model  │ dir_acc  │  AUC   │ PR-AUC │
├───────────────────┼────────┼──────────┼────────┼────────┤
│ TOTAL (all)       │ pair   │  0.950   │ 0.987  │ 0.988  │
│                   │ single │  0.917   │ 0.971  │ 0.970  │
│ in_range          │ pair   │  0.958   │ 0.991  │ 0.992  │
│                   │ single │  0.920   │ 0.973  │ 0.974  │
│ clamp-vs-interior │ pair   │  0.918   │ 0.976  │ 0.973  │
│                   │ single │  0.904   │ 0.971  │ 0.965  │
└───────────────────┴────────┴──────────┴────────┴────────┘
 in_range : pair clearly ahead (dir_acc +0.038, AUC +0.018, PR-AUC +0.018)
 clamp    : ~tie             (dir_acc +0.014, AUC +0.005, PR-AUC +0.008)
 TOTAL    : pair ahead, driven by the in_range bulk
```

Holds in both regimes (R2_test and R3_test individually show the same pattern).
Training was stable across splits: best `R2_val/BCE` in a tight 0.402–0.421 band.

Relative-error framing on the total: wrong directional calls drop ~1/3 (single
~8% → pair ~5%); ranking error (1−AUC) roughly halves. Meaningful in
relative-error terms; single is nonetheless already a strong baseline, so this
is a "beat a strong baseline" margin, not a night-and-day gap.

---

## 4. Optional: is the confidence *usable for a threshold decision*?

The headline above stands on ranking alone. If you additionally want to *act on a
confidence cutoff* ("only call it when `s > 0.95`") and score precision / recall
/ F1, the **absolute** confidence values matter — and out of the box they are
miscalibrated on both sides, so raw threshold metrics are confounded:

- **Pair is under-confident**: its confidence is capped near 0.98 by `label_eps`
  (targets clamped to `[0.02, 0.98]`), so it almost never clears 0.95/0.99 → raw
  recall collapses at high cutoffs (raw F1@0.99 = 0.104).
- **Single is over-confident**: `Phi((y_i - y_j)/0.13)` saturates at ~0.9999 on
  any decisive pair, so it clears every cutoff (high recall) but at a confidence
  its accuracy doesn't warrant.

Raw fixed-cutoff F1 therefore spuriously favors single — an artifact of the two
different confidence scales, not a capability gap.

**Fix = temperature scaling** (Guo et al. 2017): rescale the logit,
`s' = sigmoid(logit(s) / T)`, fitting one scalar `T` per model. Monotonic, so
it does not change dir_acc / AUC / PR-AUC at all — only the confidence values (hence
F1 / Brier) move.

Protocol (matters — an earlier "leave-one-split-out" idea is wrong here):
calibration is **model-specific**, and each split is its own trained model, so
`T` must be fit on that model's own held-out data — **the split's own val edges**
— and applied to the same split's test. Within a split, val peptides are
disjoint from test peptides, so this is leakage-free. (The val set is also the
early-stopping set; reusing it to fit a single scalar is standard and barely
overfits. Leave-one-split-out would fit `T` on a *different* model and is not
valid.)

The fitted temperatures confirm the diagnosis on every split:

```
 T_pair   in 0.57 .. 0.69   (all < 1  -> pair UNDER-confident, sharpen)
 T_single in 1.07 .. 1.66   (all > 1  -> single OVER-confident, soften)
```

F1 at cutoffs, TOTAL, raw vs after recalibrating **both** models (identical
10-split data, 309,950 decisive edges):

```
             raw  F1              recalibrated F1
 cutoff   pair   single         pair   single      (recal: pair − single)
  0.90    0.812  0.839          0.902  0.783            +0.119
  0.95    0.676  0.795          0.858  0.719            +0.139
  0.99    0.104  0.697          0.696  0.593            +0.103
```

Recalibrated, **pair wins F1 at every cutoff** (and Brier: 0.038 vs 0.064). The
driver is recall — at the same calibrated bar pair flags far more of the true
pairs at equal-or-better precision, because it is genuinely more accurate.

This section is **optional polish** for the "usable confidence" claim; it does
not change, and is not needed for, the headline in §3.

---

## 5. What it means

- **In-range: pair is meaningfully better** — the calibration-free metrics
  (dir_acc, AUC, PR-AUC) all agree, no recalibration required.
- **Out-range (clamp-vs-interior): a genuine tie.** These edges are directionally
  *easy* — one peptide is at an extreme, so even single's regressed-to-mean
  prediction lands on the right side. Both models nail them.
- **Total: pair wins, carried by the in-range bulk.**

**The selling story that survives:** *keep the out-range data (you must), and
pair is the better model for it* — single pays an in-range accuracy penalty for
carrying the censored data (prequel doc), while pair carries the same data and is
better overall. An **in-range, directional** advantage, visible on ranking
metrics alone.

**The story that does NOT survive:** "single cannot express out-range
confidence, pair can." False — the clamp bucket is a tie on every metric.

---

## 6. Caveats

- **chemprop2d only.** The other 4 backbones are not run; the in-range margin and
  clamp tie could shift.
- **Clamp bucket is small (~11%) and directionally easy.** Per-split clamp
  numbers are noisy (a single split showed single edging clamp AUC by a hair);
  the tie is the pooled read.
- **Effect size vs baseline.** Single is already strong (0.92 dir_acc); the
  in-range gain is a "beat a strong baseline" result, meaningful in
  relative-error terms but not night-and-day.
- **Recalibration (§4) is optional** and, if used, must fit `T` on each split's
  own val (model-specific); it does not affect the §3 headline.

---

## 7. Reproduce

```
# 1. Train (10 splits, resumable). loss.kind=significance_bce, clip graphs,
#    data.clamp_min_absdiff=0.21, max_epochs=3000. Run in the `chemprop` env.
bash scripts/train_pair_chemprop_sig_clip_ep3000_all_splits.sh

# 2. Inference -> per_pair_predictions.pkl (confidence schema) for all splits.
python scripts/main_infer_pair.py --baseline-dir experiments/pair_chemprop_sig_clip_ep3000

# 3. Pooled eval: calibration-free (dir_acc/AUC/PR-AUC) + raw F1 tables, pair vs single.
#    Single baseline = single_chemprop_censored_clip_ep3000 (constant in the script).
python scripts/analyze_pair_significance_holdout.py   # run in mmp-unified
```

The §4 recalibration (temperature scaling, both models, per-split own-val ->
test) is an optional post-processing pass over the saved predictions; it is not
a committed script. Key code / config: `src/pair_significance_loss.py`,
`config/train.yaml` (`loss.kind: significance_bce`, `data.clamp_min_absdiff`),
`scripts/main_infer_pair.py` (significance path),
`scripts/analyze_pair_significance_holdout.py`.
```
