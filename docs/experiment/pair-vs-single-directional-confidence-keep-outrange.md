# Pair vs Single: directional confidence when the out-range data is kept

**TL;DR — the "pair beats single" thesis does not survive.** We reframed
single-vs-pair from regression (a wash) to a *directional confidence* task —
predict `s = P(peptide i is more permeable than j)` — hoping pair would win where
regression didn't. Scored correctly, it doesn't. On every axis pair either ties
single or loses to it, and the one place pair looked genuinely better (out-range
confidence) turned out to be fixable on single with a trivial post-process. The
honest result is close to a **negative** one: *a single regression model, scored
as directional confidence with regime-aware use of known values, matches a
purpose-built pairwise significance model.*

What the corrected evidence shows:

- **Regression (predict the value):** wash — pair does not beat single on MAE /
  Spearman (covered in
  [publication-readiness-pair-graph.md](../publication-readiness-pair-graph.md)).
- **`R2_test` (lead-opt, one endpoint is a known training peptide):** tie on
  chemprop/gin_vn (dir_acc +0.001, +0.004), **single wins** on
  attentivefp/graphgps (-0.031, -0.052). No pair win. (An earlier "pair wins R2"
  was a scoring bug — see §3.)
- **`R3_test` (both endpoints novel):** small pair edge — +0.015 (chemprop),
  +0.034 (gin_vn), +0.020 (graphgps), tie on attentivefp. Positive but modest,
  and not universal.
- **Out-range / censored data:** pair has **no** advantage the censored single
  lacks. Direction is a tie (the retained clamp edges are directionally trivial);
  pair's calibration edge is matched and beaten by a clamp-specific temperature
  (a one-scalar post-process). See §5.

**What survives:** a small, `R3`-scoped directional edge (not on every backbone),
and the *convenience* that pair produces calibrated out-range confidence without
a separate recalibration step. Neither is a headline. Scope any remaining claim
to `R3` and state it as small.

Scope: 4 backbones — chemprop2d (10 splits), attentivefp (10), gin_vn (1 split,
provisional), graphgps (8). Prequel (why keeping out-range is a real cost for
single's *regression*):
[censored-peptides-hurt-single-inrange-prediction.md](censored-peptides-hurt-single-inrange-prediction.md).

---

## 1. Why this experiment

Two facts set it up:

1. **Single-vs-pair as regression is a wash** — on MAE / Spearman of the
   predicted value, pair does not reliably beat single.
2. **Keeping the out-range (detection-limit-censored, `|PAMPA_norm| == 1`)
   peptides *hurts* single's in-range regression** (drop-beats-keep, 4 backbones,
   p < 0.001 — the prequel doc). Yet you cannot drop them: lead optimization needs
   a direction for those molecules, and they expand the chemical space. Keeping
   them is a requirement, not a choice.

That reframes the question. Given both models **must keep** the out-range data,
which one uses it better on a metric that isn't the dead regression one? We use
a **directional confidence**: for a pair `(i, j)`, predict `s = P(i > j)`. This
doc is the record of testing that reframe — and finding it does not rescue a
pair advantage.

The single baseline throughout is the *censored-clip* single (trained with the
out-range data). A single trained *without* it (noclip) is not admissible — it
has no prediction for the out-range peptides at all (see §5), so it cannot rank
pairs involving them.

---

## 2. Task, models, data

**Directional confidence.** For an edge `(i, j)`, `s = P(i > j)` in permeability.
True direction is `sign(pampa_diff) = sign(pampa_i - pampa_j)` — reliable even
for a clamp edge (a clamped endpoint is truly beyond the floor, so its recorded
sign is correct; only its magnitude is a bound).

**Pair model** (`loss.kind = significance_bce`, `src/pair_significance_loss.py`):
head emits a logit `z`; `s = sigmoid(z)`. Swap-augmented BCE toward a soft label
`t = Phi(pampa_diff / se_diff)`, `se_diff = 0.13` (`Phi` = standard-normal CDF).
For a clamp-vs-interior edge the loss is one-sided (censored): predicting more
extreme in the clamp direction is free. Labels smoothed to `[0.02, 0.98]`. Eval
confidence is the order-symmetrized
`0.5*(sigmoid(z_fwd) + (1 - sigmoid(z_swp)))`. Requires CLIP pair graphs + the
out-range filter `clamp_min_absdiff = 0.21`.

**Single baseline** (`single_<backbone>_censored_clip_ep3000`, trained with
`censored_mse`): per-peptide `y` mapped into the same confidence, **regime-aware**
(§3):

- **`R2_test` — one endpoint is a training peptide (the "anchor"), measured.**
  Single uses that endpoint's **true value** and its **prediction** only for the
  held-out endpoint: `s = Phi((y_anchor_true - y_heldout_pred) / se_diff)`. Matches
  `src/performance_metrics.py::y_to_delta_y`; the realistic lead-opt deployment.
- **`R3_test` — both held out.** Prediction for both:
  `s = Phi((y_i_pred - y_j_pred) / se_diff)`.

**Regimes (reported separately — never pooled).** `R2` outnumbers `R3` ~16:1 in
decisive edges, so a pooled "ALL" number is really just `R2` and hides `R3`.
**Buckets:** `in_range` (neither endpoint clamped) vs `clamp-vs-interior` (exactly
one endpoint at the ±1 floor/ceiling — the out-range edges).

**Metrics** on the *decisive* subset (`|pampa_diff| > 0.21 = 1.645 * 0.13`):
direction accuracy (at 0.5), ROC-AUC, PR-AUC (positive class = `i more permeable
than j`, prevalence ~0.5). All three are ranking-only — no threshold, no
recalibration. For the out-range calibration question (§5) we add ECE and Brier.

---

## 3. The single-baseline fix (why an earlier "pair wins R2" was wrong)

An earlier version scored single with `Phi((y_i_pred - y_j_pred)/se_diff)` for
*every* edge — a prediction for *both* endpoints. In `R2` that re-predicts a
peptide whose true value is already known (it is in the training set), throwing
away real information and **underselling single exactly where it should be
strongest**. That inflated pair's `R2` advantage, and since `R2` is ~94% of
edges, every pooled number with it. Corrected: `R2` uses the training endpoint's
**true** PAMPA_norm. Magnitude of the fix on `R2_test` decisive edges (dir_acc):

```
┌─────────────┬────────────┬──────────────┬───────┬─────────────────────┐
│ backbone    │ single OLD │ single NEW   │ pair  │ pair advantage      │
│             │(pred both) │(anchor=truth)│       │ OLD -> NEW (dir_acc)│
├─────────────┼────────────┼──────────────┼───────┼─────────────────────┤
│ chemprop    │   0.919    │    0.953     │ 0.954 │  +0.034 ->  +0.001  │
│ attentivefp │   0.875    │    0.943     │ 0.912 │  +0.037 ->  -0.031  │
│ gin_vn (1sp)│   0.874    │    0.933     │ 0.937 │  +0.063 ->  +0.004  │
│ graphgps(8) │   0.878    │    0.946     │ 0.894 │  +0.016 ->  -0.052  │
└─────────────┴────────────┴──────────────┴───────┴─────────────────────┘
```

Once single gets the known anchor value, `R2` is a tie or a single win on every
backbone. Related: single's regressed prediction for a clamped anchor is biased
~0.62 units *inside* the ±1 boundary, and using it instead of the true ±1 flips
the directional call on 5.4% of clamp edges — another reason the truth-anchor is
the correct comparator.

---

## 4. Headline result — R2 and R3 separately, corrected single

Decisive edges, pooled over available splits. Cells are `dir_acc / AUC / PR-AUC`.

**`R2_test` — lead-opt, one endpoint's true value is known:**

```
┌─────────────┬───────┬─────────────────────┬─────────────────────┬──────────┐
│ backbone    │ n_spl │ pair  da/AUC/PR-AUC │ single da/AUC/PR-AUC│ Δ dir_acc│
├─────────────┼───────┼─────────────────────┼─────────────────────┼──────────┤
│ chemprop    │  10   │ 0.954/0.989/0.989   │ 0.953/0.986/0.986   │  +0.001  │
│ attentivefp │  10   │ 0.912/0.971/0.972   │ 0.943/0.984/0.984   │  -0.031  │
│ gin_vn      │   1   │ 0.937/0.981/0.979   │ 0.933/0.980/0.978   │  +0.004  │
│ graphgps    │   8   │ 0.894/0.964/0.967   │ 0.946/0.986/0.986   │  -0.052  │
└─────────────┴───────┴─────────────────────┴─────────────────────┴──────────┘
  tie on chemprop/gin_vn; single wins on attentivefp/graphgps. No pair win.
```

**`R3_test` — both endpoints novel (unaffected by the fix):**

```
┌─────────────┬───────┬─────────────────────┬─────────────────────┬──────────┐
│ backbone    │ n_spl │ pair  da/AUC/PR-AUC │ single da/AUC/PR-AUC│ Δ dir_acc│
├─────────────┼───────┼─────────────────────┼─────────────────────┼──────────┤
│ chemprop    │  10   │ 0.896/0.961/0.962   │ 0.881/0.946/0.945   │  +0.015  │
│ attentivefp │  10   │ 0.851/0.929/0.930   │ 0.850/0.928/0.931   │  +0.001  │
│ gin_vn      │   1   │ 0.871/0.942/0.940   │ 0.837/0.915/0.906   │  +0.034  │
│ graphgps    │   8   │ 0.866/0.944/0.949   │ 0.846/0.930/0.936   │  +0.020  │
└─────────────┴───────┴─────────────────────┴─────────────────────┴──────────┘
  small pair edge on chemprop/gin_vn/graphgps; tie on attentivefp.
```

Which regime matters for application is a domain call: **R2 (reference-anchored
lead optimization) is the dominant, higher-value scenario** — you iterate around
measured compounds — and it is exactly where pair does not win. R3 (both novel)
is the harder scientific generalization test and secondary in practice. So the
one regime pair helps in is the less important one.

---

## 5. The out-range / censored question, settled

The intuition was that pair *should* handle censored (clamped) data better,
because of its one-sided censored loss. We tested it exhaustively (loss code +
filter code + empirical slices + adversarial critic + a temperature-scaling
follow-up). It does not hold against the censored single.

**(a) No censoring-handling gap at the loss level.** The single baseline is
trained with `censored_mse` — a one-sided loss that is the peptide-level twin of
pair's censored BCE: both zero the residual on the beyond-the-bound side, so
predicting past the floor is free for both (`src/censored_loss.py:74-78` vs
`src/pair_significance_loss.py:113-118`). The pair loss docstring's claim that
"single cannot say a clamped peptide is beyond the floor" is true only against a
*plain-MSE* single, not this baseline.

**(b) The retained out-range edges are directionally trivial.** The filter keeps
only one-clamped edges with `|pampa_diff| > 0.21` and drops both-clamped and
near-floor edges (`src/pair_edge_sampler.py:203`). A clamped endpoint sits at an
extreme, so its sign vs an interior partner is fixed — both models saturate on
direction. On clamp edges dir_acc/AUC is a tie or slight single win: all-clamp
pair 0.918/0.977 vs single 0.924/0.982; `R2` clamp single ahead (0.922 vs 0.929
dir_acc); `R3` clamp a tie (0.838 vs 0.835).

**(c) Pair is better calibrated on out-range — but a one-scalar post-process
fixes single.** On the retained clamp edges, raw pair confidence is far better
calibrated than raw single (ECE 0.009 vs 0.045: single is overconfident because
its inward-biased clamp magnitude pushed through the fixed `Phi(Δ/0.13)` map
manufactures unearned certainty). But this is a **mis-specified fixed SE**, not a
capability gap:

```
CLAMP TEST edges (59,913, chemprop 10 splits) — calibration error (ECE)
┌──────────────────────────────────────┬──────────┬────────┐
│ condition                            │ clamp ECE│ mean T │
├──────────────────────────────────────┼──────────┼────────┤
│ pair (raw) — the target              │  0.0088  │   –    │
│ single raw                           │  0.0449  │   –    │
│ single + global-T (one T per model)  │  0.0373  │  1.27  │  barely helps
│ single + clamp-specific-T (val-fit)  │  0.0062  │  2.47  │  BEATS pair
│ single + oracle-T (fit on test)      │  0.0046  │  2.64  │  upper bound
└──────────────────────────────────────┴──────────┴────────┘
  global-T also DEGRADES in-range calibration (ECE 0.0157 -> 0.0305).
```

A single *global* temperature does not close the gap — single's miscalibration is
heteroscedastic (clamp needs T≈2.5, in-range needs T≈1; one scalar can't serve
both). But a *clamp-specific* temperature, fit leakage-free on the val clamp edges
(val peptides disjoint from test), drops single's clamp ECE to 0.0062 — **better
than pair's 0.0088** — and, being monotonic, leaves dir_acc/AUC unchanged. The
fitted T≈2.5 just means the correct noise floor for clamp edges is
`se_diff ≈ 0.13 * 2.5 ≈ 0.32`, not 0.13. So single matches pair's out-range
calibration with a two-parameter post-process (separate SE for clamp vs in-range).

**(d) vs a *naive* (non-censoring) single, pair wins trivially** — but that's not
the comparison of interest. The noclip single drops all 286 censored peptides
entirely (0/59,913 coverage on the clamped endpoint), so it cannot rank out-range
pairs at all. Pair's real comparator is the censored single, which handles them.

**Net:** on out-range, pair beats a naive single and a single with *standard*
recalibration, but not the censored single with a clamp-aware SE. The only
pair-exclusive thing left is that it gets calibrated out-range confidence *for
free*, without anyone specifying a separate clamp SE — a convenience, not a
capability.

---

## 6. Verdict — does pair beat single?

No, not as a general or headline claim:

- **Regression:** wash.
- **`R2` directional confidence (the important application regime):** tie or
  single win.
- **`R3` directional confidence:** small pair edge (+0.01 to +0.03 dir_acc),
  3 of 4 backbones, tie on the 4th.
- **Out-range/censored data:** no advantage the censored single lacks —
  direction is a tie, calibration is a clamp-specific-SE post-process away.

The defensible finding is essentially **negative**: a single regression model,
scored as directional confidence with (i) regime-aware use of the known anchor
value and (ii) a clamp-specific SE, matches a purpose-built pairwise significance
model. The pair architecture does not earn its keep here.

If a pair claim is made at all, it must be narrow and honest: *when both molecules
are novel (`R3`), directly modeling the relationship gives a small, not-universal
directional-confidence edge, and pair's confidence is calibrated on out-range
edges out of the box.* That is a footnote, not a thesis.

---

## 7. Caveats

- **gin_vn is 1 split, graphgps is 8** — provisional; chemprop and attentivefp
  are full 10-split. The `R2` single-win is on 2 backbones and the `R3` pair edge
  on 3; both could shift as splits fill in.
- **Clamp bucket is ~11% and directionally easy** — read its numbers pooled.
- **The clamp-specific-T result is a leakage-free val→test recalibration** on
  chemprop; it should be reproduced on the other backbones before leaning on it,
  but the headline verdict does not depend on it — the `R2`/`R3` accuracy results
  already close the "pair beats single" case.
- **The earlier F1 / temperature-scaling section is removed** — it used the
  pre-fix single and is superseded; the calibration-free headline (§4) is
  unaffected by any monotonic recalibration.

---

## 8. Reproduce

```
# 1. Train per backbone (10 splits, resumable). loss.kind=significance_bce,
#    clip graphs, data.clamp_min_absdiff=0.21. chemprop -> `chemprop` env;
#    the other 4 backbones -> `mmp-unified`.
bash scripts/train_pair_chemprop_sig_clip_ep3000_all_splits.sh   # + per-backbone siblings

# 2. Inference -> per_pair_predictions.pkl (confidence schema) for all splits.
python scripts/main_infer_pair.py --baseline-dir experiments/pair_<backbone>_sig_clip_ep3000

# 3. Pooled eval: R2/R3 dir_acc/AUC/PR-AUC, pair vs regime-aware single.
python scripts/analyze_pair_significance_holdout.py   # run in mmp-unified
```

The regime-aware single confidence is
`scripts/analyze_pair_significance_holdout.py::_single_conf_edge` (R2 uses the
training anchor's true PAMPA_norm via `_load_split_roles`; R3 predicts both). The
out-range investigation (§5) — loss equivalence, directional-triviality of the
retained clamp edges, and the temperature-scaling calibration test — is a
read-only analysis over the same saved predictions plus `src/censored_loss.py`,
`src/pair_significance_loss.py`, and `src/pair_edge_sampler.py`; the
temperature-scaling script is not committed (constants-in-`__main__` throwaway).
```
