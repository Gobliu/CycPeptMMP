# Pair y-level advantage: per-pair Delta quality vs anchor-averaging benefit

The cross-backbone table in `docs/experiment/single-vs-pair-4-backbones.md` shows Pair beating Single on per-peptide (y-level) test MAE for all four backbones. This doc decomposes that y-level gap into two mechanisms:

1. **Per-pair Delta predictor is intrinsically better** — Pair's pair-level Delta predictions, when projected to y via a *single* anchor edge, can already beat Single's direct y predictions.
2. **Anchor-averaging reduces noise** — Pair's y-level reconstruction averages over all R2_test edges incident to each held-out peptide; this averaging cancels independent errors regardless of the underlying predictor quality.

Both mechanisms reduce MAE, and they contribute *very different shares* across backbones.

## Setup

Held-out test peptide P. Anchor set A(P) = {T in train_pids : (P, T) is an edge in R2_test, dist <= 3}. Size n = n_anchors(P) >= 1. Test peptides with n = 0 are excluded (Pair cannot reconstruct them).

For each anchor T in A(P), the per-anchor y-reconstruction is:

```
y_pred(P | T) = y_true(T) + Delta_signed(P, T)
```

where `Delta_signed(P, T)` is the Pair prediction with the sign chosen so it represents "P relative to T" (the pair-graph stores `(i, j, Delta)` in a canonical orientation; `+Delta` if `i = P, j = T`, `-Delta` if `i = T, j = P`).

Per-anchor absolute error:

```
err(P, T) = | y_pred(P | T) - y_true(P) |
          = | y_true(T) + Delta_signed(P, T) - y_true(P) |
          = | Delta_signed(P, T) - Delta_true(P, T) |
```

(the second line uses `Delta_true(P, T) = y_true(P) - y_true(T)`).

## The three MAEs

All three are **peptide-uniform**: each peptide P contributes exactly one error number to the outer mean. The total test peptide count (with at least one anchor) is N.

**Single_MAE** (one direct prediction per peptide):

```
Single_MAE = (1 / N) * sum_P | y_single(P) - y_true(P) |
```

**Pair_full_MAE** (anchor-averaged y prediction per peptide — the current y/test number in the cross-backbone doc):

```
y_pred_full(P) = (1 / n) * sum_{T in A(P)} y_pred(P | T)
err_full(P)    = | y_pred_full(P) - y_true(P) |
Pair_full_MAE   = (1 / N) * sum_P err_full(P)
```

**Pair_1anchor_MAE** (no averaging — average the per-anchor errors *within* each peptide, then average across peptides):

```
err_1anchor(P)    = (1 / n) * sum_{T in A(P)} err(P, T)
Pair_1anchor_MAE   = (1 / N) * sum_P err_1anchor(P)
                  = (1 / N) * sum_P [ (1 / n_anchors(P)) * sum_{T in A(P)} err(P, T) ]
```

The key contrast: `Pair_full` takes `|mean(...)|`, `Pair_1anchor` takes `mean(|...|)`. By Jensen's inequality (`|x|` is convex):

```
err_full(P) = | (1/n) sum (y_pred(P|T) - y_true(P)) |
           <= (1/n) sum | y_pred(P|T) - y_true(P) | = err_1anchor(P)
```

So `Pair_full_MAE <= Pair_1anchor_MAE`, peptide by peptide and in aggregate. Equality holds for peptide P iff every anchor reconstruction has the same sign of error (no cancellation when averaging).

## Decomposition

Define:

```
total_gap         = Pair_full_MAE - Single_MAE              (negative -> Pair wins on y-level)
intrinsic_share   = Pair_1anchor_MAE - Single_MAE           (gap that exists without any averaging)
averaging_benefit = Pair_full_MAE - Pair_1anchor_MAE     (extra gain from averaging; always <= 0)
total_gap         = intrinsic_share + averaging_benefit
```

`intrinsic_share` answers: how much better is the per-pair Delta predictor than Single's direct y predictor? If negative, Pair wins per-pair without needing any aggregation trick. If positive, Pair is per-pair *worse* than Single and only catches up via averaging.

## Relation to R2_test/MAE in the cross-backbone doc

The per-anchor formula `err(P, T) = |Delta_signed(P, T) - Delta_true(P, T)|` is exactly the per-edge absolute error for R2_test. So `R2_test/MAE` and `Pair_1anchor_MAE` use the **same per-edge formula**, but they aggregate differently:

- `R2_test/MAE` (edge-uniform):
  `(1 / total_edges) * sum_{(P,T) in R2_test} err(P, T)`
  A peptide with k anchors contributes k errors -> degree-weighted.

- `Pair_1anchor_MAE` (peptide-uniform):
  Each peptide contributes its mean err once.

The two differ when anchor counts vary across peptides (they do — for chemprop, anchor count ranges 1 to 375 with median 76). The peptide-uniform `Pair_1anchor_MAE` is the matched comparison against `Single_MAE`, which is also peptide-uniform by construction.

Chemprop verify:
- `R2_test/MAE` (edge-uniform) = **0.1132**
- `Pair_1anchor_MAE` (peptide-uniform) = **0.1240**

The peptide-uniform number is larger because peptides with few anchors (Wang, Naylor — small libraries with sparse pair graphs) have higher per-anchor errors and get equal weight in the peptide-uniform aggregation but are downweighted in the edge-uniform one.

## Results across 4 backbones

All values are mean MAE over 10 splits, source=all, n_test_peptides ranges 4810-4890. Negative `Delta` is Pair winning.

| backbone    | Single_MAE | Pair_1anchor | Pair_full | total_gap | intrinsic | averaging | intrinsic share | averaging share |
|-------------|-------:|------------:|---------:|----------:|----------:|----------:|----------------:|----------------:|
| chemprop    | 0.1417 |      0.1240 |   0.1169 |  -0.0248  |   -0.0177 |   -0.0071 |          71.4 % |          28.6 % |
| gin_vn      | 0.1428 |      0.1464 |   0.1264 |  -0.0164  |   +0.0036 |   -0.0200 |         -21.6 % |         121.6 % |
| graphgps    | 0.1520 |      0.1463 |   0.1218 |  -0.0302  |   -0.0057 |   -0.0246 |          18.7 % |          81.3 % |
| attentivefp | 0.1526 |      0.1529 |   0.1434 |  -0.0091  |   +0.0004 |   -0.0095 |          -4.0 % |         104.0 % |

Shares are signed and sum to 100 % when the intrinsic share is positive. Negative intrinsic share means Pair is at-or-below Single per-pair (gin_vn, attentivefp); the anchor-averaging contribution then carries the full y-level win and the averaging share exceeds 100 %.

The anchor-averaging contribution is a **structural feature of the Pair deployment workflow**, not an experimental artefact. Whenever a test peptide P has anchor edges (pair-graph neighbours in train), Pair's y-level prediction averages over all available anchors at no extra training cost. This benefit is real and deployment-relevant. The decomposition isolates *where* the y-level win originates (intrinsic per-pair predictor quality vs. anchor-averaging noise reduction) so each backbone's story can be characterised; it does not imply the win is illusory.

Per-bin decomposition (by anchor count) is reproduced in `scripts/y_mae_vs_anchor_count.py` and the figures `docs/experiment/figures/y_mae_vs_anchor_count_<backbone>.png`. Across all four backbones, `averaging_benefit` saturates around -0.005 to -0.025 once a peptide has ~5+ anchors and does not grow with anchor count thereafter — consistent with per-anchor errors being **correlated** rather than independent (uncorrelated errors would give ~1/sqrt(n) decay).

## Discussion

The decomposition splits Pair's y-level advantage into two qualitatively different stories that depend on backbone:

- **chemprop**: per-pair Delta predictor is **genuinely better** than direct y predictor. 71 % of the y-level gap is from the predictor itself; averaging adds only 29 %. Chemprop's D-MPNN appears to learn pair-difference representations effectively.

- **graphgps**: mostly an averaging story. 81 % of the y-level gap is anchor-averaging benefit; only 19 % is intrinsic predictor quality. The PyG GraphGPS backbone learns Delta predictions that are only marginally better per-pair than Single's y predictions; the noise-reduction step does most of the work.

- **gin_vn**: per-pair Delta predictor is **at-or-below** Single (single-anchor reconstruction is +0.0036 MAE worse than Single, within seed noise). The anchor-averaging step contributes -0.0200, yielding a net y-level win of -0.0164. The entire y-level advantage is attributable to anchor-averaging noise reduction, not to better per-pair model quality — but the noise reduction is a real structural benefit available at deployment whenever the test peptide has anchors.

- **attentivefp**: similar to gin_vn but more extreme. Pair and Single are essentially tied per-pair (+0.0004, indistinguishable from noise). The full -0.0091 y-level gap comes from anchor-averaging.

A few implications worth flagging:

1. **The y-level cross-backbone table tells a deployment-realistic story but mixes two effects.** A reader sees "Pair beats Single on y-level for all 4 backbones" and may infer Pair's per-pair predictor is better across the board. The decomposition shows that's true for chemprop and partially for graphgps; for gin_vn and attentivefp, the y-level advantage is carried entirely by anchor-averaging noise reduction. Both effects are real and deployment-relevant; they just answer different questions.

2. **Delta-level metrics (R2_test, R3_test) are the matched signal for "is Pair's predictor intrinsically better?"** Those don't involve anchor-averaging and reflect the per-pair predictor quality directly. The R2_test cross-backbone table in `single-vs-pair-4-backbones.md` shows the per-pair picture: only chemprop wins decisively on R2_test, while gin_vn and attentivefp are at-or-below Single on point estimates.

3. **The anchor-averaging contribution comes for free at inference time** as long as the held-out peptide has anchor edges. This is a deployment-relevant feature of the Pair workflow, not an artefact. If Pair were ever deployed for a *completely novel* peptide with no pair-graph neighbours, only the intrinsic per-pair quality would remain — chemprop would still beat Single, but gin_vn and attentivefp likely would not.

## Reproducing

```
conda activate mmp-unified
python scripts/y_mae_vs_anchor_count.py
```

The script loops over all 4 backbones (PAIRINGS at top of `__main__`), prints headline numbers + per-bin breakdown to stdout, and writes one figure per backbone to `docs/experiment/figures/`.

## Caveats

- **Peptides with n_anchors = 0 are dropped.** For some splits and small libraries (Wang, Naylor) a handful of test peptides have no train-anchor edges within `dist=3` and are excluded from the Pair side of the comparison; the Single/Pair MAE comparison would be undefined for them.
- **Per-anchor errors are correlated.** The Pair model's Delta predictions for different (P, T) pairs share the P-side backbone features, so per-anchor errors for a fixed P are not independent. This is why the averaging benefit saturates around 5-10 anchors instead of decaying as 1/sqrt(n).
- **`Pair_full_MAE` here is peptide-uniform**, matching the y-level table in `single-vs-pair-4-backbones.md`. The R2_test cell in that same doc is edge-uniform — same per-edge formula, different aggregation; small numerical differences arise from the anchor-count skew.
