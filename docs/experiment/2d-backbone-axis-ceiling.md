# 2D backbone ceiling: per-axis PR-AUC at dist=1

## Motivation

The cross-backbone Single vs Pair comparison in `single-vs-pair-4-backbones.md` answers "is Pair the right training mode?" — yes, across all 4 of our 2D backbones. This doc starts a different question: **how high can 2D backbones reach, axis by axis?**

Each pair-graph edge at dist=1 belongs to exactly one of four single-axis types: methyl, stereo, side_chain, family_swap. If 2D backbones already saturate the achievable PR-AUC on some axes, pursuing 3D/4D representations is wasted effort there. If they plateau well below the achievable ceiling on others, those axes are where richer geometric representations might pay off.

## Setup

PR-AUC at R2_test, cutoff τ=0.43, source=all, Pair-mode, ep3000, 4 backbones × 10 splits. Family_swap is omitted from the main table: n_pos median = 2 per R2_test split, PR-AUC swings between 0.03 and 1.00, R3_test PR-AUC is undefined because n_pos = 0 in every split.

Sample sizes per split (median):

| axis        | n_edges | n_pos | base rate |
|-------------|--------:|------:|----------:|
| side_chain  |     658 |   257 |      39 % |
| methyl      |     607 |    88 |      14 % |
| stereo      |    1057 |    75 |       7 % |
| family_swap |      40 |     2 |       5 % (omitted) |

## Per-axis PR-AUC across 4 backbones (Pair, R2_test, mean ± sd over 10 splits)

| axis       | chemprop      | gin_vn        | graphgps      | attentivefp   |
|------------|---------------|---------------|---------------|---------------|
| side_chain | 0.978 ± 0.009 | 0.954 ± 0.008 | 0.969 ± 0.012 | 0.965 ± 0.013 |
| methyl     | 0.564 ± 0.051 | 0.540 ± 0.057 | 0.515 ± 0.085 | 0.517 ± 0.081 |
| stereo     | 0.471 ± 0.041 | 0.399 ± 0.054 | 0.355 ± 0.080 | 0.359 ± 0.065 |

Ranking is consistent across backbones: **side_chain >> methyl > stereo**.

## On absolute PR-AUC vs lift over chance

PR-AUC is bounded above by 1.0 and below by the base rate. The maximum achievable lift over base rate is `1 / base`, which depends on the axis:

| axis        | base | max lift = 1/base | chemprop Pair lift | % of ceiling reached |
|-------------|-----:|------------------:|------------------:|---------------------:|
| side_chain  | 0.39 |             2.56× |             2.51× |                 98 % |
| methyl      | 0.14 |             7.14× |             4.03× |                 56 % |
| stereo      | 0.07 |            14.29× |             6.73× |                 47 % |

The two framings rank axes in **opposite orders**:
- **Absolute PR-AUC** ("if the model flags a pair as large-Δ_y, can I trust it?"): side_chain >> methyl > stereo.
- **Lift over base rate** ("how much skill above random?"): stereo > methyl > side_chain.

The lift-over-base-rate ordering is misleading because lift has a base-rate-dependent ceiling. Side_chain reaches 98 % of its 2.56× ceiling — it's effectively saturated. Stereo's 6.73× lift looks impressive but is only 47 % of its 14.3× ceiling.

A Cohen's-kappa-style normalization,

```
normalized = (PR-AUC - base_rate) / (1 - base_rate)
```

(0 = random, 1 = perfect) collapses the two framings and matches the absolute ranking:

| axis       | absolute PR-AUC (chemprop) | base | normalized |
|------------|---------------------------:|-----:|-----------:|
| side_chain |                      0.978 | 0.39 |      0.964 |
| methyl     |                      0.564 | 0.14 |      0.494 |
| stereo     |                      0.471 | 0.07 |      0.431 |

Under any honest "fraction of available skill captured" metric, the ranking is side_chain >> methyl > stereo.

## Why this ranking, structurally

- **side_chain swaps** create large graph perturbations — multiple atoms added/removed/swapped, paired with a wide |Δ_y| distribution (~39 % cross τ). Any 2D backbone that distinguishes residue identity will pick up the signal. The task is solved.
- **methyl swaps** add or remove a single methyl group: small graph edit, narrow |Δ_y| (~14 % cross τ). 2D backbones see the bond-level change but the permeability effect is muted, leaving moderate signal-to-noise. Half-solved.
- **stereo flips** change only chirality: **no graph-topology change, no node-feature change** in a vanilla 2D-graph featurization. A 2D message-passing network has no native way to distinguish R vs S at a stereocenter — the only handle is whatever stereo-tag features the loader injects (OGB chirality tag in PyG, chirality tag in chemprop). Combined with the narrowest |Δ_y| range (~7 % cross τ), this is where 2D representations are weakest. Barely halfway from random.

The per-axis ranking aligns with **how much of the underlying structural change a 2D graph can actually represent**.

## Forward-looking: where 3D/4D might pay off

- **stereo**: clearest place for 3D representations to help. PaiNN-style equivariant 3D backbones encode atom-relative geometry directly and should distinguish R from S at every chiral center without needing tag features. The 47 % ceiling-reached number suggests substantial headroom remains.
- **methyl**: 3D might help via small-scale conformational differences; unclear how large the effect is in cyclic peptides where local conformation is constrained. The 56 % ceiling-reached leaves room to test.
- **side_chain**: already near the absolute ceiling (98 %) with 2D backbones. Moving to 3D probably won't add much here.
- **4D / trajectory-aware** representations are orthogonal: they capture conformational ensembles rather than static geometry, which may matter more for permeability prediction overall than for chirality detection specifically.

The natural next experiment is a painn3d sweep on the same Pair-noclip-ep3000 protocol, with per-axis PR-AUC reported in the same format as the table above.

## Caveats

- **R2_test only.** R3_test PR-AUC at dist=1 has n_pos = 3-10 per split (vs 75-257 for R2_test); per-split swings make the comparison too noisy for axis rankings.
- **family_swap omitted** for the same reason — too few positives per split (1-4 for R2_test, 0 for R3_test).
- **Pair-mode only.** Single shows the same axis ranking but with uniformly lower PR-AUC; see `single-vs-pair-4-backbones.md` for the Single vs Pair comparison.
- **"2D backbone" here means** chemprop2d, gin_vn, graphgps, attentivefp. painn3d has not yet been swept; that comparison is the natural next step.
- **PR-AUC reorientation.** The cutoff τ=0.43 is on `|Δ_y|`, and the score is reoriented so positives are large-magnitude pairs regardless of sign. See `docs/design/evaluation-metrics.md`.
