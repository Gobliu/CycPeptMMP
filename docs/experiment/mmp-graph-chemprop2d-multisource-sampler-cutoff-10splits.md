# Pair-Graph Sampler and Pair-Pool Cutoff — Multi-Source chemprop2d 10-Split

Run date: 2026-05-12.

Asks: under multi-source training (5 sources, CycPeptMPDB-4D), how much does
the **sampler** change (edge-uniform vs node-uniform) and the **pair-pool
cutoff** change (canonical 2/2/1/3/3 vs uniform 3 across all sources)
contribute to the final pair-eval numbers? Compared against the
single-peptide chemprop2d baseline (with anchor-truth substitution on R2)
as a reference point.

All three methods use the chemprop2d D-MPNN backbone at hf=128, depth=3,
dropout=0.0, fair-sweep hp (bs=50, max_lr=1e-3, ep=500/pat=100 for
pair-graph, ep=2000/pat=200 for chemprop). 10 strat_split folds.

---

## 1. Setup

| method            | training data            | sampler         | pair_dist_cutoff       |
|-------------------|--------------------------|-----------------|------------------------|
| cp + anchor       | multi-source single-pep  | n/a (chemprop)  | n/a (single-peptide)   |
| pg edge-uniform   | multi-source pair-graph  | edge-uniform    | 2/2/1/3/3 (canonical)  |
| pg node-uniform   | multi-source pair-graph  | node-uniform    | 3 across all sources   |

Run dirs:
- `experiments/chemprop_baseline_multisource_fair_hf128_ep2000/`
- `experiments/mmp_graph_multisource_fair_hf128/`
- `experiments/mmp_graph_multisource_fair_hf128_nodeuniform_cutoff3/`

Configs:
- cp: `scripts/train_chemprop_baseline_multisource_fair_hf128_ep2000.sh`
- pg edge-uniform: `config/matched_molecular_pair_graph_multisource_fair_hf128.yaml`
- pg node-uniform: `config/matched_molecular_pair_graph_multisource_fair_hf128_nodeuniform_cutoff3.yaml`

The two pair-graph configs differ on **two** axes (sampler and cutoff), so
their native eval pools differ in size (10,671 vs 50,549 R2_test pairs).
To decompose the two effects, every method is evaluated on **both** pools.

---

## 2. Eval protocol

- F1 / precision / recall: directional-classification accuracy in the
  binary {NEG, POS} zones with HARD = |Delta_y| <= tau, tau = 0.43 log10 P_app.
- Pair MAE: mean |Delta_y_pred - Delta_y_true|.
- **cp + anchor-truth substitution**: on R2 edges (one peptide in train),
  replace chemprop's prediction for the train-side peptide with the
  ground-truth label, so cp's pair-Delta_y uses the same anchor information
  the pair-graph implicitly has. On R3 (both held-out) no substitution
  applies. Same protocol as
  `mmp-graph-vs-chemprop-fair-hf128-kelly-10splits.md`.
- All values: per-split metric, then mean ± sigma across 10 splits.

Two pair pools used:
- **Canonical pool** (cutoff = 2/2/1/3/3): kelly=2, townsend=2, furukawa=1,
  naylor=3, wang=3. R2_test n ~ 10,671 / split.
- **Cutoff=3 pool**: cutoff=3 across all sources. R2_test n ~ 50,549 / split.

Edge-uniform was trained with canonical cutoffs but re-evaluated on the
cutoff=3 pool by reusing the saved checkpoint with cutoffs overridden in
the eval loader. cp + anchor was re-computed on the cutoff=3 pair set
using its existing per-peptide predictions.

---

## 3. Canonical pool (cutoff = 2/2/1/3/3)

```
┌──────────────────┬──────────────────┬──────────────────┬──────────────────┐
│ cell / metric    │ cp + anchor      │ edge-uniform     │ node-uniform     │
│                  │                  │                  │ (restricted to   │
│                  │                  │                  │  canonical pool) │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ R2_test ALL  F1  │ 0.6445 ± 0.024   │ 0.6289 ± 0.023   │ 0.6382 ± 0.025   │
│ R2_test ALL  MAE │ 0.1709 ± 0.010   │ 0.1750 ± 0.013   │ 0.1696 ± 0.010   │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ R2_test mul  F1  │ 0.6132 ± 0.025   │ 0.5954 ± 0.024   │ 0.6064 ± 0.026   │
│ R2_test mul  MAE │ 0.1774 ± 0.011   │ 0.1830 ± 0.014   │ 0.1778 ± 0.011   │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ R3_test ALL  F1  │ 0.4026 ± 0.058   │ 0.4399 ± 0.043   │ 0.4420 ± 0.044   │
│ R3_test ALL  MAE │ 0.2401 ± 0.013   │ 0.2436 ± 0.015   │ 0.2448 ± 0.011   │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ R3_test mul  F1  │ 0.3035 ± 0.074   │ 0.3737 ± 0.052   │ 0.3748 ± 0.037   │
│ R3_test mul  MAE │ 0.2555 ± 0.015   │ 0.2585 ± 0.016   │ 0.2594 ± 0.012   │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ n/split R2 ALL   │ 10671            │ 10671            │ 10671            │
│ n/split R2 mul   │ 8038             │ 8038             │ 8038             │
│ n/split R3 ALL   │ 676              │ 676              │ 676              │
│ n/split R3 mul   │ 509              │ 509              │ 509              │
└──────────────────┴──────────────────┴──────────────────┴──────────────────┘
```

mul = "multi" type (pairs differing by >=2 edits, ~75% of canonical pool).

---

## 4. Cutoff=3 pool

```
┌──────────────────┬──────────────────┬──────────────────┬──────────────────┐
│ cell / metric    │ cp + anchor      │ edge-uniform     │ node-uniform     │
│                  │ (on cutoff=3)    │ (on cutoff=3)    │ (native)         │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ R2_test ALL  F1  │ 0.7862 ± 0.012   │ 0.7672 ± 0.016   │ 0.7837 ± 0.013   │
│ R2_test ALL  MAE │ 0.1528 ± 0.009   │ 0.1644 ± 0.009   │ 0.1510 ± 0.007   │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ R2_test mul  F1  │ 0.7883 ± 0.012   │ 0.7688 ± 0.016   │ 0.7857 ± 0.013   │
│ R2_test mul  MAE │ 0.1529 ± 0.008   │ 0.1652 ± 0.009   │ 0.1514 ± 0.007   │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ R3_test ALL  F1  │ 0.6486 ± 0.033   │ 0.6546 ± 0.026   │ 0.6757 ± 0.026   │
│ R3_test ALL  MAE │ 0.2252 ± 0.012   │ 0.2267 ± 0.012   │ 0.2175 ± 0.010   │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ R3_test mul  F1  │ 0.6489 ± 0.033   │ 0.6561 ± 0.026   │ 0.6779 ± 0.026   │
│ R3_test mul  MAE │ 0.2270 ± 0.012   │ 0.2284 ± 0.012   │ 0.2185 ± 0.010   │
├──────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ n/split R2 ALL   │ 50549            │ 50549            │ 50549            │
│ n/split R2 mul   │ 47916            │ 47916            │ 47916            │
│ n/split R3 ALL   │ 3093             │ 3093             │ 3093             │
│ n/split R3 mul   │ 2926             │ 2926             │ 2926             │
└──────────────────┴──────────────────┴──────────────────┴──────────────────┘
```

mul ~ 95% of cutoff=3 pool (the extra cutoff=3 pairs are almost entirely
new multi-edit pairs from Townsend / Kelly / Furukawa).

---

## 5. dist=1 only (single-edit pairs, identical population across pools)

dist=1 pairs are included at any cutoff >= 1, so the canonical and
cutoff=3 pools have the **same** dist=1 pair set. Pure apples-to-apples.

```
┌──────────────────────────┬──────────────────┬──────────────────┬──────────────────┐
│ cell / metric            │ cp + anchor      │ edge-uniform     │ node-uniform     │
├──────────────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ R2_test dist=1 ALL  F1   │ 0.7302 ± 0.027   │ 0.7241 ± 0.024   │ 0.7282 ± 0.027   │
│ R2_test dist=1 ALL  MAE  │ 0.1511 ± 0.010   │ 0.1503 ± 0.011   │ 0.1447 ± 0.008   │
│ R2_test dist=1 ALL  n    │ 2632             │ 2632             │ 2632             │
├──────────────────────────┼──────────────────┼──────────────────┼──────────────────┤
│ R3_test dist=1 ALL  F1   │ 0.6361 ± 0.051   │ 0.6106 ± 0.065   │ 0.6181 ± 0.076   │
│ R3_test dist=1 ALL  MAE  │ 0.1938 ± 0.012   │ 0.1984 ± 0.015   │ 0.2008 ± 0.016   │
│ R3_test dist=1 ALL  n    │ 167              │ 167              │ 167              │
└──────────────────────────┴──────────────────┴──────────────────┴──────────────────┘
```

### Per-subtype (R2_test)

```
┌─────────────────────┬──────────────────┬──────────────────┬──────────────────┬─────┐
│ subtype             │ cp + anchor      │ edge-uniform     │ node-uniform     │ n   │
├─────────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ stereo       F1     │ 0.5000 ± 0.057   │ 0.4814 ± 0.052   │ 0.4728 ± 0.038   │1154 │
│ stereo       MAE    │ 0.1668 ± 0.014   │ 0.1694 ± 0.016   │ 0.1645 ± 0.012   │     │
├─────────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ methyl       F1     │ 0.5719 ± 0.043   │ 0.5450 ± 0.034   │ 0.5436 ± 0.031   │ 668 │
│ methyl       MAE    │ 0.1748 ± 0.014   │ 0.1749 ± 0.017   │ 0.1733 ± 0.014   │     │
├─────────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ side_chain   F1     │ 0.8901 ± 0.016   │ 0.9043 ± 0.021   │ 0.9147 ± 0.011   │ 762 │
│ side_chain   MAE    │ 0.1016 ± 0.013   │ 0.0944 ± 0.012   │ 0.0835 ± 0.009   │     │
├─────────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ family_swap  F1     │ 0.5069 ± 0.108   │ 0.4898 ± 0.164   │ 0.4689 ± 0.157   │  47 │
│ family_swap  MAE    │ 0.2298 ± 0.025   │ 0.2338 ± 0.031   │ 0.2389 ± 0.032   │     │
└─────────────────────┴──────────────────┴──────────────────┴──────────────────┴─────┘
```

### Per-subtype (R3_test, both held-out)

```
┌─────────────────────┬──────────────────┬──────────────────┬──────────────────┬─────┐
│ subtype             │ cp + anchor      │ edge-uniform     │ node-uniform     │ n   │
├─────────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ stereo       F1     │ 0.0348 ± 0.074   │ 0.1430 ± 0.139   │ 0.1795 ± 0.135   │  73 │
│ stereo       MAE    │ 0.2094 ± 0.026   │ 0.2150 ± 0.026   │ 0.2226 ± 0.033   │     │
├─────────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ methyl       F1     │ 0.3517 ± 0.153   │ 0.2820 ± 0.215   │ 0.3288 ± 0.177   │  41 │
│ methyl       MAE    │ 0.2396 ± 0.031   │ 0.2536 ± 0.038   │ 0.2547 ± 0.032   │     │
├─────────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ side_chain   F1     │ 0.8806 ± 0.045   │ 0.8958 ± 0.047   │ 0.8816 ± 0.041   │  48 │
│ side_chain   MAE    │ 0.1249 ± 0.014   │ 0.1146 ± 0.015   │ 0.1101 ± 0.016   │     │
├─────────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ family_swap  F1     │ 0.0000 ± 0.000   │ 0.1000 ± 0.316   │ 0.0500 ± 0.158   │   3 │
│ family_swap  MAE    │ 0.2794 ± 0.166   │ 0.3108 ± 0.178   │ 0.3079 ± 0.173   │     │
└─────────────────────┴──────────────────┴──────────────────┴──────────────────┴─────┘
```

R3 dist=1 family_swap n=3 per split is too small to interpret.

---

## 6. Headline

1. **The pair-pool cutoff change is the dominant effect**, not the sampler.
   R2_test ALL F1 jumps ~0.14 for every method when the eval pool widens
   from canonical to cutoff=3 (e.g. cp+anchor 0.6445 -> 0.7862). The
   widened pool adds high-|Delta_y| multi-edit pairs that are easier to
   classify directionally, inflating every method's headline number.

2. **On a fixed pool, all three methods are tied within sigma.**
   - Canonical R2_test ALL: cp+anchor 0.645, edge 0.629, node 0.638 — gaps
     <= 0.016, sigma ~ 0.024.
   - Cutoff=3 R2_test ALL: cp+anchor 0.786, edge 0.767, node 0.784 — gaps
     <= 0.019, sigma ~ 0.014.
   The sampler change (edge -> node) alone gives ~0 F1 on R2 and a small
   F1 lift only on R3.

3. **dist=1 ALL: methods are tied.** R2_test F1 0.7282-0.7302 across all
   3; R3_test F1 0.61-0.64 across all 3. The pair-graph siamese head adds
   no measurable advantage over chemprop + anchor on single-edit pairs.

4. **Per-subtype dist=1 effects are small and mixed.**
   - stereo / methyl: cp + anchor leads pair-graph by ~0.02 F1 (consistent
     across edge and node).
   - side_chain (Furukawa-heavy): pair-graph leads cp + anchor by ~0.02
     F1, MAE -0.02. Largest single-subtype gap and the only one above
     sigma.
   - family_swap: n too small.

5. **Edge-uniform under-performs slightly on cutoff=3** (F1 0.767 vs
   node 0.784 on R2_test ALL). The out-of-distribution effect is mild but
   consistent: edge-uniform's tighter training pool doesn't generalize as
   well to wider-distance pairs as node-uniform's cutoff=3 training does.

6. **Take-away**: the "node-uniform is much better than edge-uniform"
   headline that appeared in raw side-by-side eval was almost entirely
   the test pool, not the sampler. For an apples-to-apples sampler
   comparison, fix the eval pool first. The chemprop2d pair-graph
   architecture itself is roughly indistinguishable from chemprop2d
   single-peptide + anchor-truth across these multi-source 10-split
   evaluations.

---

## 7. Repro pointers

- cp + anchor on cutoff=3: compute Delta_y_pred = pred_i - pred_j from the
  existing chemprop per-peptide predictions for the cutoff=3 pair set
  (the node-uniform `per_pair_predictions.pkl` defines the pair set per
  split). Apply anchor-truth substitution on R2.
- edge-uniform on cutoff=3: re-run
  `scripts/main_eval_matched_molecular_pair_graph.py` against the edge-
  uniform checkpoints with `data.sources.<source>.pair_dist_cutoff: 3`
  overridden in each split's config. Outputs land in a separate
  `pair_eval/` directory.
- F1 / precision / recall use tau = 0.43, simple |Delta_y| > tau zone test
  (matches the per-split aggregator in
  `scripts/main_eval_matched_molecular_pair_graph.py`).
