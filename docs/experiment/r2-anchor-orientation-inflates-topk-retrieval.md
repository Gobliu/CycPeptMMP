# R2 anchor orientation inflates Top-K retrieval and within-series Spearman

**Date:** 2026-09-09
**Status:** Confirmed. Affects manuscript Table 2 (Top-3 column), Table 3 (both within-series
columns), Figure 3 (Top-K curves), and the two headline numbers in the abstract.
**Artifact affected:** `experiments/4_backbones_metrics.pkl`
**Producer:** `scripts/data_analysis/build_4_backbones_metrics.py`
**Consumers:** `figs/plot_fig4.py`, `figs/plot_fig5.py`

---

## 1. Summary

`build_4_backbones_metrics.py` groups R2 test edges into lead series with

```python
grouped = r2_edges.groupby("id_i")          # line 67
```

and then treats `id_i` as the training anchor and `id_j` as the test candidate:

```python
anchor_true_y = pampa_true[int(anchor_id)]  # line 79
p_preds = anchor_true_y - p_deltas          # line 89
```

`id_i` is the storage order chosen by the pair-graph builders. It is **not** the training
anchor. An R2 edge has one endpoint in train and one in test, but which endpoint lands in
`id_i` is arbitrary. On split 0, **47.4%** of R2 test edges have the *test* peptide in the
`id_i` position.

Two things follow.

1. Roughly half the "lead series" are anchored on a test peptide and rank **training**
   peptides. Both models saw those peptides during training, and single mode has effectively
   memorized them. This is not a lead-optimization measurement.
2. Genuine train-anchored series are truncated. A training anchor collects only the subset of
   its edges where it happened to sort into `id_i`; the rest are filed under the test peptide
   instead.

Correcting the orientation removes most of the reported pair-mode advantage.

---

## 2. The reproduction is exact

Running the committed logic reproduces the published artifact, so what follows is a
correction to that computation and not a different computation.

| Quantity | `4_backbones_metrics.pkl` / manuscript | Reproduction |
| :--- | :--- | :--- |
| Qualifying series (10 splits) | 10,150 | 10,150 |
| Chemprop Top-3 single / pair | 64.30% / 73.39% | 64.3% / 73.4% |
| GIN-VN Top-3 single / pair | 67.41% / 76.64% | 67.4% / 76.6% |
| GraphGPS Top-3 single / pair | 73.47% / 80.53% | 73.5% / 80.5% |
| AttentiveFP Top-3 single / pair | 58.88% / 63.93% | 58.9% / 63.9% |
| Chemprop within-series rho | 0.8590 / 0.8983 | 0.859 / 0.898 |

All four backbones match on both metrics.

---

## 3. Mechanism

Splitting the 10,150 published series by the role of the grouping key (Chemprop, 10 splits,
Top-3):

| Series type | Count | Share | Single | Pair | Gap |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Anchor in train — real lead series | 5,408 | 53.3% | 68.7% | 73.0% | +4.4 |
| Anchor in test — ranks train peptides | 4,742 | 46.7% | 59.1% | 73.7% | +14.6 |

The reported +9.1 is a blend of a genuine +4.4 and a +14.6 measured on series that are
backwards. Single mode is penalised hardest in the backwards half because its predictions
there are on compounds it was trained on, which is a regime the comparison was never meant to
include.

---

## 4. Corrected numbers

Orientation resolved by membership in `train_pids`, with `delta_y_pred` sign-flipped when the
orientation flips, and every training anchor receiving all of its incident edges. The
`N >= 10` filter and everything else is unchanged.

### 4.1 Top-K gap, percentage points, pair minus single

**As published**

| Top-K | Chemprop | GIN-VN | GraphGPS | AttentiveFP |
| :---: | ---: | ---: | ---: | ---: |
| 1 | +9.22 | +11.73 | +19.02 | +8.20 |
| 2 | +8.96 | +11.70 | +12.11 | +7.66 |
| 3 | +9.09 | +9.22 | +7.08 | +5.03 |
| 4 | +7.38 | +8.52 | +7.31 | +4.66 |
| 5 | +6.51 | +7.48 | +6.17 | +4.42 |

**Orientation fixed**

| Top-K | Chemprop | GIN-VN | GraphGPS | AttentiveFP |
| :---: | ---: | ---: | ---: | ---: |
| 1 | −1.29 | +0.68 | +6.16 | +1.32 |
| 2 | +0.86 | +1.77 | +5.30 | −0.66 |
| 3 | +1.90 | +1.04 | +2.89 | −1.74 |
| 4 | +1.56 | +1.10 | +2.63 | −0.60 |
| 5 | +1.00 | +0.91 | +2.24 | −0.65 |

### 4.2 Within-series Spearman

| Backbone | Published single / pair | Gap | Fixed single / pair | Gap |
| :--- | :--- | ---: | :--- | ---: |
| Chemprop | 0.859 / 0.898 | +0.039 | 0.744 / 0.747 | +0.003 |
| GIN-VN | 0.863 / 0.896 | +0.033 | 0.716 / 0.720 | +0.005 |
| GraphGPS | 0.883 / 0.906 | +0.023 | 0.728 / 0.747 | +0.019 |
| AttentiveFP | 0.797 / 0.835 | +0.038 | 0.684 / 0.657 | −0.027 |

### 4.3 Paired t-test across the 10 splits, orientation fixed

Uncorrected p-values for the Top-K gap.

| Top-K | Chemprop | GIN-VN | GraphGPS | AttentiveFP |
| :---: | ---: | ---: | ---: | ---: |
| 1 | 0.669 | 0.706 | 0.037 | 0.526 |
| 2 | 0.590 | 0.147 | 0.004 | 0.701 |
| 3 | 0.101 | 0.387 | 0.019 | 0.163 |
| 4 | 0.055 | 0.034 | 0.033 | 0.374 |
| 5 | 0.169 | 0.020 | 0.009 | 0.264 |

That is 20 tests with no multiple-comparison correction; Bonferroni at alpha 0.05 would
require p < 0.0025 and nothing clears it. GraphGPS holds the same sign and p < 0.05 at every
K, which is evidence in its own right. The other three do not show a consistent effect.

---

## 5. What survives

- Pair mode retains a Top-K advantage on **GraphGPS** across all K, and possibly on GIN-VN at
  large K.
- **Chemprop** shows no detectable advantage after correction (best p = 0.055).
- **AttentiveFP** reverses sign on both metrics.
- The abstract's "+9.40% Top-1", "+9.15% Top-3", and "0.8983 vs 0.8590" all come from the
  affected path and do not survive.
- The claim of statistically significant superiority "across all four architectures" does not
  survive.

The remaining gaps of 1 to 3 points sit against a fold-level SD of 2.5 to 3.9 points recorded
in `docs/experiment/4-backbones-10split-benchmark.md`, so the effect is at the edge of what
10 splits can resolve.

---

## 6. Related defects in the same metric, not fixed here

1. **The chance baseline is wrong and hardcoded.** `figs/plot_fig4.py` sets
   `_RANDOM_CHANCE_MEANS = [5.33, 10.67, 16.00, 21.34, 26.67]`, which is `K / 18.75` for a
   single assumed pool size. Series sizes actually range from 10 to 49 with a median of 13,
   and the correct baseline averages `K / N` per series. Computed properly: 7.2, 14.4, 21.6,
   28.8, 36.0. The drawn line is too low and too flat.
2. **Raw Hit@K is not comparable across K.** Chance rises from 7.2% to 36.0%, so headroom
   shrinks and the K = 5 column separates models least. Report the gain above chance as a
   fraction of the headroom alongside the raw value.
3. **The candidate pool is defined by the method under test.** Series are built from 4-axis
   graph neighbours, so the pairing rule determines the benchmark. Any future pairing-rule
   ablation would score each arm on a different test set. Define candidates by source
   membership instead, and let the pairing rule govern training edges only.
4. **Coverage.** Under the `N >= 10` filter the series come only from Townsend (54%),
   Furukawa (24%) and Kelly (22%). Wang, Naylor and Taechalertpaisarn have 5 to 6 test
   peptides per split and cannot contribute a series at all, so the retrieval result shares no
   population with the small-library claim in the Results.

---

## 7. Fix

Resolve the orientation before grouping, and flip the predicted difference with it.

```python
train_pids = {pid for pid, role in roles.items() if role == "train"}

series = collections.defaultdict(list)
for i, j in zip(edges["id_i"].astype(int), edges["id_j"].astype(int)):
    if i in train_pids:
        anchor, query, sign = i, j, +1.0
    elif j in train_pids:
        anchor, query, sign = j, i, -1.0
    else:
        raise ValueError(f"R2 edge with neither endpoint in train: ({i}, {j})")
    series[anchor].append((query, sign * pair_pred[(i, j)]))
```

With `delta_y_pred` stored as `y_i - y_j`, the candidate estimate is
`y_query = pampa_true[anchor] - sign * delta`, which reduces to the published expression only
when the anchor is `id_i`.

Assert before use that the reconstructed `delta_true` reproduces `y_query - y_anchor` from the
peptide table. Getting the sign wrong inverts a ranking silently and is not visible in any
aggregate.

---

## Appendix — verification script

Self-contained; reproduces every number in section 4. The NumPy shim is required because
`per_pair_predictions.pkl` was written under NumPy 2 while the `ensemformer` env runs
NumPy 1.

```python
import sys, numpy, numpy.core
for _m in ("numeric", "multiarray", "umath", "numerictypes", "_multiarray_umath"):
    if hasattr(numpy.core, _m):
        sys.modules["numpy._core." + _m] = getattr(numpy.core, _m)
sys.modules.setdefault("numpy._core", numpy.core)

import pathlib, collections, numpy as np, pandas as pd
from scipy.stats import ttest_rel, spearmanr

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
from src.data_paths import SPLIT_CSV, NOCLIP_SOURCES
from src.pair_edge_sampler import load_edge_pools
from src.performance_metrics import compute_hit_at_k

EXPERIMENTS = pathlib.Path("/home/liuw/GitHub/EnsemFormer/experiments")
KS = [1, 2, 3, 4, 5]
peptides = pd.read_csv(SPLIT_CSV)
pampa_true = dict(zip(peptides["CycPeptMPDB_ID"].astype(int),
                      peptides["PAMPA_norm"].astype(float)))


def series_metrics(single_dir, pair_dir, fix_orientation):
    fold = {k: {"single": [], "pair": [], "chance": []} for k in KS}
    rho = {"single": [], "pair": []}
    for split_k in range(10):
        pools, _ = load_edge_pools(SPLIT_CSV, NOCLIP_SOURCES, split_k=split_k)
        edges = pools["R2_test"]
        roles = dict(zip(peptides["CycPeptMPDB_ID"].astype(int),
                         peptides[f"strat_split_{split_k}"]))
        train_pids = {p for p, r in roles.items() if r == "train"}

        sp = pd.read_csv(EXPERIMENTS / single_dir / f"split{split_k}" / "run_0"
                         / "per_peptide_predictions.csv")
        single_pred = dict(zip(sp["CycPeptMPDB_ID"].astype(int), sp["pred"].astype(float)))

        pp = pd.read_pickle(EXPERIMENTS / pair_dir / f"split{split_k}" / "run_0"
                            / "per_pair_predictions.pkl")
        pp = pp[pp["regime"] == "R2_test"]
        pair_pred = {(int(a), int(b)): float(d)
                     for a, b, d in zip(pp["id_i"], pp["id_j"], pp["delta_y_pred"])}

        series = collections.defaultdict(list)
        for i, j in zip(edges["id_i"].astype(int), edges["id_j"].astype(int)):
            if fix_orientation:
                anchor, query, sign = (i, j, 1.0) if i in train_pids else (j, i, -1.0)
            else:
                anchor, query, sign = i, j, 1.0
            series[anchor].append((query, sign * pair_pred.get((i, j), np.nan)))

        acc = {k: {"single": [], "pair": [], "chance": []} for k in KS}
        rs, rp = [], []
        for anchor, items in series.items():
            if len(items) < 10:
                continue
            q = np.array([x[0] for x in items])
            delta = np.array([x[1] for x in items])
            y_true = np.array([pampa_true.get(int(c), np.nan) for c in q])
            y_single = np.array([single_pred.get(int(c), np.nan) for c in q])
            y_pair = pampa_true[int(anchor)] - delta
            m = ~(np.isnan(y_single) | np.isnan(y_pair) | np.isnan(y_true))
            n = int(m.sum())
            if n < 10:
                continue
            for k in KS:
                acc[k]["single"].append(compute_hit_at_k(pred=y_single[m], true=y_true[m], k=k))
                acc[k]["pair"].append(compute_hit_at_k(pred=y_pair[m], true=y_true[m], k=k))
                acc[k]["chance"].append(k / n)
            a, _ = spearmanr(y_single[m], y_true[m])
            b, _ = spearmanr(y_pair[m], y_true[m])
            if not (np.isnan(a) or np.isnan(b)):
                rs.append(a)
                rp.append(b)
        for k in KS:
            if acc[k]["single"]:
                for tag in ("single", "pair", "chance"):
                    fold[k][tag].append(np.mean(acc[k][tag]) * 100)
        if rs:
            rho["single"].append(np.mean(rs))
            rho["pair"].append(np.mean(rp))
    return fold, rho


BACKBONES = [
    ("Chemprop",    "single_chemprop2d_7sources",     "pair_chemprop2d_7sources"),
    ("GIN-VN",      "single_gin_vn_7sources",         "pair_gin_vn_7sources"),
    ("GraphGPS",    "single_graphgps_lr3e4_7sources", "pair_graphgps_lr3e4_7sources"),
    ("AttentiveFP", "single_attentivefp_7sources",    "pair_attentivefp_7sources"),
]

if __name__ == "__main__":
    for name, s_dir, p_dir in BACKBONES:
        pub, pub_rho = series_metrics(s_dir, p_dir, fix_orientation=False)
        fix, fix_rho = series_metrics(s_dir, p_dir, fix_orientation=True)
        print(f"\n=== {name} ===")
        for k in KS:
            a, b = np.mean(pub[k]["single"]), np.mean(pub[k]["pair"])
            c, d = np.mean(fix[k]["single"]), np.mean(fix[k]["pair"])
            _, pv = ttest_rel(np.array(fix[k]["pair"]), np.array(fix[k]["single"]))
            print(f"  K={k}  published {b - a:+6.2f}   fixed {d - c:+6.2f}"
                  f"  p={pv:.3f}  chance={np.mean(fix[k]['chance']):.1f}%")
        print(f"  rho  published {np.mean(pub_rho['pair']) - np.mean(pub_rho['single']):+.4f}"
              f"   fixed {np.mean(fix_rho['pair']) - np.mean(fix_rho['single']):+.4f}")
```
