# MMP-Graph vs Chemprop — Multi-Source vs Kelly-Only Training, Kelly Evaluation

Asks: when we expand training from Kelly-only (1,396 peptides) to the full
multi-source CycPeptMPDB-4D (5,142 peptides across 5 libraries), how does
performance on Kelly evaluation change for (a) single-peptide chemprop
D-MPNN and (b) the pair-aware MMP-graph siamese-F model? Run on 10
strat_splits with matched fair-sweep hp.

Run date: 2026-05-10 to 2026-05-11. Pair-eval protocol identical to
`mmp-graph-vs-chemprop-fair-hf128-kelly-10splits.md` (anchor-truth
substitution for chemprop on R2 train-side endpoints).

---

## 1. Setup

Four training configurations, all at hf=128 with otherwise identical
fair-sweep hp:

| config | data | epochs / patience |
|--|--|--|
| cp K-only | Kelly only (kelly_canonical.csv, 1396 pept) | 2000 / 200 |
| cp multi | All 5 sources (CycPeptMPDB-4D_postWuXi.csv, 5142 pept) | 2000 / 200 |
| pg K-only | Kelly only | 500 / 100 |
| pg multi | All 5 sources | 500 / 100 |

Pair-graph epoch budgets are 4x smaller because pair-graph processes
~10x more training instances per epoch (edges vs peptides) and
balance_by_zone resampling further inflates the effective gradient
steps per epoch.

Shared hp: backbone chemprop2d D-MPNN with hidden_dim=128, depth=3,
dropout=0.0, aggregation=norm; bs=50; max_lr=1e-3, final_lr=1e-4,
warmup=2; no grad clip; seed=42. Pair-graph head: MLP hidden=512,
dropout=0.2, MSE on Delta_y, swap-aug, balance_by_zone.

Per-source pair_dist_cutoff (multi-source config):
- kelly: 2, townsend: 2, furukawa: 1, naylor: 3, wang: 3.

Source CSVs / configs:
- `config/matched_molecular_pair_graph_kelly_fair_hf128.yaml`
- `config/matched_molecular_pair_graph_multisource_fair_hf128.yaml`
- `scripts/train_chemprop_baseline_kelly_fair_hf128_ep2000.sh`
- `scripts/train_chemprop_baseline_multisource_fair_hf128_ep2000.sh`
- `scripts/train_pair_graph_kelly_fair_hf128_all_splits.sh`
  (ep=500 variant referenced via the K-only fair-sweep doc)
- `scripts/train_pair_graph_multisource_fair_hf128_all_splits.sh`

---

## 2. Training data composition

```
source            n_peptides  pair-cutoff   edges_in_cutoff   edges/node
2020_Townsend          2960          2            43,062         14.55
2021_Kelly             1396          2            17,724         12.70
2018_Naylor              54          3               602         11.15
2016_Furukawa           670          1             5,451          8.14
2015_Wang                62          3               169          2.73
total                  5142                       67,008         13.03
```

Effective sampling proportion per epoch:

| source | chemprop % (peptide-prop) | pair-graph % (edge-prop) | Delta pg vs cp |
|--|--|--|--|
| 2020_Townsend | 57.6 | 64.3 | +6.7 |
| 2021_Kelly    | 27.1 | 26.5 | -0.6 |
| 2016_Furukawa | 13.0 |  8.1 | -4.9 |
| 2018_Naylor   |  1.1 |  0.9 | -0.2 |
| 2015_Wang     |  1.2 |  0.3 | -0.9 |

Kelly's training-time weight is essentially identical for both methods
(~27%), so any Kelly-evaluation difference is not driven by sampling
proportion.

---

## 3. Multi-source models — per-source R2_test (10 splits)

```
source              n/split    pg multi F1      cp multi F1   pg multi MAE   cp multi MAE
2021_Kelly             2857    0.603 ± 0.034    0.572 ± 0.041   0.127           0.144
2020_Townsend          6842    0.575 ± 0.026    0.607 ± 0.022   0.204           0.190
2016_Furukawa           838    0.894 ± 0.025    0.879 ± 0.020   0.097           0.102
2018_Naylor             108    0.769 ± 0.057    0.816 ± 0.072   0.172           0.159
2015_Wang                24    0.354 ± 0.277    0.549 ± 0.229   (small n)
```

Per source x dist=1 type (cells with n/split >= 5):

```
source         type         n/split   pg multi F1     cp multi F1
2021_Kelly     stereo           353   0.443 ± 0.077   0.381 ± 0.063
2021_Kelly     methyl           178   0.581 ± 0.073   0.605 ± 0.072
2020_Townsend  family_swap       47   0.490 ± 0.156   0.507 ± 0.102
2020_Townsend  methyl           464   0.541 ± 0.035   0.565 ± 0.036
2020_Townsend  stereo           729   0.499 ± 0.056   0.535 ± 0.059
2016_Furukawa  side_chain       743   0.907 ± 0.019   0.891 ± 0.015
2016_Furukawa  stereo            71   0.384 ± 0.258   0.446 ± 0.243
2018_Naylor    side_chain        17   nan             nan
```

Under multi-source training, pair-graph wins **Kelly** (all cells
except methyl) and **Furukawa side_chain** (the bulk of Furukawa's
edges). Chemprop wins **Townsend**, **Naylor**, and **Wang**. The
asymmetry by source roughly tracks sampling weight: chemprop wins
where its peptide-proportional sampling gives it more training signal.

---

## 4. Kelly evaluation — full 4-way (10 splits)

### F1 on Kelly R2_test

```
cell             n/split    cp K-only       cp multi       cp DeltaF1   pg K-only       pg multi       pg DeltaF1
ALL                 2857    0.634 ± 0.023   0.572 ± 0.041   -0.062   0.626 ± 0.025   0.603 ± 0.034   -0.023
dist=1 ALL           531    0.559 ± 0.027   0.502 ± 0.057   -0.056   0.545 ± 0.070   0.517 ± 0.073   -0.028
  stereo             353    0.451 ± 0.068   0.381 ± 0.063   -0.070   0.467 ± 0.114   0.443 ± 0.077   -0.024
  methyl             178    0.657 ± 0.068   0.605 ± 0.072   -0.053   0.620 ± 0.066   0.581 ± 0.073   -0.039
dist=2/3 multi      2326    0.644 ± 0.025   0.582 ± 0.042   -0.062   0.637 ± 0.021   0.614 ± 0.031   -0.023
```

### MAE on Kelly R2_test

```
cell             n/split    cp K-only       cp multi       cp DeltaMAE   pg K-only       pg multi       pg DeltaMAE
ALL                 2857    0.131 ± 0.009   0.144 ± 0.012   +0.013    0.131 ± 0.008   0.127 ± 0.008   -0.003
dist=1 ALL           531    0.129 ± 0.011   0.144 ± 0.014   +0.014    0.124 ± 0.009   0.121 ± 0.009   -0.004
  stereo             353    0.129 ± 0.010   0.142 ± 0.013   +0.012    0.124 ± 0.010   0.120 ± 0.011   -0.004
  methyl             178    0.128 ± 0.014   0.147 ± 0.018   +0.019    0.124 ± 0.009   0.122 ± 0.006   -0.002
dist=2/3 multi      2326    0.132 ± 0.009   0.144 ± 0.012   +0.013    0.132 ± 0.008   0.129 ± 0.008   -0.003
```

Headline:
- Adding non-Kelly data to training **hurts Kelly F1** for both
  methods, but chemprop loses ~2.7x more than pair-graph (-0.062 vs
  -0.023 on Kelly ALL).
- **Kelly MAE diverges by direction**: chemprop **degrades** under
  multi-source (+0.013), pair-graph slightly **improves** (-0.003).
  Pair-aware training extracts something useful from non-Kelly pairs
  even though it doesn't translate to F1 gain.
- **Kelly stereo (D/L flip)** is the clearest architecture win:
  pair-graph beats chemprop in every config — K-only 0.467 vs 0.451,
  multi 0.443 vs 0.381. The pair-aware inductive bias on single-axis
  chirality is robust to training-set choice.

---

## 5. Per-split detail (Kelly ALL F1)

Aggregate means smoothed over bimodal pair-graph behavior; per-split
data show pair-graph multi-source helping on 3 of 10 splits, hurting
on 7. Chemprop multi-source hurts on 10 of 10.

```
split   cp K-only   cp multi    cp DeltaF1    pg K-only   pg multi    pg DeltaF1
  0      0.592       0.507      -0.086    0.626       0.589      -0.036
  1      0.638       0.613      -0.025    0.661       0.607      -0.055
  2      0.635       0.594      -0.041    0.662       0.641      -0.022
  3      0.631       0.522      -0.109    0.610       0.563      -0.047
  4      0.614       0.554      -0.060    0.624       0.637      +0.013
  5      0.610       0.535      -0.074    0.619       0.638      +0.018
  6      0.679       0.565      -0.113    0.603       0.530      -0.074
  7      0.634       0.609      -0.025    0.579       0.592      +0.013
  8      0.658       0.580      -0.078    0.647       0.618      -0.028
  9      0.647       0.641      -0.007    0.629       0.612      -0.017
mean     0.634       0.572      -0.062    0.626       0.603      -0.023
```

---

## 6. Headline

Two-line conclusion:

1. **Multi-source training does not help Kelly evaluation** for either
   architecture. Both methods lose F1 on every Kelly cell when
   non-Kelly libraries are added.

2. **Pair-aware training is library-shift robust**: pair-graph absorbs
   multi-source contamination ~3x better than single-peptide chemprop
   on Kelly F1, and improves rather than degrades Kelly MAE. The
   asymmetry traces to target structure: chemprop fits absolute
   PAMPA_norm (library-conditional), pair-graph fits Delta_y where
   library-specific baselines cancel.

This does not mean multi-source training is useful — for a deployed
Kelly model, train on Kelly. The robustness result is meaningful only
if you cannot avoid heterogeneous training data (e.g., a single
production model serving multiple libraries).

The clean architectural win is **Kelly dist=1 stereo**: pair-graph
beats chemprop regardless of training-set choice, +0.016 F1 K-only and
+0.062 F1 under multi-source. The advantage is small in absolute terms
(both ~0.40-0.50 F1) but consistent across configurations.

Output:
- `experiments/chemprop_baseline_kelly_fair_hf128_ep2000/`
- `experiments/chemprop_baseline_multisource_fair_hf128_ep2000/`
- `experiments/mmp_graph_kelly_fair_hf128/`
- `experiments/mmp_graph_multisource_fair_hf128/`
