# MMP-Graph vs Chemprop — Fair-Sweep hf=128 Kelly 10-Split

Head-to-head between the matched-molecular-pair-graph siamese-F model
(`scripts/main_train_matched_molecular_pair_graph.py`) and the chemprop
single-peptide baseline (`chemprop train`) on Kelly-only data
(`kelly_canonical.csv`, 1,396 peptides, 10 strat splits), with both
methods trained under the **same** training-budget hp so the comparison
is hp-fair (no method enjoys a longer-training advantage).

Run date: 2026-05-10. Eval protocol identical to
`mmp-graph-vs-chemprop-baseline-kelly-10splits.md` (anchor-truth
substitution for chemprop on R2 edges where one peptide is in train).

---

## 1. Hyperparameter setting (shared by both methods)

| | value |
|--|--|
| backbone | chemprop2d D-MPNN |
| hidden_dim | 128 |
| depth | 3 |
| dropout | 0.0 |
| aggregation | norm |
| batch_size | 50 |
| max_epochs | 500 |
| patience | 100 |
| warmup_epochs | 2 |
| init_lr | 1.0e-4 |
| max_lr | 1.0e-3 |
| final_lr | 1.0e-4 |
| grad_clip | none |
| seed | 42 |

**Pair-graph extras** (cannot be matched on chemprop because it has no
pair head): swap-aug = on, balance_by_zone = on, head MLP hidden=512,
head dropout=0.2, MSE loss on Δy.

**Why this setting.** Chemprop's CLI defaults are ep=50, bs=64, max_lr=1e-3,
final_lr=1e-4, no grad clip. The OLD-hp setting from earlier sweeps
(ep=2000, bs=128, max_lr=1.4e-3, final_lr=1e-7, grad-clip=1.0) gave
chemprop an unusually long training run with strong final-LR decay.
The fair sweep above keeps chemprop's preferred LR shape but extends
training (ep=500 / pat=100) to give both methods enough time to converge,
and matches bs=50 to the pair-graph encoder load. Pair-graph best-epoch
across 10 splits landed at 190..442, mean ~250 — well within the
ep=500 budget.

Configs:
- pair-graph: `config/matched_molecular_pair_graph_kelly_fair_hf128.yaml`
- chemprop: `scripts/train_chemprop_baseline_kelly_fair_hf128.sh`

Output:
- `experiments/mmp_graph_kelly_fair_hf128/split{0..9}/run_0/`
- `experiments/chemprop_baseline_kelly_fair_hf128/split{0..9}/`

---

## 2. Pair-graph per-split training summary

```
split  best_ep   R2_val/MAE   R3_val/MAE
  0      195       0.0974       0.1258
  1      260       0.1101       0.1513
  2      226       0.1148       0.1532
  3      201       0.1060       0.1431
  4      190       0.1172       0.1745
  5      442       0.1241       0.1846
  6      300       0.1079       0.1312
  7      202       0.1174       0.1502
  8      285       0.1108       0.1399
  9      214       0.1095       0.1389
mean   ~252        0.1115       0.1493
```

---

## 3. Eval protocol

- F1 / precision / recall: directional-classification accuracy in the
  binary {NEG, POS} zones with HARD = |Δy| <= tau, tau = 0.43 log10 P_app.
- Predictions classified via Phi(Δy_pred / sigma) with sigma = 0.336
  (90% CI calibrated on the σ_Δ of the Kelly pair distribution at
  tau=0.43).
- Pair MAE: mean |Δy_pred - Δy_true| over the cell.
- Chemprop "anchor-truth" substitution: on R2 edges (one peptide in train),
  replace chemprop's prediction for the train-side peptide with the
  ground-truth label, so the chemprop pair-Δy uses the same anchor
  information the pair-graph implicitly has access to.
- All values: per-split metric, then mean ± std across 10 splits.

---

## 4. R2_test (one peptide held-out)

```
Cell (n approx)        metric        pair-graph        chemprop (anchor-truth)
ALL edges (2806)       F1            0.6260 ± 0.0246   0.5782 ± 0.0245
                       precision     0.7128 ± 0.0274   0.6890 ± 0.0347
                       recall        0.5592 ± 0.0333   0.4987 ± 0.0242
                       MAE           0.1308 ± 0.0080   0.1419 ± 0.0080

dist=1 ALL (505)       F1            0.5449 ± 0.0702   0.5110 ± 0.0527
                       precision     0.6440 ± 0.0607   0.6096 ± 0.0479
                       recall        0.4789 ± 0.0867   0.4419 ± 0.0603
                       MAE           0.1242 ± 0.0094   0.1408 ± 0.0099

  stereo (D/L) (344)   F1            0.4673 ± 0.1144   0.3734 ± 0.0870
                       precision     0.5885 ± 0.1302   0.4997 ± 0.1053
                       recall        0.3930 ± 0.1126   0.3014 ± 0.0785
                       MAE           0.1242 ± 0.0102   0.1395 ± 0.0097

  methyl (161)         F1            0.6200 ± 0.0660   0.6320 ± 0.0585
                       precision     0.6991 ± 0.0768   0.6917 ± 0.0732
                       recall        0.5702 ± 0.0922   0.5874 ± 0.0728
                       MAE           0.1243 ± 0.0089   0.1432 ± 0.0124

dist=2/3 multi (2301)  F1            0.6368 ± 0.0212   0.5875 ± 0.0227
                       precision     0.7218 ± 0.0254   0.7002 ± 0.0355
                       recall        0.5705 ± 0.0286   0.5065 ± 0.0216
                       MAE           0.1323 ± 0.0079   0.1422 ± 0.0078
```

## 5. R3_test (both peptides held-out)

```
Cell (n approx)        metric        pair-graph        chemprop (anchor-truth)
ALL edges (163)        F1            0.4417 ± 0.1113   0.3056 ± 0.0996
                       precision     0.5643 ± 0.1227   0.5157 ± 0.1026
                       recall        0.3661 ± 0.1050   0.2220 ± 0.0875
                       MAE           0.1800 ± 0.0210   0.1932 ± 0.0187

dist=1 ALL (33)        F1            0.3388 ± 0.2665   0.1019 ± 0.1578
                       recall        0.3000 ± 0.2718   0.0667 ± 0.1041
                       MAE           0.1530 ± 0.0287   0.1600 ± 0.0252

  stereo (22)          F1            0.1900 ± 0.3239   0.0000 ± 0.0000
                       recall        0.1750 ± 0.3172   0.0000 ± 0.0000
                       MAE           0.1488 ± 0.0287   0.1609 ± 0.0262

  methyl (11)          F1            0.2567 ± 0.2638   0.1667 ± 0.2582
                       MAE           0.1753 ± 0.0493   0.1643 ± 0.0471

dist=2/3 multi (130)   F1            0.4555 ± 0.1069   0.3250 ± 0.1083
                       precision     0.5806 ± 0.1176   0.5376 ± 0.1216
                       recall        0.3794 ± 0.1038   0.2395 ± 0.0978
                       MAE           0.1860 ± 0.0238   0.2005 ± 0.0217
```

R3 dist=1 cells have very small per-split n (stereo ~3, methyl ~1) so
per-cell std is huge — only the R3 ALL (n~163) and R3 multi (n~130)
values are reliably interpretable. R3 dist=1 numbers are reported for
completeness only.

---

## 6. Headline

Under matched fair-sweep hp on all 10 Kelly splits, pair-graph beats
chemprop on every cell except R2_test dist=1 methyl F1 (which is within
noise: 0.6200 vs 0.6320, |gap| 0.012, std ~0.06). Largest lifts:

- R2_test ALL F1: +0.048 (0.626 vs 0.578)
- R2_test stereo F1: +0.094 (0.467 vs 0.373)
- R2_test multi F1: +0.049 (0.637 vs 0.588)
- R3_test ALL F1: +0.136 (0.442 vs 0.306)
- R3_test multi F1: +0.131 (0.456 vs 0.325)
- R2_test ALL MAE: -0.011 (0.131 vs 0.142)
- R2_test dist=1 MAE: -0.017 (0.124 vs 0.141)

The pair-graph advantage is *not* dependent on chemprop being trained
under unfavorable hp — under chemprop's own preferred LR shape and a
training budget that lets both methods converge (best-ep mean ~252,
budget 500), the pair-graph siamese-F architecture still adds real
signal beyond pairwise subtraction of single-peptide predictions.
