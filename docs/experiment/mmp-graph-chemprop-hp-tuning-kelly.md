# chemprop2d pair-graph hyperparameter tuning on Kelly (10 splits)

Tracking each hp tweak we make to the chemprop2d siamese-F pair model
(`scripts/main_train_matched_molecular_pair_graph.py`, kind=chemprop2d) on the
Kelly dataset, evaluated across all 10 kelly_split_<k> peptide-level splits.

The original chemprop baseline (hf=300, depth=3, old recipe) is in
`mmp-graph-vs-chemprop-baseline-kelly-10splits.md`. This doc adds tuning
sections on top.

Eval protocol (same as the baseline doc):
- Held-out regimes: R2_val / R2_test / R3_val / R3_test, peptide-level splits
- DIRECTIONAL = |delta_y| > 0.43; HARD = the rest
- Reported as MAE (lower better), F1 on DIRECTIONAL class (higher better)


## Section 1: width sweep — hf=128 vs hf=300

### Setup

|                                | hf=300 (baseline) | hf=128                                             |
| ------------------------------ | ----------------- | -------------------------------------------------- |
| backbone.chemprop2d.hidden_dim | 300               | 128                                                |
| backbone.chemprop2d.depth      | 3                 | 3                                                  |
| trainable params               | ~600k (uncounted) | 147k                                               |
| optimizer                      | Adam              | AdamW (weight_decay=1e-4)                          |
| gradient_clip_max_norm         | none              | 1.0                                                |
| max_epochs                     | 2000              | 500                                                |
| patience                       | 200               | 200                                                |
| typical wall time / split      | ~30+ min          | ~12-17 min                                         |
| sweep run dirs                 | split{0..9}/run_0 | split0/run_4, split{1..3}/run_2, split{4..9}/run_1 |

**Caveat: not a clean width-only comparison.** hf=128 also switched to AdamW +
grad clip + shorter max_epochs (the schedule we tuned for the painn3d run that
diverged at ep 17). So this section measures `(hf=300 + old recipe)` vs
`(hf=128 + new recipe)`, not pure width.

Both used:
- swap_aug=true, balance_by_zone=true, batch_size=64, lr=1e-3, seed=42
- backbone.chemprop2d.aggregation=norm (sum_per_peptide / 100)
- head.hidden_dim=300, head.dropout=0


### Held-out test side (10-split mean ± std, MAE in log10 P_app units)

| metric                  | hf=300          | hf=128          | delta (128-300) |
| ----------------------- | --------------- | --------------- | --------------- |
| R2_val/MAE              | 0.1390 ± 0.0089 | 0.1372 ± 0.0103 | -0.0018         |
| R2_test/MAE             | 0.1463 ± 0.0129 | 0.1479 ± 0.0094 | +0.0016         |
| R3_val/MAE              | 0.1962 ± 0.0163 | 0.1945 ± 0.0128 | -0.0017         |
| R3_test/MAE             | 0.2134 ± 0.0238 | 0.2167 ± 0.0173 | +0.0033         |
| R2_test/HARD/MAE        | 0.1336          | 0.1366          | +0.0031         |
| R2_test/DIRECTIONAL/MAE | 0.1887          | 0.1853          | -0.0034         |
| R2_test/type/D/L flip/MAE | 0.1346        | 0.1357          | +0.0011         |
| R2_test/F1_DIR          | 0.6783 ± 0.0261 | 0.6801 ± 0.0174 | +0.0018         |
| R3_test/F1_DIR          | 0.5291 ± 0.0464 | 0.5470 ± 0.0341 | +0.0179         |
| R2_test/accuracy        | 0.8579 ± 0.0150 | 0.8565 ± 0.0122 | -0.0014         |


### Per-split R2_test/MAE

| split | hf=300 | hf=128 | delta   |
| ----- | ------ | ------ | ------- |
| 0     | 0.1508 | 0.1504 | -0.0005 |
| 1     | 0.1383 | 0.1473 | +0.0090 |
| 2     | 0.1639 | 0.1650 | +0.0011 |
| 3     | 0.1391 | 0.1417 | +0.0026 |
| 4     | 0.1410 | 0.1332 | -0.0077 |
| 5     | 0.1454 | 0.1376 | -0.0078 |
| 6     | 0.1254 | 0.1532 | +0.0278 |
| 7     | 0.1433 | 0.1424 | -0.0009 |
| 8     | 0.1454 | 0.1540 | +0.0085 |
| 9     | 0.1704 | 0.1546 | -0.0158 |

5 wins, 5 losses for hf=128. Biggest swing is split 6 (hf=128 worse by 0.028).

### Per-split R2_test/F1_DIR

| split | hf=300 | hf=128 | delta   |
| ----- | ------ | ------ | ------- |
| 0     | 0.6706 | 0.6689 | -0.0016 |
| 1     | 0.6943 | 0.6820 | -0.0122 |
| 2     | 0.6860 | 0.6690 | -0.0170 |
| 3     | 0.6844 | 0.7032 | +0.0188 |
| 4     | 0.6727 | 0.7025 | +0.0298 |
| 5     | 0.6755 | 0.7001 | +0.0247 |
| 6     | 0.7307 | 0.6766 | -0.0541 |
| 7     | 0.6693 | 0.6833 | +0.0140 |
| 8     | 0.6739 | 0.6598 | -0.0141 |
| 9     | 0.6252 | 0.6552 | +0.0300 |


### Per-split training-time best R2_val/MAE

| split    | hf=300     | hf=128     | delta       |
| -------- | ---------- | ---------- | ----------- |
| 0        | 0.1362     | 0.1272     | -0.0090     |
| 1        | 0.1549     | 0.1491     | -0.0058     |
| 2        | 0.1319     | 0.1227     | -0.0092     |
| 3        | 0.1399     | 0.1315     | -0.0084     |
| 4        | 0.1307     | 0.1292     | -0.0015     |
| 5        | 0.1278     | 0.1306     | +0.0028     |
| 6        | 0.1381     | 0.1380     | -0.0001     |
| 7        | 0.1512     | 0.1464     | -0.0048     |
| 8        | 0.1453     | 0.1516     | +0.0063     |
| 9        | 0.1342     | 0.1454     | +0.0112     |
| **mean** | **0.1390** | **0.1372** | **-0.0018** |


### Findings

1. **Test-side performance is essentially equivalent.** All test deltas are
   within 0.004 except R3_test/F1_DIR (+0.018 for hf=128). hf=128 wins R2_test
   on 5 splits, loses on 5; same picture on F1_DIR. No systematic winner.

2. **Val improves slightly with hf=128 (-0.0018), but the val gain does not
   transfer to test.** R2_test, R3_test slightly worse (+0.002, +0.003). The
   smaller model finds a better val ceiling but the gain is overfitting to val.

3. **hf=128's std is lower across splits** on R2_test (0.009 vs 0.013) and
   R3_test (0.017 vs 0.024). More consistent across splits even when its mean
   is slightly worse on average.

4. **R3_test/F1_DIR is the one clear hf=128 win (+0.018).** Better directional
   classification on the toughest cell. Real but small.

### Net read

On test, hf=128 ≈ hf=300. No reason to prefer the larger model. Saving 4x
params and ~half the wall time at no test cost is essentially free, and the
new training recipe (AdamW + clip + max_epochs=500) doesn't break anything.

The val/test gap (val improves, test doesn't) is a small overfitting signal.
Both models cap out at R2_test/MAE ~0.146 / F1_DIR ~0.68 — that's where
chemprop2d on this dataset ceilings.

To untangle width vs recipe, the clean test would be either hf=300 with the
new recipe, or hf=128 with the old recipe. We didn't run those because hf=128
is already at the ceiling.


## Section 2: depth sweep — depth=2 vs depth=3 (hf=128 fixed)

### Setup

Only `backbone.chemprop2d.depth` changes; everything else (hf=128, AdamW + clip
recipe, swap_aug, balance_by_zone, batch_size=64, lr=1e-3, head, seed=42) is
held constant from Section 1's hf=128 column.

chemprop's D-MPNN uses **weight-tied message passing** — the same W_h matrix is
applied at every iteration. So `depth=2` vs `depth=3` does not change the
parameter count (both 147,162 trainable params). Depth changes only the
receptive-field hops per atom.

depth=2 sweep run dirs: split0/run_5, split{1..3}/run_3, split{4..9}/run_2.


### Best R2_val/MAE per split (training-time, single rep frame)

| split    | hf=300 d=3 | hf=128 d=3 | hf=128 d=2 | delta (d=2 − d=3 @ hf=128) |
| -------- | ---------- | ---------- | ---------- | -------------------------- |
| 0        | 0.1362     | 0.1272     | 0.1512     | +0.0240                    |
| 1        | 0.1549     | 0.1491     | 0.1751     | +0.0260                    |
| 2        | 0.1319     | 0.1227     | 0.1380     | +0.0153                    |
| 3        | 0.1399     | 0.1315     | 0.1516     | +0.0201                    |
| 4        | 0.1307     | 0.1292     | 0.1591     | +0.0299                    |
| 5        | 0.1278     | 0.1306     | 0.1427     | +0.0121                    |
| 6        | 0.1381     | 0.1380     | 0.1577     | +0.0197                    |
| 7        | 0.1512     | 0.1464     | 0.1682     | +0.0218                    |
| 8        | 0.1453     | 0.1516     | 0.1608     | +0.0092                    |
| 9        | 0.1342     | 0.1454     | 0.1473     | +0.0019                    |
| **mean** | **0.1390** | **0.1372** | **0.1552** | **+0.0180**                |


### Findings

1. **depth=2 is decisively worse on every split.** Range +0.002 to +0.030, mean
   +0.0180 (~13% relative MAE increase). No split where d=2 beats d=3.

2. **depth=2 hf=128 (0.1552) is also worse than the original hf=300 d=3
   baseline (0.1390) by +0.0162.** Cutting the receptive field hurts more than
   the entire width-and-recipe combination from Section 1 helps.

3. **Two MP iterations are not enough receptive field for the cyclic peptide
   topology.** A 7-10 mer cyclic peptide can have shortest-path diameters of
   5+ atoms across the ring; with only 2 hops, atoms on opposite sides of the
   ring never aggregate each other's information.


### Held-out test side (10-split mean ± std)

| metric           | d=3             | d=2             | delta (d=2 − d=3) |
| ---------------- | --------------- | --------------- | ----------------- |
| R2_val/MAE       | 0.1372 ± 0.0103 | 0.1552 ± 0.0114 | +0.0180           |
| R2_test/MAE      | 0.1479 ± 0.0094 | 0.1583 ± 0.0121 | +0.0104           |
| R3_val/MAE       | 0.1945 ± 0.0128 | 0.2110 ± 0.0132 | +0.0165           |
| R3_test/MAE      | 0.2167 ± 0.0173 | 0.2210 ± 0.0304 | +0.0044           |
| R2_test/HARD/MAE | 0.1366          | 0.1461          | +0.0095           |
| R2_test/DIR/MAE  | 0.1853          | 0.1992          | +0.0138           |
| R2_test/D/L flip | 0.1357          | 0.1435          | +0.0078           |
| R2_test/F1_DIR   | 0.6801 ± 0.0174 | 0.6526 ± 0.0235 | -0.0275           |
| R3_test/F1_DIR   | 0.5470 ± 0.0341 | 0.4957 ± 0.0369 | -0.0512           |
| R2_test/accuracy | 0.8565 ± 0.0122 | 0.8473 ± 0.0142 | -0.0092           |


### Per-split held-out test (R2_test and R3_test only)

R2_test/MAE — d=2 worse on **every split** (10/10):

| split | d=3    | d=2    | delta  |
| ----- | ------ | ------ | ------ |
| 0     | 0.1504 | 0.1557 | +0.0053 |
| 1     | 0.1473 | 0.1554 | +0.0081 |
| 2     | 0.1650 | 0.1848 | +0.0198 |
| 3     | 0.1417 | 0.1435 | +0.0017 |
| 4     | 0.1332 | 0.1447 | +0.0115 |
| 5     | 0.1376 | 0.1554 | +0.0178 |
| 6     | 0.1532 | 0.1630 | +0.0098 |
| 7     | 0.1424 | 0.1533 | +0.0109 |
| 8     | 0.1540 | 0.1699 | +0.0159 |
| 9     | 0.1546 | 0.1574 | +0.0027 |

R3_test/MAE — roughly tied (5 wins each):

| split | d=3    | d=2    | delta   |
| ----- | ------ | ------ | ------- |
| 0     | 0.2085 | 0.2132 | +0.0048 |
| 1     | 0.2057 | 0.2066 | +0.0008 |
| 2     | 0.2481 | 0.2872 | +0.0391 |
| 3     | 0.2031 | 0.1991 | -0.0040 |
| 4     | 0.1972 | 0.1913 | -0.0059 |
| 5     | 0.1961 | 0.1908 | -0.0053 |
| 6     | 0.2243 | 0.2273 | +0.0029 |
| 7     | 0.2200 | 0.2096 | -0.0104 |
| 8     | 0.2316 | 0.2546 | +0.0230 |
| 9     | 0.2321 | 0.2307 | -0.0014 |


### Net read

d=3 > d=2 on test, but the test-side gap is meaningfully smaller than the val
gap suggested:

1. **R2_test MAE penalty +0.010 vs val penalty +0.018** — test signal is half.
2. **R3_test MAE roughly tied** (mean delta +0.004, 5 wins each). R3 sample
   sizes are small (n=550-600) and depth doesn't move them cleanly.
3. **F1 takes a bigger hit than MAE** — R2_test/F1_DIR -0.028, R3_test/F1_DIR
   -0.051. d=2 mispredicts the directional class more often even when MAE
   moves less.

**Conclusion:** d=3 stays as the recommended depth. R2_test goes 10/10 for d=3
and F1 trends consistently against d=2. But the val→test attenuation here is
a reminder not to skip test eval based on val-only signals (memory note:
`feedback_test_eval_required.md`).


## Section 3: head-dropout sweep — 0 vs 0.2 vs 0.4 (hf=128, d=3 fixed)

### Setup

Only `head.dropout` changes; backbone (chemprop2d hf=128, depth=3, dropout=0)
and training schedule (AdamW + clip + max_epochs=500 + patience=200) are held
constant from Section 1's hf=128 column.

The head is the concat-MLP that takes the two pooled peptide vectors and
predicts the pair delta:

    [emb_A, emb_B] -> Linear(2*128 -> 300) -> ReLU -> Dropout(p) -> Linear(300 -> 1)

Backbone dropout is left at 0 in this sweep.

| dropout | run dirs                                            | config                                                            |
| ------- | --------------------------------------------------- | ----------------------------------------------------------------- |
| 0       | split0/run_4, split{1..3}/run_2, split{4..9}/run_1  | matched_molecular_pair_graph_chemprop_hf128_d3_headdrop00.yaml \* |
| 0.2     | split0/run_6, split{1..3}/run_4, split{4..9}/run_3  | matched_molecular_pair_graph_chemprop_hf128_d3_headdrop02.yaml    |
| 0.4     | split0/run_7, split{1..3}/run_5, split{4..9}/run_4  | matched_molecular_pair_graph_chemprop_hf128_d3_headdrop04.yaml    |

\* The dropout=0 runs are the hf=128 column from Section 1; no separate
"headdrop00" config — that config is `..._chemprop_hf128_d2.yaml` with
depth flipped back to 3 (or any earlier hf=128 d=3 run).


### Held-out test side (10-split mean ± std, MAE in log10 P_app units)

| metric                  | drop=0          | drop=0.2        | drop=0.4        | Δ 0->0.2 | Δ 0.2->0.4 |
| ----------------------- | --------------- | --------------- | --------------- | -------- | ---------- |
| R1/MAE (train)          | 0.0191 ± 0.0115 | 0.0359 ± 0.0115 | 0.0469 ± 0.0064 | +0.0168  | +0.0110    |
| R2_val/MAE              | 0.1372 ± 0.0103 | 0.1229 ± 0.0108 | 0.1218 ± 0.0099 | -0.0142  | -0.0011    |
| **R2_test/MAE**         | 0.1479 ± 0.0094 | **0.1323 ± 0.0120** | 0.1357 ± 0.0121 | -0.0157 | **+0.0034** |
| R3_val/MAE              | 0.1945 ± 0.0128 | 0.1735 ± 0.0154 | 0.1661 ± 0.0139 | -0.0210  | -0.0074    |
| **R3_test/MAE**         | 0.2167 ± 0.0173 | **0.1910 ± 0.0218** | 0.1926 ± 0.0218 | -0.0256 | +0.0015    |
| R2_test/HARD/MAE        | 0.1366 ± 0.0068 | 0.1186 ± 0.0113 | 0.1208 ± 0.0090 | -0.0180  | +0.0022    |
| R2_test/DIRECTIONAL/MAE | 0.1853 ± 0.0270 | 0.1780 ± 0.0239 | 0.1854 ± 0.0264 | -0.0073  | +0.0075    |
| R3_test/HARD/MAE        | 0.1919 ± 0.0130 | 0.1618 ± 0.0137 | 0.1628 ± 0.0078 | -0.0301  | +0.0011    |
| R3_test/DIRECTIONAL/MAE | 0.2959 ± 0.0423 | 0.2852 ± 0.0533 | 0.2882 ± 0.0551 | -0.0107  | +0.0030    |
| R2_test/accuracy        | 0.8565 ± 0.0122 | 0.8723 ± 0.0128 | 0.8693 ± 0.0141 | +0.0158  | -0.0030    |
| R2_test/F1_DIR          | 0.6801 ± 0.0174 | 0.6974 ± 0.0228 | 0.6879 ± 0.0220 | +0.0174  | -0.0095    |
| R3_test/accuracy        | 0.7914 ± 0.0305 | 0.8129 ± 0.0345 | 0.8172 ± 0.0327 | +0.0215  | +0.0043    |
| R3_test/F1_DIR          | 0.5470 ± 0.0341 | 0.5489 ± 0.0407 | 0.5564 ± 0.0526 | +0.0019  | +0.0075    |


### Per-split training-time best R2_val/MAE

| split    | drop=0     | drop=0.2   | drop=0.4   | Δ 0.2-0    | Δ 0.4-0.2  |
| -------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| 0        | 0.1272     | 0.1223     | 0.1219     | -0.0049    | -0.0004    |
| 1        | 0.1491     | 0.1399     | 0.1416     | -0.0092    | +0.0017    |
| 2        | 0.1227     | 0.1169     | 0.1256     | -0.0058    | +0.0087    |
| 3        | 0.1315     | 0.1148     | 0.1137     | -0.0167    | -0.0011    |
| 4        | 0.1292     | 0.1221     | 0.1124     | -0.0071    | -0.0097    |
| 5        | 0.1306     | 0.1004     | 0.1070     | -0.0302    | +0.0066    |
| 6        | 0.1380     | 0.1256     | 0.1230     | -0.0124    | -0.0026    |
| 7        | 0.1464     | 0.1337     | 0.1311     | -0.0127    | -0.0026    |
| 8        | 0.1516     | 0.1261     | 0.1184     | -0.0255    | -0.0077    |
| 9        | 0.1454     | 0.1274     | 0.1232     | -0.0180    | -0.0042    |
| **mean** | **0.1372** | **0.1229** | **0.1218** | **-0.0142** | **-0.0011** |


### Per-split R2_test/MAE

| split | drop=0 | drop=0.2 | drop=0.4 |
| ----- | ------ | -------- | -------- |
| 0     | 0.1504 | 0.1237   | 0.1308   |
| 1     | 0.1473 | 0.1211   | 0.1244   |
| 2     | 0.1650 | 0.1486   | 0.1587   |
| 3     | 0.1417 | 0.1182   | 0.1251   |
| 4     | 0.1332 | 0.1315   | 0.1377   |
| 5     | 0.1376 | 0.1353   | 0.1421   |
| 6     | 0.1532 | 0.1352   | 0.1273   |
| 7     | 0.1424 | 0.1197   | 0.1217   |
| 8     | 0.1540 | 0.1367   | 0.1397   |
| 9     | 0.1546 | 0.1530   | 0.1494   |

drop=0.2 wins R2_test on 10/10 splits over drop=0. drop=0.4 vs drop=0.2 is
3 wins / 7 losses (0.4 wins on splits 6, 9, and roughly ties on 4-5).


### Per-split R3_test/MAE

| split | drop=0 | drop=0.2 | drop=0.4 |
| ----- | ------ | -------- | -------- |
| 0     | 0.2085 | 0.1681   | 0.1695   |
| 1     | 0.2057 | 0.1700   | 0.1753   |
| 2     | 0.2481 | 0.2290   | 0.2348   |
| 3     | 0.2031 | 0.1727   | 0.1739   |
| 4     | 0.1972 | 0.1744   | 0.1879   |
| 5     | 0.1961 | 0.1971   | 0.1991   |
| 6     | 0.2243 | 0.1955   | 0.1858   |
| 7     | 0.2200 | 0.1771   | 0.1763   |
| 8     | 0.2316 | 0.2115   | 0.2219   |
| 9     | 0.2321 | 0.2150   | 0.2012   |

drop=0.2 wins R3_test on 9/10 splits over drop=0 (loses split 5 by 0.001).
drop=0.4 vs drop=0.2 is 3 wins / 7 losses again — same picture as R2_test.


### Findings

1. **drop=0 -> drop=0.2 is a clear win on every metric.** R2_test MAE
   -0.016 (-10.6% relative), R3_test MAE -0.026 (-11.8% relative); 10/10
   splits improve on R2_test and 9/10 on R3_test. Train MAE almost doubles
   (0.019 -> 0.036), confirming we were overfitting at drop=0 and the head
   regularizer closes part of the train↔test gap.

2. **drop=0.2 -> drop=0.4 is a wash on test.** Val MAE keeps creeping down
   (R2_val -0.001, R3_val -0.007) but test MAE moves the wrong way on R2
   (+0.003) and is flat on R3 (+0.002). R2_test acc/F1 worsen, R3_test
   acc/F1 improve a touch — no consistent direction. Train MAE rises again
   (0.036 -> 0.047), so the model is being regularized harder but not
   generalising any better.

3. **0.4 is past the sweet spot, not at it.** Val keeps improving because
   it was the early-stop selection criterion — the network has more
   freedom to find a smooth val solution under heavier dropout — but that
   smoothness doesn't transfer to held-out test.


### Net read

**Pick head dropout = 0.2.** It is a clean regularization win on all
held-out test metrics; pushing further to 0.4 doesn't generalise.

The remaining train↔test gap at drop=0.2 (train 0.036 vs test 0.132) is
still large, so there is likely room for additional regularization at a
different site. Worth trying next: **backbone (chemprop MPNN) dropout** at
0.1–0.2, with head.dropout fixed at 0.2.
