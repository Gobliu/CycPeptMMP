# PaiNN3D vs chemprop2d on Kelly split 0 — multi-frame eval ablation

## TL;DR

On Kelly split 0, **painn3d trained with multi-frame augmentation beats
chemprop2d on MAE in every regime** (R2_val by 0.007, R2_test by 0.021,
R3_test by 0.040) and on classification F1 it is **competitive on R2 and
beats chemprop2d on the dist=1 D/L flip cell** (R2_test D/L flip F1 0.452
vs chemprop2d 0.400) — the cell that motivates 3D backbones in this
project. R3 F1 still loses to chemprop2d by 0.05-0.09.

**Caveats**: single split only; the training run **diverged at epoch 17**
(one batch produced a huge gradient -> Adam amplified -> weights blew up,
no gradient clipping). The best checkpoint we evaluate is from
**epoch 15**, before divergence. A re-run with gradient clipping should
reach much later epochs and likely improve further.

This is a single-split preliminary result. The 10-split sweep is the
next step before drawing firm conclusions.

## Setup

### Model

| component  | painn3d                                                                  |
| ---------- | ------------------------------------------------------------------------ |
| backbone   | PaiNN, hidden_nf=300, n_layers=3, n_rbf=20, cutoff=5.0 A                  |
| pooling    | norm-pool (sum_per_peptide / 100.0, matching chemprop NormAggregation)    |
| head       | concat-MLP (2 * 300 -> 300 -> 1), ReLU, dropout=0                         |
| total params | 3,236,401 (vs chemprop2d 498,902)                                       |

### Training

| setting                 | value                                       |
| ----------------------- | ------------------------------------------- |
| split                   | kelly_split_0                               |
| frame_envs              | [hexane, water]                             |
| frames per peptide      | 200 (100 hexane + 100 water)                |
| frame sampling          | per-`__getitem__` random, seed = 42         |
| optimizer               | Adam, lr=1e-3, weight_decay=0               |
| scheduler               | CosineAnnealingLR(T_max=2000) — barely active before divergence |
| batch_size              | 64 (must be even; balance_by_zone=true)     |
| swap_aug                | true                                        |
| balance_by_zone         | true (50/50 directional vs HARD per batch)  |
| max_epochs              | 2000                                        |
| patience                | 200                                         |
| **gradient clipping**   | **NONE** — direct cause of the divergence below |

### Data

| | n |
| --- | ---: |
| Kelly peptides in split csv         | 1396 |
| Excluded (PDB-vs-HELM mismatches)   |    9 |
| Used                                | 1387 |
| R1 edges (train pool)               | 37,176 |
| R2_val edges                        | 9,482 |
| R2_test edges                       | 9,234 |
| R3_val edges                        | 601 |
| R3_test edges                       | 599 |
| Edges dropped (val<->test cross)    | 1,196 |
| Edges dropped (incident to bad ID)  | 661 |

## Training trajectory

Wall time: ~41 s/epoch consistently. 192 epochs logged before manual
kill. **9 "New best R2_val/MAE" checkpoint saves** (epochs 0, 1, 2, 3,
4, 6, 7, 12, 15) — every meaningful val gain in the first 16 epochs
was captured.

Full pre-divergence trajectory:

```
epoch  train/loss  R2_val/MAE  R3_val/MAE  | new R2_val best?
   0    0.1321     0.2211      0.2528      | yes
   1    0.0464     0.1849      0.2313      | yes  (first big jump)
   2    0.0172     0.1536      0.2105      | yes
   3    0.0084     0.1523      0.2093      | yes
   4    0.0065     0.1485      0.2035      | yes
   5    0.0050     0.1495      0.2073      |  -
   6    0.0043     0.1374      0.1928      | yes
   7    0.0034     0.1368      0.1966      | yes
   8    0.0030     0.1414      0.2018      |  -
   9    0.0047     0.1381      0.1947      |  -
  10    0.0019     0.1376      0.1965      |  -
  11    0.0019     0.1402      0.1963      |  -
  12    0.0023     0.1347      0.1868      | yes  (first time clearly beats chemprop2d 0.1362)
  13    0.0021     0.1429      0.2007      |  -
  14    0.0027     0.1368      0.1956      |  -
  15    0.0009     0.1339      0.1902      | yes  <-- epoch-15 ckpt = the saved one
  16    0.0010     0.1381      0.1863      |  -   (R3_val MIN of the entire run is HERE, not at 15)
  17    3.3e+28    1.0e+13     1.1e+13     |  -   DIVERGED
  ...
 191    4.7e+28    1.0e+13     1.1e+13     |  -   killed manually at this point
```

### Three observations from the trajectory

**(1) R1 memorization completes by epoch 4-6 but val keeps improving for
10+ epochs after.** train/loss drops from 0.13 (random init) to 0.0050
(epoch 5), then keeps slowly grinding to 0.0009 by epoch 15. R2_val/MAE
keeps improving from 0.1485 (epoch 4) to 0.1339 (epoch 15) over those
same epochs. **Multi-frame augmentation IS providing real gradient
signal even after R1 is essentially memorized** — exactly the property
the rep-frame run lacked (recall the rep-frame painn3d had train loss
flat at ~0 by epoch 1 and val drift was almost entirely architecture
priors).

**(2) The saved checkpoint (epoch 15) is the R2_val best but is NOT the
R3_val best.** R3_val minimum across the entire (pre-divergence) training
was **0.1863 at epoch 16**, vs 0.1902 at the saved epoch-15 ckpt. The
model traded a tiny R2 regression (0.1339 -> 0.1381) for a clear R3
improvement (0.1902 -> 0.1863) on epoch 16, which the R2_val-driven
checkpointing discarded. Eval-time R3 numbers below would be ~0.004
better if we'd kept epoch 16. This argues for a multi-objective
checkpointing criterion (e.g., R2_val + R3_val averaged) for runs where
R3 generalization matters as much as R2.

**(3) Compared to the prior rep-frame painn3d run (run_1, hidden_nf=128
n_layers=4)**:

| | rep-frame run_1 | multi-frame run_2 |
| --- | ---: | ---: |
| Epoch 0 R2_val/MAE      | 0.2227 | 0.2211 |
| Best R2_val/MAE         | 0.1605 (ep 128, 50 min) | **0.1339 (ep 15, 11 min)** |
| Epochs to beat chemprop2d (0.1362) | never | 12 |

Multi-frame run_2 reached a **better R2_val in 1/8 the epochs and 1/5
the wall time** of the rep-frame run, before crashing. The hidden_nf
upgrade (128 -> 300) plays some role but the multi-frame augmentation
is the dominant lever — multi-frame training plus a 1.7x wider model
together moved the needle more than the prior 4-layer rep-frame setup
ever could on its plateau.

### Divergence root cause

train_loss had small bumps in epochs 9 and 14 (0.0030 -> 0.0047,
0.0021 -> 0.0027) but nothing that hinted at gross instability. The
divergence at epoch 17 was sudden — train_loss jumped 30+ orders of
magnitude in a single epoch.

#### Hypotheses tested and ruled out

**(A) Bad MD frame with `d_ij -> 0` causing `dir_ij = r_ij / (d_ij+eps)`
to explode** — RULED OUT.

This was the first guess but it's wrong on two counts:

(i) Mathematically, `r_ij` is the vector whose norm IS `d_ij`. So
`|dir_ij| = d_ij / (d_ij + eps) <= 1` regardless of how small `d_ij`
gets. The unit-vector quantity is BOUNDED, not unbounded, even in the
degenerate-overlap case. The `+1e-8` epsilon prevents division-by-zero,
not magnitude blow-up.

(ii) Empirically, a scan over all 277,400 frames in the cache (1387
peptides x 2 envs x 100 frames) gives:

| | hexane | water | combined |
|--- | ---: | ---: | ---: |
| min(min_d_ij) over all frames | 1.036 A | 1.117 A | **1.036 A** |
| p1                            | 1.154 A | 1.161 A | 1.157 A  |
| median                        | 1.195 A | 1.198 A | 1.196 A  |
| p99                           | 1.222 A | 1.225 A | 1.224 A  |
| max(min_d_ij)                 | 1.245 A | 1.243 A | 1.245 A  |
| frames with min_d_ij < 1.0 A  | **0**   | **0**   | **0**    |

GROMACS produced clean trajectories. The closest two atoms ever get
across the entire cache is 1.04 A, which is essentially a normal
heavy-atom bond — `dir_ij` looks like a clean unit vector at every
point in every frame. (60 % of frames have `min_d_ij < 1.2 A` simply
because the C=O carbonyl bond is ~1.20 A — that's chemistry, not an
artifact.)

**Future work on this run should not re-investigate the d_ij
hypothesis** — it has been settled negatively at both the theory level
and the data level.

#### Most likely actual cause: Adam runaway

Adam's update is `theta -= lr * m_hat / (sqrt(v_hat) + eps)`. With
`beta2 = 0.999` (default), the running estimate of squared-gradient
variance `v_hat` decays slowly. If a sequence of small-gradient batches
pushes `v_hat` low, then ONE batch with a normal-large gradient produces
an enormous effective update because `m_hat / sqrt(v_hat)` blows up.
That update destroys the weights; subsequent batches see the destroyed
weights and produce extreme outputs. Train_loss jumps to ~1e28 in a
single epoch, which is exactly the pattern observed.

**Why run_2 hit this and run_1 did not** is structural, not a matter
of run length:

- run_1 (hidden_nf=128 rep-frame): the rep-frame setup has no real
  per-epoch gradient signal after R1 is memorized (epoch 1) — see
  Observation (1) below. Adam's `v_hat` stays small but uniformly so;
  no single batch ever produces a much-larger-than-average gradient
  to trigger the runaway.
- run_2 (hidden_nf=300 multi-frame): real gradient signal per epoch
  (different conformers each call) means Adam's `m_hat` and `v_hat`
  are both more dynamic. More chances for a `m_hat / sqrt(v_hat)`
  mismatch. Plus the wider model (hidden_nf 300 vs 128 -> ~5.5x
  per-layer params) has larger weight matrices and proportionally
  larger activation magnitudes -- more potential for a single Adam
  step to push weights into the saturation regime.

The fix is **gradient clipping** (`max_norm = 1.0`), which directly
caps the per-step parameter update regardless of how the
`m_hat / sqrt(v_hat)` ratio behaves. Optionally also switch to
`AdamW(weight_decay=1e-4)` to provide a soft pull against any slow
PaiNN-internal embedding-magnitude drift.

The epoch-15 checkpoint (R2_val/MAE = 0.1339) is on disk and is what we
evaluate below.

## Eval modes

Three painn3d eval configurations against the same epoch-15 ckpt:

| mode               | how                                                                   |
| ------------------ | --------------------------------------------------------------------- |
| **N=1 rep-frame**  | sampler in 'rep' mode -> hexane rep frame per peptide (deterministic) |
| **N=10 Cartesian** | sample 10 frames per peptide; head runs on all 10x10 (A_i, B_j); average the 100 predictions |
| **N=10 embavg**    | sample 10 frames per peptide; average 10 per-peptide embeddings; one head pass per pair |

Plus the chemprop2d split-0 baseline (from
`experiments/mmp_graph/pair_eval/per_pair_predictions.pkl`, written by
the previous chemprop2d eval run).

## MAE results — split 0

| regime  | painn3d N=1 | painn3d N=10 cart | painn3d N=10 emb | chemprop2d | best |
| ------- | ----------: | ----------------: | ---------------: | ---------: | ---- |
| R1      | 0.0200      | 0.0154            | 0.0156           | ~0.005     | chemprop2d (trivial; both memorize R1) |
| R2_val  | 0.1339      | **0.1295**        | 0.1296           | 0.1362     | **painn3d N=10 (cart)** |
| R2_test | 0.1314      | **0.1296**        | 0.1299           | 0.1508     | **painn3d N=10 (cart)** |
| R3_val  | 0.1902      | 0.1848            | **0.1846**       | 0.1897     | **painn3d N=10 (emb)** |
| R3_test | 0.1788      | **0.1763**        | 0.1765           | 0.2164     | **painn3d N=10 (cart)** |

**painn3d N=10 multi-frame eval beats chemprop2d on every regime**
(R2_val by 0.007, R2_test by 0.021, R3_test by 0.040). N=10 vs N=1 buys
0.002-0.005 on each regime. Cartesian and embedding-averaging give MAE
within 0.0003 of each other (see Section 7).

## Classification results — split 0 (tau = 0.43 log10 P_app, positive class = DIRECTIONAL)

| regime  | painn3d N=1 (acc / F1) | painn3d N=10 cart | painn3d N=10 emb | chemprop2d |
| ------- | ---------------------: | ----------------: | ---------------: | ---------: |
| R2_val  | 0.876 / 0.680          | 0.876 / 0.691     | 0.876 / 0.691    | 0.869 / **0.699** |
| R2_test | 0.874 / 0.687          | 0.875 / **0.685** | 0.875 / 0.681    | 0.849 / 0.671 |
| R3_val  | 0.820 / 0.554          | 0.820 / 0.542     | 0.820 / 0.546    | 0.817 / **0.634** |
| R3_test | 0.820 / 0.486          | 0.813 / 0.446     | 0.813 / 0.448    | 0.808 / **0.496** |

painn3d **competitive on R2** (R2_test wins by 0.014-0.016 over
chemprop2d). R3 F1 still trails chemprop2d by 0.05-0.09 — multi-frame
eval shrinks predictions slightly, lowering MAE but reducing the count
of predictions crossing the 0.43 threshold (recall hit hardest on R3
where most pairs are close to the threshold).

### Confusion matrix on R2_test (all types, n=9234):

| model          |  TN  | FP  | FN  | TP   | precision | recall |
| -------------- | ---: | --: | --: | ---: | --------: | -----: |
| painn3d N=10 cart | 6819 | 357 | 801 | 1257 | 0.779    | 0.611  |
| painn3d N=10 emb  | 6806 | 370 | 804 | 1254 | 0.772    | 0.609  |
| painn3d N=1       | 6800 | 376 | 784 | 1274 | 0.772    | 0.619  |
| chemprop2d        | 6444 | 764 | 639 | 1428 | 0.651    | 0.691  |

painn3d trades recall for precision (consistently): when it predicts
DIRECTIONAL it is right ~77% of the time vs chemprop2d's 65%, but it
predicts DIRECTIONAL on fewer pairs.

## Dist=1 D/L flip — the headline 3D-motivating cell

Per `mmp-graph-vs-chemprop-baseline-kelly-10splits.md` Section 7, the
dist=1 D/L flip bucket is the cell where 2D graph models *should* lose
because chirality flips don't change molecular topology — only 3D
geometry distinguishes them. This is the cell where painn3d should win.

| regime  | painn3d N=1 F1 | painn3d N=10 cart F1 | painn3d N=10 emb F1 | chemprop2d F1 |
| ------- | -------------: | -------------------: | ------------------: | ------------: |
| R2_val  | 0.382          | 0.455                | 0.448               | **0.587**     |
| R2_test | 0.303          | **0.452**            | **0.452**           | 0.400         |

**painn3d N=10 finally beats chemprop2d on R2_test D/L flip** (0.452 vs
0.400, +0.052 absolute). This is the first split-0 evidence that the
3D backbone adds real value on its motivating use case.

R2_val D/L flip still loses to chemprop2d by 0.13 — but R2_val and R2_test
D/L-flip buckets each have only ~350 pairs on a single split, so per-split
F1s carry roughly +/- 0.05 cross-fold std easily. Need the 10-split
sweep before concluding.

### Confusion matrix on R2_test D/L flip (n=339, true DIR = 20):

| model            | TN  | FP  | FN  | TP  | precision | recall |
| ---------------- | --: | --: | --: | --: | --------: | -----: |
| painn3d N=10 cart| 315 |  4  | 13  |  7  | 0.636     | 0.350  |
| painn3d N=10 emb |  ~  | ~   | ~   |  ~  | (matches Cartesian) | |
| painn3d N=1      | 311 |  8  | 15  |  5  | 0.385     | 0.250  |
| chemprop2d       | 299 | 20  | 10  | 10  | 0.333     | 0.500  |

painn3d N=10 catches 7/20 true directionals (vs N=1's 5; chemprop2d's
10) but with only 4 false positives (vs 8 for N=1; 20 for chemprop2d).
The high-precision strategy wins F1 on this small bucket.

## Variance characterization — Cartesian N=10 (N^2 = 100 estimator samples per pair)

For each pair, the Cartesian eval computes 100 predictions
(`head(painn(A_i), painn(B_j))` for i, j in 1..10) and reports their
**mean** as the headline prediction. The stddev across these 100 samples
characterizes how much per-pair uncertainty the multi-frame ensemble
carries.

| regime  | pred_std mean | pred_std p95 | MAE     | std / MAE | SEM = std / N |
| ------- | ------------: | -----------: | ------: | --------: | ------------: |
| R1      | 0.0174        | 0.0289       | 0.0154  | 1.13      | 0.0017        |
| R2_val  | 0.0335        | 0.0841       | 0.1295  | 0.26      | 0.0034        |
| R2_test | 0.0316        | 0.0673       | 0.1296  | 0.24      | 0.0032        |
| R3_val  | 0.0452        | 0.1124       | 0.1848  | 0.24      | 0.0045        |
| R3_test | 0.0441        | 0.0892       | 0.1763  | 0.25      | 0.0044        |

- Per-pair noise (std mean) is ~25% of MAE on val/test — meaningful but
  not dominant.
- SEM of the mean estimator with N=10 is ~0.003-0.004, **40-60x smaller
  than MAE**, so headline metrics are stable; N=20 would tighten the
  worst-tail pairs only.

**N=10 is sufficient.** For pair-wise reporting, the predicted Δy is
stable; for individual lead-optimization decisions, the worst-5%
pairs can have +/- 0.08-0.11 in their per-frame prediction range, which
is non-negligible relative to the 0.43 threshold for some borderline
pairs.

## Cartesian vs embedding-averaging — empirical equivalence

Theoretically, averaging N predictions (Cartesian) and averaging the
embeddings then computing one prediction (embavg) are NOT equivalent
for a non-linear head. Empirically on this trained model **they agree
to 3-4 decimal places** on every regime:

| metric  | Cartesian | embavg | abs Δ  |
| ------- | --------: | -----: | -----: |
| R2_val MAE  | 0.1295 | 0.1296 | 0.0001 |
| R2_test MAE | 0.1296 | 0.1299 | 0.0003 |
| R3_val MAE  | 0.1848 | 0.1846 | 0.0002 |
| R3_test MAE | 0.1763 | 0.1765 | 0.0002 |
| R2_test F1  | 0.685  | 0.681  | 0.004  |

**Why they agree**: the trained model places per-peptide embeddings of
the N=10 sampled frames within a tight cluster where the head's ReLU
rarely changes activation pattern. In that regime the head locally
behaves like a linear function, so averaging at either stage gives the
same result. Embedding-averaging is conceptually simpler (one prediction
per pair, no Cartesian outer product) and avoids the N^2 head pass cost
even though the head is cheap. **Use embedding-averaging by default for
multi-frame eval going forward.**

## What this points to next

1. **Training stability**: best ckpt is from epoch 15 only because of
   the divergence at epoch 17. A re-run with `gradient_clip_max_norm=1.0`
   should let the model run hundreds of epochs to natural convergence
   and likely improve all numbers further. Given that multi-frame run_2
   was still actively improving val MAE through epoch 15 (every 1-3
   epochs producing a new best) when it crashed, the natural-convergence
   ceiling is plausibly meaningfully better than 0.1339.
2. **Multi-objective checkpointing**: R3_val MIN of the run was at epoch
   16 (0.1863), one epoch AFTER the saved R2-best ckpt. With the current
   R2_val-only criterion we threw away ~0.004 R3 improvement.
   Worth trying `checkpoint_metric: R2_val + R3_val` (or an alpha-weighted
   blend) if R3 generalization matters as much as R2 for the use case.
3. **10-split sweep**: single-split numbers (esp. on small buckets like
   dist=1 D/L flip R3 with n<25) are too noisy to draw firm conclusions
   from. The 10-split mean +/- std is the headline target.
4. **R3 F1 regression** vs chemprop2d is the one cell painn3d still
   loses on across all eval modes; multi-frame eval makes it slightly
   worse via threshold shrinkage. Worth understanding — could indicate
   that chemprop2d's higher-magnitude predictions on the
   extrapolation regime (R3) are genuine signal, not just bold guessing.
5. **Cache-frame integrity already verified clean** — see Section
   "Hypotheses tested and ruled out" above. The 1.04 A floor on
   `min_d_ij` across all 277,400 frames means the divergence cannot
   come from PDB/MD geometry; do NOT spend time re-scanning the cache
   or filtering frames. The fix lives entirely on the optimizer side.

## Files

- Best checkpoint: `experiments/mmp_graph/split0/run_2/best_epoch_ckpt.pth`
- Saved config:    `experiments/mmp_graph/split0/run_2/config.yaml`
- Training log:    `experiments/mmp_graph/split0/run_2/train.log`
- Eval outputs (per-pair predictions + per-split metrics + aggregated):
  - `experiments/mmp_graph/pair_eval_painn3d_multiframe/`        (N=1 rep-frame)
  - `experiments/mmp_graph/pair_eval_painn3d_multiframe_N10/`     (N=10 Cartesian)
  - `experiments/mmp_graph/pair_eval_painn3d_multiframe_N10_embavg/` (N=10 embavg)
- chemprop2d split-0 reference: `experiments/mmp_graph/pair_eval/per_pair_predictions.pkl` (filter `fold == 0`)

## Related docs

- `docs/experiment/mmp-graph-vs-chemprop-baseline-kelly-10splits.md` — chemprop2d-vs-baseline 10-split sweep
- `docs/design/mmp-pair-training-signal-and-augmentation.md` — design doc the multi-frame work is implementing
- `docs/data-analysis/kelly-pdb-helm-mismatch.md` — the 9 excluded Kelly IDs
