# DMPNN Baseline (chemprop 2.x) — CycPeptMPDB-4D PAMPA_norm (2026-04-26)

DMPNN in DeepChem had a bug, switched to chemprop.

## Model

Directed Message Passing Neural Network via **chemprop 2.2.3**
(installed in the `chemprop` conda env; the reference DMPNN implementation
maintained by the original authors). 2D baseline — input is SMILES; no
3D coordinates.

## Data

- Source: `/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv` (5,160 cyclic peptides).
- Target: `PAMPA_norm = (clip(PAMPA, -8, -4) + 6) / 2 in [-1, 1]`
  (raw PAMPA clipped to the [-8, -4] window then linearly mapped to [-1, 1]).
- Splits: 10 stratified splits in columns `strat_split_0 .. strat_split_9`
  (values `train` / `val` / `test`). One model is trained per split.
- Output dir: `experiments/chemprop/baseline/`.

## Hyperparameters

chemprop 2.2.3 defaults except where noted. Full per-split config in
`experiments/chemprop/baseline/split<i>/config.toml`.

| Param | Value |
|---|---|
| `depth` | 3 |
| `message_hidden_dim` | 300 |
| `aggregation` | `norm` (`aggregation_norm = 100`) |
| `dropout` | 0.0 |
| `batch_norm` | False |
| `activation` | RELU |
| `ffn_num_layers` | 1 |
| `ffn_hidden_dim` | 300 |
| `loss` | MAE |
| `tracking_metric` | MAE |
| `epochs` | 2000 |
| `patience` | 200 |
| `batch_size` | 50 |
| `pytorch_seed` / `data_seed` | 42 |
| `init_lr` / `final_lr` | 1e-4 |
| `max_lr` | 1e-3 |
| `warmup_epochs` | 2 |
| `ensemble_size` | 1 |

Launcher: `scripts/train_chemprop_all_splits.sh`.

## Test metrics per split (PAMPA_norm, target in [-1, 1])

| split | rmse | mae | r^2 |
|---|---:|---:|---:|
| 0 | 0.2573 | 0.1601 | 0.5539 |
| 1 | 0.2805 | 0.1728 | 0.5282 |
| 2 | 0.2711 | 0.1632 | 0.5355 |
| 3 | 0.2292 | 0.1442 | 0.6201 |
| 4 | 0.2514 | 0.1486 | 0.5897 |
| 5 | 0.2615 | 0.1613 | 0.5107 |
| 6 | 0.2693 | 0.1585 | 0.5239 |
| 7 | 0.2764 | 0.1696 | 0.5139 |
| 8 | 0.2350 | 0.1513 | 0.5839 |
| 9 | 0.2559 | 0.1571 | 0.5833 |
| **Mean** | **0.2588** | **0.1587** | **0.5543** |
| **Std**  | 0.0168 | 0.0089 | 0.0377 |

Best split: 3 (mae 0.1442, r^2 0.620). Worst split: 1 (mae 0.1728, r^2 0.528).

## Best epoch per split

From checkpoint filenames `best-epoch=*-val_mae=*.ckpt` in
`split<i>/model_0/checkpoints/`. The val_mae values here are in chemprop's
internal **z-scored** target space (chemprop fits a per-target standardizer
on the training set), so they are **not** directly comparable to the
test_mae table above (which is in raw PAMPA_norm units).

| split | epoch | val_mae (z-scored) |
|---:|---:|---:|
| 0 | 209 | 0.39 |
| 1 | 168 | 0.40 |
| 2 | 255 | 0.41 |
| 3 | 159 | 0.39 |
| 4 | 213 | 0.41 |
| 5 | 157 | 0.37 |
| 6 | 131 | 0.41 |
| 7 | 178 | 0.39 |
| 8 | 218 | 0.41 |
| 9 | 167 | 0.40 |

Best-epoch range 131–255, mean ~185. Patience 200 + max-epochs 2000 are
both heavily over-provisioned for this dataset.

## Training dynamics (split 0)

val_mae trajectory (in chemprop's z-scored target space):

| epoch | val_mae |
|---:|---:|
| 0 | 0.74 |
| 50 | 0.43 |
| 100 | 0.41 |
| 150 | 0.41 |
| 200 | 0.41 |
| 209 | **0.39 (best)** |
| 300 | 0.42 |
| 400 | 0.44 |
| 410 | 0.46 (early stop) |

Most learning is done by epoch 50–100, gentle plateau through 200,
gradual overfit drift after ~250.

## Comparison to raw-PAMPA run

A parallel run on the unclipped raw PAMPA target is preserved in
`experiments/chemprop/baseline_pampa_raw/` (same hyperparameters, target
column `PAMPA` instead of `PAMPA_norm`):

| run | mean test mae | mean test r^2 |
|---|---:|---:|
| raw PAMPA (range ~ [-10, -4]) | 0.4131 | 0.3719 |
| PAMPA_norm (range [-1, 1])    | 0.1587 | 0.5543 |

The PAMPA_norm MAE is below the linear-scaling factor `0.5 x raw` because
the clipping at PAMPA = -8 also removes the detection-floor outliers
that hurt the raw fit's tail.

## Tuning directions to try

Highest-expected-payoff first.

1. **Add regularization** — current config has `dropout = 0`,
   `batch_norm = false`. Overfit drift after epoch ~250 is the strongest
   signal in the trajectory.
2. **Ensemble seeds** — `--ensemble-size 5` (or 5 different
   `--pytorch-seed`). Standard chemprop trick; small dataset (~5k rows)
   typically benefits 5–15 % on test mae.
3. **Architecture sweep** — `depth in {2, 4, 5}` x `message_hidden_dim in
   {300, 600, 1200}`, then `ffn_num_layers in {2, 3}`. For ~5k rows,
   wider+shallower (depth 2, hidden 600) often beats deeper.
4. **LR schedule** — lower `max_lr` to `3e-4` *or* extend warmup to
   `--warmup-epochs 10`. Late-stage val_mae bouncing 0.40 <-> 0.44 is
   LR-induced.
5. **Aggregation** — try `mean` or `sum` instead of `norm`
   (`aggregation_norm = 100` biases toward small molecules; CycPeptMPDB-4D
   peptides have ~80–120 heavy atoms).
6. **Loss** — try `--loss huber` (Smooth-L1). Robust to the clipping
   floor at PAMPA = -8 like MAE, but smoother near zero.
7. **Wallclock-only fix** — `--epochs 600 --patience 100`. Never used
   more than that; saves ~70 % of training time without changing quality.

Suggested first ablation (single config, cheap, high expected impact):

```
--dropout 0.2 --depth 4 --message-hidden-dim 600 --ffn-num-layers 2 \
--max-lr 3e-4 --warmup-epochs 10 --epochs 600 --patience 100 \
--ensemble-size 5
```

If we can only afford one ablation, start with `--dropout 0.2
--ensemble-size 5` — minimal risk, near-guaranteed to help.

## Files

| file | content |
|---|---|
| `scripts/train_chemprop_all_splits.sh` | launcher (bash, all 10 splits) |
| `experiments/chemprop/baseline/run.log` | full chemprop log (all splits) |
| `experiments/chemprop/baseline/split<i>/config.toml` | full chemprop config per split |
| `experiments/chemprop/baseline/split<i>/splits.json` | split assignments |
| `experiments/chemprop/baseline/split<i>/model_0/test_predictions.csv` | per-row test predictions |
| `experiments/chemprop/baseline/split<i>/model_0/best.pt` | best checkpoint (gitignored, `*.pt`) |
| `experiments/chemprop/baseline/split<i>/model_0/checkpoints/*.ckpt` | lightning checkpoints (gitignored, `experiments/**/*.ckpt`) |
| `experiments/chemprop/baseline/split<i>/model_0/trainer_logs/version_0/metrics.csv` | per-epoch train/val metrics |
| `experiments/chemprop/baseline_pampa_raw/` | parallel raw-PAMPA run (same hp, target=`PAMPA`) |

## Out of scope

- Conformer-based 3D inputs — handled by the EGNN/CPMP/SE3T pipelines.
- Multi-target training (jointly fitting PAMPA, MMPBSA, etc.).
- Censored regression at the detection floor.
- Pair-based training/evaluation — pair sets are in
  `furukawa_pairs.pkl`, `kelly_pairs.pkl`, `naylor_pairs.pkl`,
  `wang_pairs.pkl`.
