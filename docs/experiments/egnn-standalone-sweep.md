# EGNN Standalone Sweep Results (2026-03-20)

## Setup
- Dataset: CycPeptMPDB-4D, hexane only, rep_frame_only=True, split 0
- Cache: `data/full_hexane+water_noH.pt` (5160 molecules)
- Backbone: EGNN standalone mode
- Scheduler: cosine (T_max = epochs)
- Loss: L1

## Best params: without bond type

Optuna sweep (53 trials, 200 epochs, patience 30).

| Param         | Value                |
| ------------- | -------------------- |
| hidden_nf     | 128                  |
| n_layers      | 5                    |
| attention     | True                 |
| batch_size    | 8                    |
| LR            | 6e-4 (raw: 6.239e-4) |
| weight_decay  | 2e-4 (raw: 1.698e-4) |
| head.d_hidden | 64                   |
| head.dropout  | 0.3 (raw: 0.2705)    |

- Sweep best val MAE: 0.1853 (trial 22)
- Full run test MAE: 0.2097 (split 0, 200 epochs, patience 100)
- Variance within top-10 trials: std=0.006 (range 0.185–0.192)

Config: `config/trial22_split0.yaml`
Optuna DB: `experiments/optuna_egnn.db` (study: `egnn_standalone_v2`)

## Best params: with bond type

Grid search over n_layers x batch_size (12 runs, 200 epochs, patience 30).

| Param         | Value  |
| ------------- | ------ |
| hidden_nf     | 128    |
| n_layers      | 2      |
| attention     | True   |
| batch_size    | 32     |
| LR            | 4.0e-4 |
| weight_decay  | 8.0e-4 |
| head.d_hidden | 64     |
| head.dropout  | 0.30   |

- Test MAE: 0.1886 (split 0)

Config: `config/bond_L2_bs32.yaml`

## Bond type grid results

| Layers | bs=8      | bs=32     | bs=64     |
| ------ | --------- | --------- | --------- |
| 2      | 0.190     | **0.189** | 0.191     |
| 4      | collapsed | collapsed | 0.195     |
| 6      | collapsed | 0.193     | 0.199     |
| 8      | collapsed | collapsed | collapsed |

"Collapsed" = model predicts near-constant values (R^2~0, Pearson~0).

## All-splits comparison

All configs: 200 epochs, patience 100. MAE on original PAMPA log-scale.

Three runs:
- **NoBond bs=8** (hash `5e83474c`): sweep-best nobond params, bs=8
- **NoBond bs=32** (hash `fbf9b44f`): same params but bs=32
- **Bond bs=32** (hash `faea529c`): sweep-best bond params, bs=32

### Test MAE / Pearson per split

| Split          | NoBond bs=8 MAE | NoBond bs=8 Pearson | NoBond bs=32 MAE | NoBond bs=32 Pearson | Bond bs=32 MAE | Bond bs=32 Pearson |
| -------------- | --------------- | ------------------- | ---------------- | -------------------- | -------------- | ------------------ |
| 0              | 0.372           | 0.700               | 0.377            | 0.696                | 0.379          | 0.687              |
| 1              | 0.362           | 0.716               | 0.392            | 0.696                | 0.370          | 0.710              |
| 2              | 0.395           | 0.660               | 0.409            | 0.649                | 0.405          | 0.639              |
| 3              | 0.351           | 0.718               | 0.395            | 0.611                | 0.353          | 0.703              |
| 4              | 0.371           | 0.710               | 0.380            | 0.696                | 0.378          | 0.703              |
| 5              | 0.381           | 0.685               | 0.408            | 0.622                | 0.391          | 0.664              |
| 6              | 0.384           | 0.669               | 0.406            | 0.628                | 0.392          | 0.648              |
| 7              | 0.365           | 0.724               | 0.378            | 0.723                | 0.371          | 0.714              |
| 8              | 0.375           | 0.712               | 0.382            | 0.698                | 0.381          | 0.704              |
| 9              | 0.381           | 0.682               | 0.393            | 0.661                | 0.384          | 0.672              |
| wuxi           | 0.438           | 0.632               | 0.465            | 0.576                | 0.424          | 0.671              |
| **Mean (0-9)** | **0.374**       | **0.698**           | **0.392**        | **0.668**            | **0.380**      | **0.684**          |

### Statistical tests (splits 0-9, paired)

**NoBond bs=8 vs bs=32** — bs=8 is significantly better:

| Metric           | Test                 | Statistic | p-value |
| ---------------- | -------------------- | --------- | ------- |
| MAE (bs32 > bs8) | Paired t-test        | t = 4.70  | 0.0011  |
| MAE (bs32 > bs8) | Wilcoxon signed-rank | W = 55    | 0.001   |

bs=32 is worse on all 10 splits (mean +0.018 MAE). Batch size has a larger effect than bond type.

**NoBond bs=32 vs Bond bs=32** (controlled comparison) — bond is better:

| Metric                  | Test                 | Statistic | p-value |
| ----------------------- | -------------------- | --------- | ------- |
| MAE (nobond > bond)     | Paired t-test        | t = 2.80  | 0.021   |
| MAE (nobond > bond)     | Wilcoxon signed-rank | W = 52.5  | 0.004   |
| Pearson (bond > nobond) | Paired t-test        | t = 1.68  | 0.128   |
| Pearson (bond > nobond) | Wilcoxon signed-rank | W = 43    | 0.065   |

At equal batch size, bond type helps MAE (significant, p=0.021) but the Pearson improvement is not significant (p=0.128).

**NoBond bs=8 vs Bond bs=32** (best-vs-best) — nobond bs=8 is better:

The earlier comparison (nobond bs=8 vs bond bs=32) confounded batch size with bond type. NoBond bs=8 wins (mean MAE 0.374 vs 0.380), but the advantage comes primarily from smaller batch size, not from removing bond features.

## Key findings

1. **attention=True** is critical — every winning trial used it.
2. **Bond type helps slightly at equal batch size** (p=0.021 for MAE). But causes training collapse at >=4 layers, limiting it to 2-layer models.
3. **hidden_nf=128** is the sweet spot. 64 slightly worse, 256/512 no better.
4. **Batch size matters.** bs=8 significantly outperforms bs=32 (p=0.001, +0.018 MAE). The effect is larger than bond type.
5. **n_layers** without bond type: 3-6 all work similarly. With bond type: only 2 is stable.
6. **LR** sweet spot: 2e-4 to 6e-4. Higher (>1e-3) underperforms.
7. Sweep variance (std=0.006) means exact trial rankings are noise. Focus on robust patterns.
