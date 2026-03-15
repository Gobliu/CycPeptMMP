# EGNN Bond Type Sweep Results

Bond type edge features improve EGNN performance.

## With bond type — `egnn_bondtype` sweep (88 trials, Trial #57)
- Best val MAE: **0.1798**
- Config: `config/best_egnn_bondtype.yaml`
- DB: `experiments/optuna_egnn_bondtype.db`
- Params: hidden_nf=64, n_layers=3, lr=6.11e-4, wd=3.93e-3, batch=8, head_d=64, head_dropout=0.081

## Without bond type — `egnn_standalone` sweep (50 trials, Trial #6)
- Best val MAE: 0.1876
- Config: `config/best_sweep2.yaml`
- DB: `experiments/optuna_egnn.db`
- Params: hidden_nf=64, n_layers=5, lr=8.92e-4, wd=3.93e-4, batch=16, head_d=128, head_dropout=0.169

## Key differences
- Bond type model is shallower (3 vs 5 layers) and has smaller head (64 vs 128)
- Bond type one-hot (4-dim) gives richer edge info, reducing need for depth/capacity
- As of 2026-03-15, no full training run with bond type has been done yet — only the sweep
