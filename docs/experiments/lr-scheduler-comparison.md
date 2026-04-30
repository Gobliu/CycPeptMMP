# LR Scheduler Comparison

## PaiNN Ensemble 2env (split 0, 2026-04-06)

Model: PaiNN + Transformer + Aux, 2 envs (hexane + water), 50 conformers (25/env), bs=8, AdamW, weight_decay=1.7e-4.

### No-scheduler LR sweep (50 epochs)

| LR | Scheduler | Best Valid MAE | Test MAE |
|----|-----------|---------------|----------|
| 5e-4 | Cosine | 0.2000 | — |
| 1e-4 | None | 0.1963 | 0.1922 |
| 5e-4 | None | 0.2036 | 0.2178 |
| 1e-3 | None | 0.2168 | 0.2108 |

At 50 epochs, lr=1e-4 no-scheduler slightly beats cosine on validation (0.196 vs 0.200).

### Extended run (200 epochs)

| LR | Scheduler | Best Valid MAE | Best Epoch | Test MAE | Test RMSE | Test Pearson | Test R^2 |
|----|-----------|---------------|-----------|----------|-----------|-------------|---------|
| 5e-4 | Cosine | 0.1880 | ~136 | 0.1862 | 0.2790 | 0.6980 | 0.4796 |
| 1e-4 | None | 0.1890 | ~66 | 0.2022 | 0.2949 | 0.6645 | 0.4186 |

Validation MAE nearly identical (0.188 vs 0.189), but cosine generalizes better on test (0.186 vs 0.202). The LR decay in cosine acts as implicit regularization in later epochs.

### Conclusion

Cosine annealing is the better scheduler for PaiNN ensemble training. Fixed LR converges to similar validation performance but overfits more on the test set.

## EGNN (split_wuxi, Trial 13 best params, earlier experiment)

- **v1** (CosineAnnealing, no clip): Best val MAE 0.1864, test MAE 0.2097, Pearson 0.6834. Spike at epoch ~100 but best checkpoint saved before spike. **Winner on test metrics.**
- **v2** (ReduceLROnPlateau + clip=1.0): Best val MAE 0.1897, test MAE 0.2092, Pearson 0.6795. Stable but slower convergence.
- **v3** (CosineAnnealing + clip=1.0): Best val MAE 0.1967, test MAE 0.2158, Pearson 0.6343. Stable but clipping too aggressive.

Conclusion: Cosine best. Grad clip=1.0 hurts performance. Consider clip=5.0 or 10.0 if stability is needed.

Checkpoints: `experiments/egnn/run_102/` (v1), `run_103/` (v2), `run_104/` (v3)
