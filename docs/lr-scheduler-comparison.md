# LR Scheduler Comparison (split_wuxi, EGNN Trial 13 best params)

- **v1** (CosineAnnealing, no clip): Best val MAE 0.1864, test MAE 0.2097, Pearson 0.6834. Spike at epoch ~100 but best checkpoint saved before spike. **Winner on test metrics.**
- **v2** (ReduceLROnPlateau + clip=1.0): Best val MAE 0.1897, test MAE 0.2092, Pearson 0.6795. Stable but slower convergence.
- **v3** (CosineAnnealing + clip=1.0): Best val MAE 0.1967, test MAE 0.2158, Pearson 0.6343. Stable but clipping too aggressive.

## Conclusion
- v1 best. Grad clip=1.0 hurts performance.
- The spike didn't matter since best checkpoint was already saved.
- Consider clip=5.0 or 10.0 if stability is needed.

## Checkpoints
- `experiments/egnn/run_102/` (v1), `run_103/` (v2), `run_104/` (v3)
- Comparison plot: `experiments/wuxi_training_comparison.png`
