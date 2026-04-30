# Homemade DMPNN

In-repo Directed Message Passing Neural Network for 2D molecular graphs. Lives in `src/models_2d/dmpnn.py`, trained via `scripts/train_2d.py`. Dense PyTorch implementation; no `deepchem` or `torch_geometric` runtime dependency.

---

## 1. Code diff vs deepchem reference

Comparing `src/models_2d/dmpnn.py` to deepchem's `DMPNNEncoderLayer` (`deepchem/models/torch_models/layers.py:1242-1631`).

### Core equations — identical in both

| Step | Math | Both do it |
|---|---|---|
| Init bond hidden | `h^0_{i->j} = ReLU(W_i * concat(atom_i, bond_ij))` | yes |
| MP update | `h^{t+1}_{i->j} = ReLU(h^0_{i->j} + W_h * m^t_{i->j})` | yes |
| Reverse exclusion | `m^t_{i->j} = sum_{k: (k->i) in E, k != j} h^t_{k->i}` | yes |
| Atom readout | `a_i = ReLU(W_o * concat(atom_i, sum_k h^T_{k->i}))` | yes |
| Molecule readout | sum `a_i` over real atoms | yes |

### Line-by-line contrast

| Concept | Deepchem | Homemade |
|---|---|---|
| **Graph representation** | Sparse: `(num_bonds, d_hidden)` + `mapping` / `atom_to_incoming_bonds` index tensors; uses `message[mapping].sum(1)` gather | Dense: `(B, N, N, d_hidden)` + `edge_mask`; uses `h.sum(dim=1)` with `transpose` for reverse |
| **Reverse-bond exclusion** | Structural: `mapping[b]` contains indices of all incoming bonds to `src(b)` *excluding* the reverse of `b`. So `message[mapping].sum(1)` has it baked in. | Arithmetic: `atom_msg[i] - rev_h[i,j]` — subtract the reverse bond afterward. Mathematically equivalent for simple graphs (no parallel edges). |
| **Dropout position** | After activation, before next iteration: `message = activation(...); message = dropout(message)` | Before W_h, inside its argument: `W_h(dropout(m))`. Similar regularization effect; slightly different composition. |
| **Masking** | Implicit — sparse storage already excludes non-edges and padding. | Explicit — multiply by `edge_mask` after each step; multiply atoms by `atom_mask` in readout. |
| **Depth loop range** | `for _ in range(1, self.depth)` -> **`depth-1` iterations**. So `depth=3` produces `h^2`. | `for _ in range(self.depth)` -> **`depth` iterations**. So `depth=3` produces `h^3`. |
| **Weight sharing across depth** | Shared `W_h` | Shared `W_h` |
| **Readout aggregation** | Configurable: `sum`, `mean`, `norm`. Default `mean`. | Sum only. |
| **Biases** | `W_i`, `W_h`: configurable (`bias=bias`, default False); `W_o`: bias=True. | `W_i`, `W_h`: `bias=False`; `W_o`: `bias=True`. Same as deepchem's default. |
| **Activation** | Configurable (`relu`, `tanh`, `leakyrelu`, `elu`). Default `relu`. | Hardcoded `F.relu`. |
| **Global features concat** | If provided, concatenated to molecule output: `cat([output, global_features], 1)` | Dropped (deliberately). |
| **Bond features dim** | 14 (4 type + 1 conjugated + 1 in-ring + 7 stereo + 1 null flag); requires RDKit re-parsing of SMILES at featurization time | 5 (one-hot of `bond_type` values 0..4); built on the fly from existing cache field |

### Two differences that can materially change results

1. **Off-by-one in `depth`.** With deepchem's config `depth=3`, you get `h^2` (2 MP iterations after init). Mine with `depth=3` gives `h^3` (3 iterations). To match deepchem semantics, use `depth = deepchem_depth - 1` (or set deepchem to `depth - 1` more).

2. **Readout aggregation.** Deepchem default is `mean`, mine is `sum`. For molecules of varying size, sum produces embeddings proportional to atom count; mean normalizes. For cyclic peptides (N in [32, 69]), sum gives ~2x the range across peptides. The final MLP head can absorb this, but it's a meaningful inductive bias difference.

### What's mathematically identical

The directed-MPNN update rule, weight tying, atom readout equation, and order of operations are functionally the same. The deepchem "exclude reverse bond via `mapping` gather" and my "subtract `rev_h`" produce identical results on any molecular graph (no parallel edges).

---

## 2. Results — depth = 3 (10 splits, single seed)

Config: `config/dmpnn_baseline.yaml`. Single seed (`data.seed: 42`) across all 10 splits. 500-epoch budget, patience=50, delta=1e-4. Test peptide sets verified identical to the deepchem reference per split (516 IDs match per split, all 10).

### Per-split test metrics

| split | ref MAE | our MAE | gap | ref RMSE | our RMSE | ref Pearson | our Pearson |
|---|---|---|---|---|---|---|---|
| 0 | 0.1615 | 0.1816 | +0.0201 | 0.2515 | 0.2760 | 0.7637 | 0.7076 |
| 1 | 0.1796 | 0.1766 | -0.0030 | 0.2721 | 0.2753 | 0.7443 | 0.7266 |
| 2 | 0.1825 | 0.1884 | +0.0059 | 0.2846 | 0.2999 | 0.7152 | 0.6703 |
| 3 | 0.1901 | **0.1727** | **-0.0174** | 0.2898 | 0.2677 | 0.6848 | 0.7101 |
| 4 | 0.1788 | 0.1826 | +0.0039 | 0.2702 | 0.2791 | 0.7456 | 0.7232 |
| 5 | 0.1817 | 0.1845 | +0.0028 | 0.2795 | 0.2839 | 0.7167 | 0.6933 |
| 6 | 0.1818 | 0.1752 | -0.0066 | 0.2733 | 0.2698 | 0.7081 | 0.7021 |
| 7 | 0.1864 | 0.1836 | -0.0028 | 0.2782 | 0.2741 | 0.7280 | 0.7274 |
| 8 | 0.1934 | 0.1871 | -0.0063 | 0.3086 | 0.2876 | 0.6661 | 0.7084 |
| 9 | 0.1739 | 0.1863 | +0.0125 | 0.2604 | 0.2745 | 0.7350 | 0.6881 |

### Aggregate

|  | ref DMPNN (deepchem) | homemade DMPNN |
|---|---|---|
| MAE mean | **0.1810** | **0.1819** |
| MAE std | 0.0084 | 0.0051 |
| RMSE mean | 0.2768 | 0.2788 |
| Pearson mean | 0.7208 | 0.7057 |

**Verdict.** Mean-MAE gap is **+0.0009** — within statistical tie. Per-split, ours wins 5/10 and loses 5/10. Our implementation has notably *lower* cross-split variance (sigma 0.0051 vs 0.0084), which is consistent with using the same seed across splits while the reference may have differed; or with the dense implementation having less stochastic noise.

### Notes

- **Reference's split 0 MAE 0.1615 is its luckiest split**, not its mean. Earlier session quoting "DMPNN baseline = 0.1615" was using the best-case number. The honest reference benchmark for cross-split comparison is **0.1810 +/- 0.0084**.
- 500-epoch budget was generous — all splits early-stopped. Best-epoch range across splits: 111–253 (mean ~170). Could safely cut to 350 epochs.
- Wall time: 1h 50m total (10 splits x ~11 min each, ~3 sec/epoch on RTX 5090). Includes ~50 sec cache reload per split (~8 min cumulative overhead).

---

## 3. Results — depth = 1 (10 splits, single seed)

Config: `config/dmpnn_depth1.yaml`. Identical to depth=3 except `model.dmpnn.depth: 1` and `version: dmpnn_depth1`. Single seed `42`. 500-epoch budget, patience=50, delta=1e-4.

Outputs: `experiments/dmpnn/run_dmpnn_depth1_split{0..9}/` + combined `experiments/dmpnn/dmpnn_depth1_splits_{summary,predictions}.csv`.

### Per-split test metrics (depth=1 vs depth=3)

| split | depth=3 MAE | depth=1 MAE | gap (d1 - d3) |
|---|---|---|---|
| 0 | 0.1816 | 0.1856 | +0.004 |
| 1 | 0.1766 | 0.1755 | -0.001 |
| 2 | 0.1884 | 0.1888 | +0.000 |
| 3 | 0.1727 | **0.1692** | **-0.003** |
| 4 | 0.1826 | 0.1810 | -0.002 |
| 5 | 0.1845 | 0.1802 | -0.004 |
| 6 | 0.1752 | 0.1772 | +0.002 |
| 7 | 0.1836 | 0.1905 | +0.007 |
| 8 | 0.1871 | 0.1885 | +0.001 |
| 9 | 0.1863 | 0.1849 | -0.001 |

4/10 favor depth=3, 5/10 favor depth=1, 1 tie. No systematic direction.

### Aggregate

|  | depth=3 | depth=1 |
|---|---|---|
| MAE mean | 0.1819 | **0.1821** |
| MAE std | 0.0053 | 0.0068 |
| RMSE mean | 0.2788 | 0.2791 |
| R^2 mean | 0.486 | 0.485 |
| Pearson mean | 0.706 | 0.706 |
| best_epoch range | 111–253 | 95–354 |

**Gap: +0.0002.** Completely within noise.

### Notes

- For cyclic peptides (~50 heavy atoms, graph diameter ~15–20 bonds), intuition says 3 MP hops should be needed to propagate information across the molecule. Empirically, depth=1 matches depth=3 within noise. Two possible readings:
  1. **The task is dominated by local chemistry.** Per-atom environment + immediate neighbors, aggregated at atom readout via `concat(atom_feat, sum_incoming)`, carries most of the discriminative signal. Long-range topology contributes little additional signal beyond what atom features + one hop already provide.
  2. **Label-noise ceiling is too high to distinguish depth effects.** Single-seed runs have variance ~0.005. At PAMPA's inherent experimental noise level, a hypothetical <0.005 MAE benefit from deeper propagation would be undetectable. Multi-seed runs would be needed to confirm.
- **Best-epoch spread is wider** at depth=1 (95–354 vs 111–253 at depth=3). Shallower models can get stuck at local minima for longer, but patience=50 catches them.
- **Wall time**: 1h 15m for depth=1 vs 1h 50m for depth=3 — saves ~35 min. Each MP iteration is one dense `(B, N, N, d_hidden)` matmul through `W_h`, so compute scales roughly linearly with depth.

---

## 4. Results — depth = 2 (10 splits, single seed)

Config: `config/dmpnn_depth2.yaml`. Identical to depth=3 except `model.dmpnn.depth: 2` and `version: dmpnn_depth2`. Single seed `42`. 500-epoch budget, patience=50, delta=1e-4.

Outputs: `experiments/dmpnn/run_dmpnn_depth2_split{0..9}/` + combined `experiments/dmpnn/dmpnn_depth2_splits_{summary,predictions}.csv`.

### Per-split test metrics (depth=1 / depth=2 / depth=3)

| split | depth=1 | depth=2 | depth=3 |
|---|---|---|---|
| 0 | 0.1856 | 0.1820 | 0.1816 |
| 1 | 0.1755 | 0.1755 | 0.1766 |
| 2 | 0.1888 | 0.1894 | 0.1884 |
| 3 | 0.1692 | **0.1698** | 0.1727 |
| 4 | 0.1810 | 0.1824 | 0.1826 |
| 5 | 0.1802 | 0.1820 | 0.1845 |
| 6 | 0.1772 | 0.1768 | 0.1752 |
| 7 | 0.1905 | 0.1866 | 0.1836 |
| 8 | 0.1885 | 0.1862 | 0.1871 |
| 9 | 0.1849 | 0.1856 | 0.1863 |

Per-split rank-order is remarkably stable across depths — split 3 is easiest at all three (~0.17), split 2 hardest at all three (~0.189). The per-split variation reflects genuinely different test-set difficulty, not model-capacity differences.

### Aggregate — all three depths

|  | depth=1 | depth=2 | depth=3 |
|---|---|---|---|
| **MAE mean** | 0.1821 | **0.1816** | 0.1819 |
| MAE std | 0.0068 | 0.0060 | 0.0053 |
| RMSE mean | 0.2791 | 0.2793 | 0.2788 |
| R^2 mean | 0.485 | 0.484 | 0.486 |
| Pearson mean | 0.706 | 0.707 | 0.706 |
| best_epoch range | 95–354 | 122–288 | 111–253 |

**All three means within 0.0005 MAE.** Null result across depths is rock-solid: DMPNN is insensitive to message-passing depth in the 1-3 range for this task.

### Notes

- **No monotone depth trend.** depth=2 sits between depth=1 and depth=3 on aggregate, but the ordering is not monotone at the per-split level — e.g., on split 5, depth=1 (0.1802) beats both deeper variants. Pure noise from different training trajectories.
- **std shrinks with depth**: 0.0068 -> 0.0060 -> 0.0053. Modest trend suggesting deeper models converge slightly more consistently, but the effect is small relative to the std itself.
- **best_epoch distribution flattens with depth**: depth=1 spans 95–354, depth=3 spans 111–253. Shallower models have more variance in "when does the best checkpoint land". Likely: fewer parameters -> more sensitive to data order -> best epoch is more data-dependent.
- **Combined interpretation**: the PAMPA-from-2D-graph task for cyclic peptides is fundamentally limited by per-atom + immediate-neighbor chemistry (captured with depth=1), not by long-range graph topology. Adding more MP hops neither hurts nor helps. Further architectural moves (wider hidden dim, richer bond features, longer training) would need to close a fundamentally different gap.
- **Wall time scales with depth**: ~1h 15m (d=1), ~1h 40m (d=2), ~1h 50m (d=3). Roughly linear in depth as expected; each MP iteration is one dense `(B, N, N, d_hidden)` matmul.

---

## 5. Starting point for loss improvement — clamped eval on depth=1

Target labels are normalized PAMPA clamped to [-1, 1]. Model predictions are unconstrained, so a small fraction fall outside the target range. This section computes **clamped L1 MAE** (predictions clipped to [-1, 1] before the error is taken) on the existing depth=1 runs, establishing the baseline against which **censored-L1 training + clamped val/test eval** will be compared next.

### Out-of-range predictions (depth=1, all 10 splits)

26 out of 5,160 total test predictions fall below -1 (0.5%). Zero predictions exceed +1. Asymmetry reflects the target distribution: 9.2% of peptides are clamped at -1 (impermeable, PAMPA <= -8), only 5.9% near +1 (permeable, PAMPA >= -4). Training signal pulls predictions harder toward the impermeable tail.

### Per-split: raw vs clamped MAE

| split | n_out | MAE raw | MAE clamped | Delta |
|---|---|---|---|---|
| 0 | 0 | 0.1856 | 0.1856 | 0 |
| 1 | 2 | 0.1755 | 0.1753 | -0.0001 |
| 2 | 2 | 0.1888 | 0.1883 | -0.0005 |
| 3 | 3 | 0.1692 | 0.1689 | -0.0003 |
| 4 | 5 | 0.1810 | 0.1782 | -0.0028 |
| 5 | 0 | 0.1802 | 0.1802 | 0 |
| 6 | 0 | 0.1772 | 0.1772 | 0 |
| 7 | 10 | 0.1905 | **0.1832** | **-0.0073** |
| 8 | 4 | 0.1885 | 0.1874 | -0.0012 |
| 9 | 0 | 0.1849 | 0.1849 | 0 |

### Aggregate

|  | raw | clamped | Delta |
|---|---|---|---|
| MAE mean | 0.1821 | **0.1809** | **-0.0012** |
| MAE std | 0.0068 | 0.0061 | tighter |

### Notes — why the effect is small

Post-hoc clamping on plain-L1 models is a weak recovery:
- Plain L1 **actively penalizes** predicting beyond -1 even for clamped target samples (an L1 loss of magnitude `|pred - (-1)|`), so the model stays close to the range. Only ~0.5% of preds land outside.
- Most out-of-range predictions are just slightly beyond -1 (e.g., -1.05 to -1.2). Clamping them to -1 barely changes the per-sample error.

### Why this is the starting point for loss improvement

This -0.0012 clamped-MAE improvement is roughly the **floor** that any loss-improvement experiment should beat. The next step is to retrain with **censored asymmetric L1** on the training side (which permits predictions below -1 for clamped samples without penalty) + **clamped L1** on the val/test side. Training with censored L1 should shift the model toward predicting *further* below -1 for impermeable samples (since it's no longer penalized for doing so), which — combined with eval-time clamping — should recover more MAE than the post-hoc -0.0012 floor observed here.

Reference targets once the full pipeline runs:
- **Floor** (post-hoc clamping, this result): mean MAE 0.1809.
- **Target** (censored-L1 train + clamped eval): meaningfully below 0.1809. If it lands close to 0.1809, censored loss isn't adding much beyond what plain L1 already extracts.
- **Risk**: censored L1 might let the model drift too aggressively on clamped samples and hurt interior predictions. Monitor interior-only MAE separately.

---

## 6. Summary

Our in-repo DMPNN is:
- **Faithful to the deepchem reference** on aggregate (0.1819 vs 0.1810, within noise).
- **More consistent** across splits than the reference (sigma 0.0051 vs 0.0084).
- **Depth-insensitive** in the 1-3 range on this task. Depth=1 is the practical recommendation — matches accuracy at ~35% lower wall time.
- **Simpler than deepchem** (130-line dense implementation, no PyG / deepchem runtime dependency, no sparse scatter bookkeeping).

Known simplifications that might cost a few MAE points versus a full port (not closed-form quantified):
- 5-d bond one-hot vs deepchem's 14-d (stereo / conjugated / in-ring dropped).
- Sum readout vs deepchem's default `mean`.
- Depth loop counting convention off-by-one vs deepchem (`range(depth)` vs `range(1, depth)`).

For a cyclic peptide regression bench where per-split noise is ~0.006 MAE and the DMPNN reference is 0.181, none of those simplifications are urgent to fix.

