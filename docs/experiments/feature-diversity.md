# Feature Diversity Investigation

## Problem
EGNN backbone features for different peptides have high pairwise cosine similarity, meaning the model maps most peptides to nearly the same direction in feature space. This limits the MLP head's ability to discriminate, and makes Transformer self-attention degenerate into approximate mean pooling.

## Key Findings

**1. The EGNN backbone is dominated by topology, not geometry.**
All conformers of the same peptide share identical node features, adjacency, and bond types — only coordinates differ. The backbone output barely responds to coordinate changes, even between structurally distinct GROMOS clusters (RMSD > 0.1 nm). This reduces Transformer self-attention to approximate mean pooling.

| Conformers           | Intra-peptide cosine | Inter-peptide cosine |
|----------------------|----------------------|----------------------|
| All 100              | 0.986 +/- 0.004        | 0.627 +/- 0.072        |
| Cluster middles (~36)| 0.987 +/- 0.004        | 0.626 +/- 0.072        |

**2. BatchNorm is the only effective normalization for increasing feature diversity.**
Only across-batch normalization (dim=0) changes feature direction. Per-sample normalization (LayerNorm, InstanceNorm) preserves direction — cosine unchanged. For flat `(N, d_model)` vectors, InstanceNorm is mathematically identical to LayerNorm.

| Method      | Cosine mean (overall) |
|-------------|------------------------|
| Raw         | 0.617 +/- 0.073          |
| BatchNorm1d | 0.007 +/- 0.003          |
| LayerNorm   | 0.617 +/- 0.073          |

BatchNorm applied in realistic mini-batches reduces intra-peptide cosine modestly while crushing inter-peptide cosine:

| Method   | Intra-peptide   | Inter-peptide   |
|----------|-----------------|-----------------|
| Raw      | 0.986 +/- 0.004   | 0.627 +/- 0.072   |
| BN(bs=8) | 0.933 +/- 0.012   | -0.005 +/- 0.001  |
| BN(bs=16)| 0.940 +/- 0.011   | -0.004 +/- 0.002  |

**3. The backbone encodes a permeable/impermeable distinction, masked by a shared bias.**
After BatchNorm removes the shared mean, between-group cosine becomes negative while within-group stays positive. Robust across all 10 CV splits.

| Group (after BN)  | Cosine mean          |
|--------------------|----------------------|
| Perm <-> Perm        | 0.106 +/- 0.037        |
| Imperm <-> Imperm    | 0.086 +/- 0.009        |
| Perm <-> Imperm      | **-0.082 +/- 0.013**   |

**4. The no-bond model shows higher inter-peptide similarity, but this is confounded.**
The no-bond model (`5e83474c`) uses 5 GNN layers vs 2 for the bond model (`faea529c`). The higher raw inter-peptide cosine may reflect GNN oversmoothing from deeper layers rather than (or in addition to) the absence of bond types.

| Model                  | GNN layers | Intra (raw)   | Inter (raw)   | Intra (BN bs=8) |
|------------------------|------------|---------------|---------------|-----------------|
| Bond (`faea529c`)      | 2          | 0.986 +/- 0.004 | 0.627 +/- 0.072 | 0.933 +/- 0.012   |
| No-bond (`5e83474c`)   | 5          | 0.986 +/- 0.006 | 0.749 +/- 0.060 | 0.866 +/- 0.026   |

**5. Conformer redundancy is not the bottleneck.**
Using only cluster-representative conformers (~36 per peptide, GROMOS RMSD > 0.1 nm) gives identical feature similarity to all 100 conformers. The problem is not too many similar conformers — the backbone cannot distinguish even structurally different ones.

## Experiments

All results are mean +/- std across 10 CV splits unless noted. Stratified sampling: 50% permeable + 50% impermeable by ground truth PAMPA (threshold -6). Models: bond-type EGNN (`faea529c`, 2 layers, `d_model=128`) and no-bond EGNN (`5e83474c`, 5 layers, `d_model=128`).

### Normalization comparison (inter-peptide)
Extracted rep-frame features (one per peptide), applied normalization layers independently, measured pairwise cosine similarity.

- Preliminary runs on 10 thumbnail peptides (all impermeable, PAMPA -6.2 to -8.9) showed raw cosine 0.92 — misleadingly high due to homogeneous labels. Full dataset shows 0.62.
- Multi-split validation (250 perm + 250 imperm by ground truth) confirmed findings across all 10 splits. Between-group cosine after BN is negative in every split (range: -0.067 to -0.115).

### Intra-peptide conformer diversity with BatchNorm
Extracted all 100 conformer features per peptide, applied BN across realistic mini-batches (8 or 16 peptides x 100 conformers), measured intra-peptide and inter-peptide (centroid) cosine.

- Tested on both bond and no-bond models (100 peptides, 10 splits each).
- Smaller BN batch size (8) increases diversity slightly more than 16.

### Cluster-representative conformers
Parsed GROMOS clustering logs to identify middle structures per cluster. Compared features of cluster middles (~36 per peptide) vs all 100 conformers.

- Cluster counts: 34.3 +/- 18.6 per peptide (range 2–96).
- No difference in feature similarity — confirms topology dominance.

### Random-init baseline
Randomly initialized EGNN (2 layers, no bond type, no training) to measure feature similarity at initialization.

| Model                            | Intra-peptide   | Inter-peptide   |
|----------------------------------|-----------------|-----------------|
| Random init (2L, no bond)        | 0.999 +/- 0.001   | 0.992 +/- 0.010   |
| Trained standalone (5L, no bond) | 0.986 +/- 0.006   | 0.749 +/- 0.060   |
| Trained ensemble+BN (2L, bond)   | 0.999 +/- 0.001   | 0.994 +/- 0.005   |

Even at random init, all features are nearly identical (inter-peptide cosine 0.992). This is because masked mean pooling averages node embeddings over ~50–70 atoms drawn from a small shared atom vocabulary (C, N, O, S). By the law of large numbers, the pooled means converge regardless of which specific atoms are present. Training partially breaks this (standalone: 0.992 -> 0.749), but the ensemble model collapsed back to random-init levels.

## Methodology

### Scripts
| Script                                              | Purpose                                              |
|-----------------------------------------------------|------------------------------------------------------|
| `scripts/extract_conformer_features.py`             | Extract rep-frame features + predictions to `.pt`    |
| `scripts/investigate_feature_similarity.py`          | Single-file similarity analysis with normalization   |
| `scripts/model_performance_analysis/investigate_feature_similarity_splits.py`   | Multi-split inter-peptide similarity (group-wise)    |
| `scripts/model_performance_analysis/investigate_conformer_diversity.py`         | Multi-split intra-peptide conformer diversity with BN|
| `scripts/model_performance_analysis/investigate_cluster_diversity.py`           | Cluster-middle vs all-conformer comparison           |

### Key commands
```bash
# Extract rep-frame features (one per peptide)
python scripts/extract_conformer_features.py \
    --config experiments/egnn/run_faea529c_split0/config.yaml \
    --run_dir experiments/egnn --hash faea529c \
    --output experiments/egnn/repframe_features_faea529c.pt

# Inter-peptide similarity across splits
python scripts/model_performance_analysis/investigate_feature_similarity_splits.py \
    --config experiments/egnn/run_faea529c_split0/config.yaml \
    --run_dir experiments/egnn --hash faea529c --n_per_group 250

# Intra-peptide conformer diversity with BN
python scripts/model_performance_analysis/investigate_conformer_diversity.py \
    --config experiments/egnn/run_faea529c_split0/config.yaml \
    --run_dir experiments/egnn --hash faea529c --n_peptides 100 --batch_sizes 8,16

# Cluster-representative conformer comparison
python scripts/model_performance_analysis/investigate_cluster_diversity.py \
    --config experiments/egnn/run_faea529c_split0/config.yaml \
    --run_dir experiments/egnn --hash faea529c --n_peptides 100 \
    --log_dir /home/liuw/GitHub/Data/CycPeptMPDB_4D/Water/Logs
```

### Data references
- Clustering logs: `/home/liuw/GitHub/Data/CycPeptMPDB_4D/Water/Logs/<source>_<id>_H2O.log`
- Time->frame mapping: `frame = round((time_ns * 1000 - 20300) / 300) + 1`

### End-to-end ensemble training with BatchNorm (split0)

Trained EGNN (2 layers, bond type) + BatchNorm + Transformer (2 layers) end-to-end on split0 (`config/ensemble_bond.yaml`, `experiments/egnn/run_0/`). 10 conformers x 2 envs = 20 conformers per peptide, batch_size=8, 200 epochs.

**Test performance vs standalone:**

| Model                   | test MAE | test RMSE | test R^2 | test Pearson r |
|-------------------------|----------|-----------|---------|----------------|
| Standalone (`faea529c`) | 0.1944   | 0.2880    | 0.446   | 0.677          |
| Ensemble + BN           | 0.1948   | 0.2891    | 0.441   | 0.675          |

Performance is identical — the Transformer adds no value.

**Feature similarity (100 peptides, 50 perm + 50 imperm):**

| Features               | Intra-peptide   | Inter-peptide   |
|------------------------|-----------------|-----------------|
| Ensemble post-backbone | 0.999 +/- 0.001   | 0.994 +/- 0.005   |
| Ensemble post-BN       | 0.848 +/- 0.095   | 0.079 +/- 0.372   |
| Standalone backbone    | 0.986 +/- 0.004   | 0.627 +/- 0.072   |
| Standalone + BN(bs=8)  | 0.933 +/- 0.012   | -0.005 +/- 0.001  |

6. **End-to-end training causes further backbone collapse.** The backbone cosine increased from 0.986 (standalone) to 0.999 (ensemble) intra-peptide, and from 0.627 to 0.994 inter-peptide. Without an explicit diversity signal, the backbone takes the path of least resistance and maps everything to the same vector. The Transformer and BN compensate, but the overall result is no better than standalone.

7. **BN compensates but cannot recover what the backbone discards.** Post-BN intra-peptide cosine (0.848) is lower than standalone+BN (0.933), but post-BN inter-peptide (0.079) is worse than standalone+BN (-0.005) with much higher variance (0.372). The BN is working harder to decorrelate a more collapsed representation.

8. **Feature collapse is the default at initialization, not a training artifact.** A randomly initialized EGNN (2 layers, no bond) already shows 0.999 intra-peptide and 0.992 inter-peptide cosine. This is because masked mean pooling averages ~50–70 node embeddings drawn from a small shared atom vocabulary (C, N, O, S) — by the law of large numbers, the means converge. Training must actively fight this default. Standalone training partially succeeds (inter: 0.992 -> 0.749), but ensemble training collapsed back to init levels (0.994), suggesting the Transformer+BN pathway provided an easier optimization path than differentiating the backbone.

## CPMP Backbone Comparison

CPMP (graph transformer with attention over distance and adjacency) trained standalone with sum pooling + BatchNorm. Tested at d_model=128 (same as EGNN) and d_model=256 (best sweep config).

**9. CPMP has dramatically better inter-peptide diversity than EGNN.**

At the same d_model=128, CPMP raw inter-peptide cosine is 0.032 vs EGNN's 0.627–0.749. The improvement is not a dimension artifact.

| Metric      | EGNN no-bond (128) | EGNN + bond (128) | CPMP (128)  | CPMP (256) |
|-------------|--------------------|--------------------|-------------|------------|
| Raw overall | 0.749              | 0.627              | **0.032**   | 0.020      |
| Raw P<->P     | —                  | —                  | 0.076       | 0.064      |
| Raw I<->I     | —                  | —                  | 0.070       | 0.068      |
| Raw P<->I     | —                  | —                  | -0.010      | -0.025     |
| BN overall  | -0.005             | -0.005             | 0.016       | 0.013      |
| BN P<->I      | -0.082             | -0.082             | -0.026      | -0.031     |

CPMP features are nearly orthogonal between peptides without BN. Perm/imperm separation exists in raw features (P<->I < 0), though weaker than EGNN's post-BN separation.

**10. CPMP conformer collapse is worse than EGNN.**

|                          | EGNN (standalone) | CPMP (standalone)  |
|--------------------------|-------------------|--------------------|
| Raw intra-peptide cosine | 0.986 +/- 0.006     | 0.9997 +/- 0.0000    |
| BN(bs=8) intra           | 0.933 +/- 0.012     | 0.9996 +/- 0.0001    |

CPMP conformers for the same peptide are essentially identical (cosine 0.9997). The attention mechanism does not help distinguish conformers — topology still dominates over geometry. Ensemble mode will not benefit from CPMP.

**11. BN is unnecessary for CPMP inter-peptide diversity.**

Unlike EGNN where BN was the only mechanism creating inter-peptide diversity (0.627 -> -0.005), CPMP already produces diverse features at 0.032 raw. BN barely changes CPMP features.

### CPMP experiments

Inter-peptide similarity: 10 CV splits, 500 peptides (250 perm + 250 imperm), d_model=256, N=6, dropout=0.35, sum pooling. Dimension control: separate d_model=128 run on split 0.

Intra-peptide conformer diversity: 10 CV splits, 100 peptides (50 perm + 50 imperm), 100 conformers per peptide, BN batch sizes 8/16/32.

```bash
# Inter-peptide similarity (CPMP, 10 splits)
python scripts/model_performance_analysis/investigate_feature_similarity_splits.py \
    --config experiments/cpmp/run_cpmp_best_split0/config.yaml \
    --run_dir experiments/cpmp --run_prefix run_cpmp_best --n_per_group 250

# Intra-peptide conformer diversity (CPMP, 10 splits)
python scripts/model_performance_analysis/investigate_conformer_diversity.py \
    --config experiments/cpmp/run_cpmp_best_split0/config.yaml \
    --run_dir experiments/cpmp --run_prefix run_cpmp_best \
    --n_peptides 100 --batch_sizes 8,16,32
```

### Why CPMP has higher inter-peptide diversity than EGNN

The core difference is in how atom information gets aggregated before pooling.

**EGNN: uniform aggregation.**
Each E_GCL layer computes edge messages from `concat(h_i, h_j, ||x_i - x_j||^2)` and sums *all* incoming messages with equal weight (`_unsorted_segment_sum` in `egnn_layers.py`). Every neighbor contributes equally. After N layers of uniform aggregation + sum-pooling over ~50–70 atoms from a shared vocabulary (C, N, O, S), the law of large numbers causes all graph embeddings to converge to similar vectors.

**CPMP: data-dependent attention.**
Each CPMP layer computes a weighted combination of three attention distributions (`cpmp_layers.py:148–149`):

```
p_weighted = 0.3 * p_attn + 0.3 * p_dist + 0.4 * p_adj
```

- `p_attn = softmax(Q*K/sqrt(d))` — learned attention, data-dependent. After training, Q/K projections learn to attend to chemically relevant atom pairs, which vary across molecules.
- `p_dist = softmax(-distances)` — distance-based attention. Different molecules have different 3D geometries, creating molecule-specific weighting.
- `p_adj` — row-normalized adjacency. Atoms with fewer bonds get higher per-neighbor weight, varying with bond topology.

Each atom gets a **non-uniform, molecule-specific** combination of its neighbors, breaking the law-of-large-numbers convergence that affects EGNN.

Additionally, CPMP applies **LayerNorm at every sublayer** (`SublayerConnection`), normalizing each atom's representation independently. This keeps representations in a regime where attention can produce distinct outputs, preventing magnitude-driven convergence.

**Why conformers still collapse despite distance-based attention.**
The `p_dist` term uses `softmax(-distances)`, so nearby atoms dominate. But for the same peptide, the relative atom ordering of who is close to whom is largely preserved across conformers — backbone topology constrains the 3D structure. Small coordinate changes only slightly perturb distance-based attention weights, not enough to meaningfully change the final representation. The `p_adj` term (40% weight) is identical across all conformers of the same peptide. The learned `p_attn` depends on node features which are also topology-derived and conformer-invariant. Together, these ensure conformer tokens remain nearly identical.

## PaiNN Backbone Comparison

PaiNN (equivariant message passing with direction vectors) trained in ensemble mode with sum pooling, cutoff=5.0, n_rbf=20, n_layers=3, hidden=128. Split 0 only.

**12. PaiNN has good inter-peptide diversity, comparable to CPMP.**

| Metric | EGNN no-bond (128) | EGNN + bond (128) | CPMP (128) | PaiNN (128) |
|---|---|---|---|---|
| Raw overall | 0.749 | 0.627 | **0.032** | 0.099 |
| Raw P<->P | — | — | 0.076 | 0.139 |
| Raw I<->I | — | — | 0.070 | 0.095 |
| Raw P<->I | — | — | -0.010 | 0.080 |
| BN overall | -0.005 | -0.005 | 0.016 | -0.002 |
| BN P<->I | -0.082 | -0.082 | -0.026 | -0.027 |

PaiNN inter-peptide cosine (0.099) is much lower than EGNN (0.627) and close to CPMP (0.032). Unlike EGNN, PaiNN does not need BN to produce diverse inter-peptide features. Raw P<->I is still positive (0.080), meaning raw features don't yet separate perm/imperm, but BN P<->I (-0.027) shows the signal is present.

**13. PaiNN dramatically reduces conformer collapse.**

| | EGNN (standalone) | CPMP (standalone) | PaiNN (ensemble) |
|---|---|---|---|
| Raw intra-peptide cosine | 0.986 +/- 0.006 | 0.9997 +/- 0.0000 | **0.824** |
| BN(bs=8) intra | 0.933 +/- 0.012 | 0.9996 +/- 0.0001 | **0.719** |
| Raw inter-peptide cosine | — | — | 0.111 |

PaiNN intra-peptide cosine (0.824) is far lower than EGNN (0.986) and CPMP (0.9997). The equivariant direction vectors `r̂_ij` allow PaiNN to distinguish conformers of the same peptide — different 3D geometries produce meaningfully different representations. This is the first backbone to show substantial conformer sensitivity.

### Why PaiNN distinguishes conformers better than EGNN and CPMP

PaiNN maintains equivariant **vector features** `mu in R^{Nx3xd}` alongside scalar features. The `PaiNNInteraction` block updates vectors via `dmu = dmu_R * r̂_ij + dmu_mu * mu_j`, where `r̂_ij = (x_j - x_i) / ||x_j - x_i||` is the unit direction vector. The `PaiNNMixing` block then mixes vector norms back into scalar features via `dq = f(q, ||Vmu||)`.

When a conformer changes geometry, the direction vectors `r̂_ij` change even if distances `||x_j - x_i||` stay similar. These direction changes propagate through the vector channel and feed back into scalars via mixing. EGNN only uses scalar distances (direction-invariant), and CPMP's distance attention `softmax(-d_ij)` is also insensitive to direction — both lose this geometric signal.

### PaiNN experiments

Inter-peptide similarity: split 0, 500 peptides (250 perm + 250 imperm), hidden=128, n_layers=3, cutoff=5.0, n_rbf=20.

Intra-peptide conformer diversity: split 0, 100 peptides (50 perm + 50 imperm), 100 conformers per peptide (hexane env), BN batch sizes 8/16.

```bash
# Inter-peptide similarity (PaiNN, split 0)
python scripts/model_performance_analysis/investigate_feature_similarity_splits.py \
    --config experiments/painn/run_painn_cutoff5_rbf20_split0/config.yaml \
    --run_dir experiments/painn --run_prefix run_painn_cutoff5_rbf20 --n_per_group 250

# Intra-peptide conformer diversity (PaiNN, split 0)
python scripts/model_performance_analysis/investigate_conformer_diversity.py \
    --config experiments/painn/run_painn_cutoff5_rbf20_split0/config.yaml \
    --run_dir experiments/painn --run_prefix run_painn_cutoff5_rbf20 \
    --n_peptides 100 --batch_sizes 8,16
```

## Next Steps
PaiNN is the first backbone to substantially reduce conformer collapse (intra cosine 0.824 vs EGNN 0.986 / CPMP 0.9997). This makes it the most promising backbone for ensemble mode where the Transformer needs distinct conformer tokens.

Remaining directions:
- **PaiNN ensemble mode** should now benefit from Transformer attention — conformer tokens are no longer near-identical
- **Torsion features (ComENet-style)** added to PaiNN's filter network could further improve conformer sensitivity
- **MACE (multi-body messages)** as next backbone candidate if more expressiveness is needed
