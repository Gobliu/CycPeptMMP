# PaiNN Backbone Integration

## Overview
PaiNN (Polarizable Interaction Neural Network, Schütt et al. ICML 2021) added as a backbone option.
Self-contained implementation adapted from SchNetPack (Apache-2.0), no external dependencies.

## Key differences from EGNN
- EGNN uses scalar pairwise distances only
- PaiNN uses **direction vectors** `(x_j - x_i) / ||x_j - x_i||` for equivariant vector features
- PaiNN does NOT capture torsion angles explicitly (ComENet does, via atom quadruplets)

## Architecture
- Input: 25-dim one-hot atom features -> `nn.Linear(25, hidden)` (replaces original `nn.Embedding(100, hidden)` for atomic numbers)
- Message block (`PaiNNInteraction`): inter-atomic scalar + vector updates using direction vectors
- Update block (`PaiNNMixing`): intra-atomic scalar-vector mixing
- Output: per-atom scalar embeddings -> sum pooling -> conformer token
- Same interface as EGNN: `(h_flat, x_flat, edges)` -> `(N_atoms, hidden_nf)`

## Files
- `src/networks/painn_backbone.py` — self-contained backbone
- Config key: `gnn.type: "painn"`, section: `gnn.painn`

## MARCEL benchmark comparison (ICLR 2024)
MARCEL tested PaiNN with: hidden=128, n_layers=6, n_rbf=64, cutoff=12.0 Å.
Their molecules (Drugs-75K) avg 30 heavy atoms — similar to our cyclic peptides.
Finding: GemNet and LEFTNet beat PaiNN on large datasets; PaiNN middle of the pack.
DeepSets aggregation > self-attention > mean pooling for conformer ensembles.

## Sweep: cutoff / n_rbf (split 0, n_layers=3, hidden=128, ensemble mode)

| Config | Cutoff | n_rbf | Batch | Test MAE | Pearson r |
|---|---|---|---|---|---|
| cutoff5_rbf20 | 5.0 | 20 | 8 | **0.198** | **0.672** |
| cutoff8_rbf32 | 8.0 | 32 | 4 | 0.201 | 0.655 |
| cutoff10_rbf40 | 10.0 | 40 | 2 | 0.213 | 0.623 |
| cutoff12_rbf64 | 12.0 | 64 | 2 | 0.216 | 0.614 |

All runs early-stopped (patience=100). Larger cutoffs consistently worse — likely over-smoothing from too many neighbors diluting local geometry signals. cutoff=5 is optimal.

Note: cutoff=8/10 OOMed at higher batch sizes (8/6/4). cutoff=12 at bs=4 diverged to nan. Edge count scales ~cutoff^3, dominating GPU memory.

## Future directions
- If PaiNN shows conformer collapse, add torsion features (ComENet-style) to PaiNN's filter network
- MACE (multi-body messages) as next backbone candidate
- ViSNet (PaiNN successor with angular information) also promising
