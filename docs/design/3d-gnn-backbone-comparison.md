# 3D GNN Backbone Comparison for Conformer Encoding

## Context
We need a backbone that distinguishes conformers of the same molecule — different 3D geometries must produce different representations. EGNN showed conformer collapse (uses scalar distances only).

## Backbones evaluated

### Implemented
| Model     | Year | Key mechanism                                          | Conformer sensitivity                         | Params (hidden=128) | Dependencies |
| --------- | ---- | ------------------------------------------------------ | --------------------------------------------- | ------------------- | ------------ |
| **EGNN**  | 2021 | Scalar pairwise distance `\|\|x_i - x_j\|\|^2`          | Weak — scalar distances lose directional info | 624K                | None         |
| **PaiNN** | 2021 | Direction vectors `r̂_ij` + equivariant vector features | Good — demonstrated on ferrocene              | 994K                | None         |

### Considered but not implemented
| Model            | Year    | Key mechanism                                                         | Conformer sensitivity               | Complexity                  | Dependencies                 |
| ---------------- | ------- | --------------------------------------------------------------------- | ----------------------------------- | --------------------------- | ---------------------------- |
| **ComENet**      | 2022    | Distance + angle + azimuth + **torsion** (4-atom)                     | Best — completeness guarantee       | ~400 lines                  | PyG, torch_scatter, sympy    |
| **GemNet-T**     | 2021    | Quadruplet message passing with torsion angles                        | Strong                              | ~2,800 lines across 9 files | torch_scatter                |
| **MACE**         | 2022-23 | Multi-body messages (3+ atom correlations) via symmetric contractions | Strong — higher-order than pairwise | Medium                      | None (pure PyTorch possible) |
| **ViSNet**       | 2023    | PaiNN successor with angular information                              | Strong — direct PaiNN extension     | Medium                      | Unknown                      |
| **EquiformerV2** | 2023    | Equivariant transformer with SO(3) irreps                             | SOTA on OC20                        | Heavy                       | e3nn                         |
| **TensorNet**    | 2023    | Cartesian tensor message passing                                      | Competitive, very fast              | Medium                      | None                         |
| **LEFTNet**      | 2023    | Local equivariant frame + substructure encoding                       | Strong (tested in MARCEL)           | Medium                      | Unknown                      |

## Key design choices

### Message passing scope
- **2-body** (pairwise): SchNet, EGNN, PaiNN — uses distances and/or directions between atom pairs
- **3-body** (triplets): DimeNet++, ComENet (angles) — uses angles between atom triplets
- **4-body** (quadruplets): GemNet, ComENet (torsions) — uses dihedral angles from 4 atoms
- **Multi-body**: MACE — higher-order correlations via tensor products

For conformer discrimination, torsion sensitivity matters most — backbone conformers differ primarily in dihedral angles.

### Torsion encoding without 4-body message passing
ComENet's approach: for each edge (i,j), find nearest-neighbor reference atoms a and b, compute torsion angle tau(a,i,j,b), and attach as an edge feature. Message passing stays pairwise — torsion just enriches the edge.

This could be added to PaiNN's filter network: `filter = g(||r_ij||, theta, tau)` instead of `filter = g(||r_ij||)`. ~50 lines on top of current PaiNN, no new dependencies.

### Computational cost (correlation order x angular momentum L)
For MACE:
- correlation=2, L=0: ~SchNet cost (cheap)
- correlation=2, L=1: ~PaiNN cost
- correlation=3, L=1: ~2-3x PaiNN (sweet spot, most common)
- correlation=3, L=2: heavy (SOTA benchmarks only)

## Recommendations

1. **Current**: PaiNN (done, testing)
2. **If PaiNN shows conformer collapse**: Add torsion features to PaiNN (ComENet-style, ~50 lines)
3. **If more expressiveness needed**: MACE at correlation=3, L=1
4. **Not worth pursuing**: GemNet-T (too complex to self-contain), EquiformerV2 (overkill)

## Citations
- PaiNN: Schütt, Unke, Gastegger. ICML 2021. 653 citations.
- ComENet: Wang et al. NeurIPS 2022. ~200 citations.
- GemNet: Gasteiger et al. NeurIPS 2021. 478 citations.
- MACE: Batatia et al. NeurIPS 2022. Growing rapidly.
- ViSNet: Wang et al. Nature Communications 2024.
- MARCEL: Zhu et al. ICLR 2024.
- Adams & Coley. 2025.
