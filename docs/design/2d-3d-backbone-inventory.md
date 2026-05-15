# 2D and 3D Backbones — Inventory and Information Ladder

What molecular backbones the project has trained, and how the 3D ones rank by
the geometric information they expose to message passing.

---

## Final benchmark lineup

Five backbones — four 2D, one 3D — covering the modern 2D-graph design
space against the best-performing 3D backbone on this task.

| `kind`        | Type | Architecture                                  | Status      |
| ------------- | ---- | --------------------------------------------- | ----------- |
| `chemprop2d`  | 2D   | chemprop D-MPNN                               | implemented |
| `attentivefp` | 2D   | PyG AttentiveFP                               | implemented |
| `gin_vn`      | 2D   | PyG GIN + Virtual Node                        | implemented |
| `graphgps`    | 2D   | PyG GraphGPS (MPNN + global attn + struct PE) | planned     |
| `painn3d`     | 3D   | PaiNN over atoms + per-peptide norm pool      | implemented |

Implemented backbones are registered in `_BACKBONE_REGISTRY`
(`src/matched_molecular_pair_graph_model.py`); selection is config-driven
via `backbone.kind`.

### 3D side: one model, not a sweep

The 3D track tests a single claim: **can PaiNN — the best-performing 3D
backbone on this dataset (split-0 MAE 0.186 on `main`) — beat the strongest
2D model?** If yes, the paper makes the "3D > 2D" claim. If no, the 3D
track is dropped from the paper. One well-tuned 3D model suffices for this
binary decision; no need to also test EGNN / DimeNet++ / GemNet on the
MMP-graph pipeline.

### Fair comparison

All backbones use **hidden dim `d=128`** and receive **equal hyperparameter-
search budget**, so a 3D loss cannot be attributed to under-tuning. Param
counts vary by architecture (GraphGPS is ~3–7x larger than the others at
the same `d`) — report params alongside MAE.

---

## GraphGPS — architecture and selection rationale

GraphGPS (Rampášek et al., NeurIPS 2022) is the planned 4th 2D backbone.
The existing three (chemprop / AttentiveFP / GIN-VN) are 2017–2019 era;
GraphGPS is the default modern 2D-graph baseline in 2023–2025 papers, and
a defensible "3D beats 2D" claim needs a current-era 2D contender.

### Architecture

Each GraphGPS layer combines three components:

- **Local MPNN block** (e.g. GINE) — preserves the GNN inductive bias.
- **Global self-attention** — full N x N attention across all atoms in the
  molecule (cheap for cyclic peptides with ~50–100 heavy atoms).
- **Structural positional encoding** (RWSE or Laplacian PE) — injects graph
  topology into node features so the transformer "sees" structure.

Per layer at hidden dim `d`: ~14*d^2 params total (~2*d^2 MPNN + 4*d^2 attention
QKVO + 8*d^2 FFN). At `d=128` with 4 layers this is ~1M params, vs.
~150–300K for the other three 2D backbones at the same `d`. Standard
fairness convention in graph-learning papers is to fix `d` and let
per-architecture param count vary — report params alongside MAE.

### Why GraphGPS over Graphormer / TokenGT

| Candidate    | Verdict     | Reason                                                                                |
| ------------ | ----------- | ------------------------------------------------------------------------------------- |
| GraphGPS     | preferred   | Hybrid MPNN + attention keeps inductive bias — important for ~5K-molecule dataset     |
| Graphormer   | not chosen  | Attention-bias scheme requires custom code; older repo, less active library support   |
| TokenGT      | not chosen  | Pure transformer (no message passing) — too data-hungry for our regime                |

PyG ships `torch_geometric.nn.GPSConv`, so adoption uses the same dataloader
plumbing as the existing AttentiveFP / GIN-VN backbones — minimal new code.

Newer graph transformers (GRIT 2023, Exphormer 2023, Polynormer 2024) are
worth knowing about but have thinner library support; defer until GraphGPS
results are in.

---

## Historical 3D backbones (tested on `main`)

These were used with the older CycloFormer per-conformer pipeline, not the
current MMP-graph pair model. Files are in `src/networks/` on `main`.

| Backbone           | File                  | Mechanism (short)                                   |
| ------------------ | --------------------- | --------------------------------------------------- |
| EGNN               | `egnn_backbone.py`    | Scalar pairwise distance message passing            |
| CPMP               | `cpmp_backbone.py`    | Atom-level graph transformer + sum pool             |
| SE(3)-Transformer  | `se3t_backbone.py`    | SO(3)-equivariant attention; type-0 avg pool        |
| PaiNN              | `painn_backbone.py`   | Scalar dist + direction vectors (equivariant)       |
| DimeNet++          | `dimenet_backbone.py` | Scalar dist + bond angles (triplet message passing) |
| GemNet             | `gemnet_backbone.py`  | Scalar dist + angles + torsions (quadruplet)        |

Only EGNN and PaiNN survive on the current branch as files; the others remain
in main-branch history.

---

## 3D information ladder

For the four 3D backbones with a clean ordering, ranking them by the
geometric information explicitly exposed to message passing:

```
┌────────────┬───────────────────────────────────────────┬──────┬──────────────┐
│ Backbone   │ Geometric info used                       │ Body │ Equivariance │
├────────────┼───────────────────────────────────────────┼──────┼──────────────┤
│ EGNN       │ d_ij                                      │ 2    │ invariant    │
│ PaiNN      │ d_ij + unit direction vector u_ij         │ 2    │ equivariant  │
│ DimeNet++  │ d_ij + bond angle theta_ijk               │ 3    │ invariant    │
│ GemNet     │ d_ij + theta_ijk + torsion phi_ijkl       │ 4    │ invariant    │
└────────────┴───────────────────────────────────────────┴──────┴──────────────┘
```

`d_ij = ||r_i - r_j||`. `u_ij = (r_j - r_i) / d_ij`. `theta_ijk` is the angle
at atom `i` between bonds `i-j` and `i-k`. `phi_ijkl` is the dihedral around
the `i-j` axis.

### Strict subset chain

`EGNN  ⊂  DimeNet++  ⊂  GemNet`

Each step adds a higher-order geometric primitive on top of everything the
previous one sees:

- EGNN: only the scalar distance between pairs.
- DimeNet++: adds angles between bond pairs sharing a central atom.
- GemNet: adds torsions between bond triples (dihedrals).

In this ordering, *more info is provided to the model*. A model later in the
chain can in principle represent everything an earlier one can.

### PaiNN sits to the side

PaiNN does not fit on the same ladder. It uses the same 2-body neighborhoods
as EGNN, but carries **equivariant vector features** per atom in addition to
scalars. Stacked layers can recover angle-like terms implicitly via dot
products:

```
u_ij . u_ik = cos(theta_ijk)
```

So PaiNN can approximate higher-order geometric info through layer stacking
rather than through explicit triplet/quadruplet enumeration.

A more accurate picture than a single chain:

```
              EGNN   ⊂   DimeNet++   ⊂   GemNet     (explicit invariant)
                |
                +------ PaiNN                       (2-body, equivariant)
```

---

## Why more info != better here

Test MAE on split 0 (`docs/experiments/backbone-comparison.md` on `main`):

| Backbone | Test MAE | Pearson r |
| -------- | -------- | --------- |
| PaiNN    | 0.186    | 0.698     |
| EGNN     | 0.193    | 0.665     |
| GemNet   | 0.205    | 0.648     |

The information-richest model (GemNet) ranks last. Two reasons:

1. **Task-side.** PAMPA permeability is dominated by 2D molecular properties
   — lipophilicity (cLogP), HBD/HBA counts, polar surface area, molecular
   weight. Angular and torsional information about the conformer adds little
   predictive signal for this target. (For steric or
   conformer-shape-defined targets — e.g. Sterimol descriptors on the Kraken
   dataset — the ranking would be expected to flip.)

2. **Data-side.** More expressive models need more data to fit their extra
   parameters and avoid overfitting. With ~5K training peptides, the
   higher-body GNNs do not have the support to learn their angular/torsional
   features stably; the inductive bias of the simpler model wins.

The general principle: *information capacity should match what the task needs
and what the dataset can support*. Adding higher-body geometric primitives is
useful only when (a) the target depends on that geometry and (b) there is
enough data to learn from it.
