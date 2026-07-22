# Pair-pair training signal & augmentation

## TL;DR

The pair siamese-F training (both `chemprop2d` and
`painn3d` backbones) memorizes the R1 (train-pool) edges by epoch 1
— train loss goes to ~0 and stays there. After that point R1 carries
almost no useful gradient; remaining val-MAE improvements come from
the architecture's inductive biases plus SGD's drift through the
flat basin of zero-train-loss solutions, not from R1 teaching the
model new chemistry.

Standard regularization (dropout, weight decay) treats the wrong
problem and won't close the gap. The right next move is to give the
model **more training signal per peptide**, which on this dataset
means data augmentation that the cache already supports — chiefly
**per-epoch multi-frame sampling**.

## Diagnosis

### Training-loss trajectories — pair vs single-peptide

| model                                  | train loss at val-best epoch | val-best epoch |
| -------------------------------------- | ---------------------------: | -------------: |
| Pair chemprop2d (split 0)              |                       0.0019 |             67 |
| Pair chemprop2d (split 5, late finish) |                       0.0000 |            924 |
| Pair PaiNN3D (split 0, in progress)    |  ~0.0001 (memorized by ep 1) |     ~50 so far |
| Single-peptide chemprop (split 0)      |                    **0.150** |           ~290 |

For the pair models, train loss is a settled artifact within the
first 1–2 epochs and stays there for hundreds more. The single-peptide
chemprop baseline keeps a real gradient signal all the way to early
stopping.

### Why the pair task memorizes R1 so fast

Same 1100 train peptides, same chemistry — but the supervision shape
makes a structural difference:

| factor                               | single-peptide chemprop   | pair model                                                         |
| ------------------------------------ | ------------------------- | ------------------------------------------------------------------ |
| labels                               | 1100 absolute PAMPA values| 37k Delta_y edges in the R1 pool (74k with swap-aug)               |
| effective info content               | 1100 PAMPA values         | same 1100 PAMPA values                                             |
| backbone exposures per peptide/epoch | ~1                        | ~2 (once as anchor + ~once as a partner; node-uniform sampler)     |
| edges sampled per epoch              | n/a                       | ~1100 (one per anchor), NOT all 37k — the pool is covered over many epochs |
| optimizer steps per epoch            | ceil(n_pep / batch_size)  | ceil(n_pep / batch_size) — the SAME                                |
| solution space at train_loss=0       | unique (`pred(x) = y(x)`) | infinite family (`pred(x) = y(x) + C`)                             |

So a pair epoch does ~2x the single per-epoch backbone compute (each peptide is
encoded ~twice), but runs the **same** number of optimizer steps. The fast
memorization is therefore **not** an update-count effect — it is the
**difference target**: because the label is a difference of two peptides, any
per-peptide function offset by a constant C achieves zero loss
(`pred(x) = y(x) + C`), so the zero-train-loss basin is enormous and trivially
reachable. The model only has to fit *relative* permeability, not absolute
values, and swap-augmentation keeps those relative constraints mutually
consistent — which is why train loss collapses within an epoch or two.

> **Correction — node-uniform sampler.** An earlier version of this analysis
> cited "~67 updates per peptide per epoch." That was the **edge-uniform**
> sampler iterating all 37k R1 edges (37k x 2 endpoints / 1100 peptides ~ 67
> exposures/peptide/epoch), which over-exposed high-degree peptides and dense
> sources. It was replaced by the **node-uniform** `PairEdgeSampler` (see
> `pair-architecture-and-sampling-design.md`, "Sampling strategy: node-uniform"),
> which caps exposure at ~2 per peptide per epoch — a ~33x drop in per-epoch
> exposure. The fast-memorization conclusion still holds (it rests on the
> difference-target degeneracy above, which is sampler-independent), but the
> trajectory numbers in the table above may predate the switch, so the exact
> "memorized by epoch 1" timing is worth re-confirming under the current sampler.

### Implication

After epoch 1, the pair model's training-data signal is mostly
spent. R2/R3 val-MAE keeps drifting down because:

1. **Architectural priors.** PaiNN's E(3)-equivariance, distance-only
   message passing, and 5-A radius graph constrain the function
   class to physics-plausible peptide embeddings independent of R1.
2. **Implicit regularization.** SGD noise drifts the weights through
   the flat basin of zero-train-loss solutions; some of those points
   generalize better than others, and SGD finds them slowly.

So the data is acting as a *projection target* (it pins the function
class somewhere), not as an ongoing *learning signal*. Most of what
the pair model "knows" comes from the architecture, not from R1.

## What won't help much

| lever                | expected delta R2_val/MAE | why limited                                                                    |
| -------------------- | ------------------------: | ------------------------------------------------------------------------------ |
| `head.dropout: 0.1`  |                 +/- 0.005 | Treats classical val-MAE-going-up overfit; we don't have that pattern          |
| `weight_decay: 1e-4` |                 +/- 0.005 | Picks a different point in the flat basin; doesn't add signal                  |
| Both together        |                  +/- 0.01 | Same; can't attribute effect; magnitude too small for the 0.029 chemprop2d gap |
| `head.dropout: 0.3`  |            -0.02 to +0.02 | Larger swing; risks underfitting given the already-thin signal                 |
| Larger model         |                        ~0 | Nothing more to extract from R1                                                |

The chemprop2d baseline config already runs with
`dropout=0`, `batch_norm=off`, `weight_decay=0` deliberately —
whoever tuned it presumably saw regularization doesn't move the needle
in this regime.

## What likely does help — augmentation

### 1. Per-epoch multi-frame sampling (highest priority)

The chemprop72d cache stores **100 frames per peptide per env** in
`m["envs"]["hexane"]`. The current loader
(`_load_3d_lookup_from_cache` in
`src/three_d_loader.py`) reads only the rep
frame at `rep_idx_1b - 1`.

Switching to "sample a random frame per peptide per epoch" gives:

- Same peptide, same label, **different geometry every epoch** -> different per-atom features into PaiNN -> different gradient.
- Effectively trains "predict Delta-y from *any* MD-sampled
  conformation of this peptide", which can't be solved by
  memorizing 1100 PAMPA values - the encoder has to learn
  conformation-invariant features that match the membrane-permeability
  target across the conformational ensemble.
- Free in compute (cache already paid for).
- ~20-30 line code change: replace the static
  `peptide_3d_lookup: dict` with a per-epoch sampler that returns a
  freshly-sampled `(h, x, edges)` tuple per peptide call.

This is the direct counter to the R1-memorization-by-epoch-1 problem.

### 2. Coordinate jitter (cheap add-on)

Add small Gaussian noise (~0.05 A) to atom coordinates `x` per
batch. PaiNN is E(3)-equivariant so global rotations/translations are
no-ops, but per-atom noise is a free smoothness regularizer in
coordinate space. Lower expected return than (1); compose with it.

### 3. Auxiliary per-peptide PAMPA loss (orthogonal lever)

Add a single-peptide regression head on top of the per-peptide PaiNN
embedding, supervised by the absolute PAMPA value of each peptide in
R1. Loss = `lambda_pair * MSE_Delta + lambda_abs * MSE_PAMPA`.

This breaks the pair task's gauge freedom (the `pred(x) = y(x) + C`
degeneracy); the model now has to model absolute values too. Same
direction as the chemprop baseline's training task. ~50 lines: new
head module, multi-task loss in `train_one_epoch`, validate that the
absolute-PAMPA head is initialized & supervised correctly.

### What we can't easily do

- Synthetic peptides (no labels).
- Label perturbation (no measured per-pair PAMPA noise distribution).
- SMILES-level mutation (changes chemistry beyond the augmentation intent).
- Mixup / interpolation (no meaningful "halfway peptide").

## TODO

|    # | task                                                                                                                                                                                                                                                                                       | est. effort | priority |
| ---: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------: | -------: |
|    1 | Add per-epoch frame sampling to `_load_3d_lookup_from_cache` and `PairEdgeSampler`. Re-run painn3d on split 0 with multi-frame, compare R2_val/MAE to the rep-frame-only run currently underway.                                                                                            |    half day |     high |
|    2 | Add optional `data.coord_jitter_std` (default 0.0) and apply it to `x` in `collate_peptides_3d`. Compose with (1).                                                                                                                                                                         |        1 hr |   medium |
|    3 | Add aux per-peptide PAMPA head + loss (`auxiliary_pampa_weight: 0.0` default). Sweep the weight and check whether it helps R2/R3 independently of (1).                                                                                                                                     |       1 day |   medium |
|    4 | If (1)/(2)/(3) move the needle, update `pair-architecture-and-sampling-design.md` with the augmentation-aware training recipe and re-run the 10-split sweep.                                                                                                                                |     0.5 day |      low |
|    5 | Sanity-check that multi-frame sampling doesn't change the **statistics of `dist`** at the radius-graph cutoff (different frames give different edge sets); decide whether the loader needs to handle variable n_edges per epoch (it already does, since edges are concatenated per-batch). |      30 min |     high |

## Files touched (current state, before any of the above)

- `src/three_d_loader.py` - `_load_3d_lookup_from_cache`, `collate_peptides_3d`, `Loader3D`
- `src/pair_edge_sampler.py` - `PairEdgeSampler` (node-uniform edge sampling)
- `src/networks/backbones.py` - `_PaiNN3DBackbone` (norm-pool sum/100; matches chemprop NormAggregation)
- `scripts/main_train_pair.py` - `_BACKEND` registry; `train_one_epoch`; `evaluate_pool`
- `config/train.yaml` - `backbone.kind` selector + per-kind blocks; `data.split_k`, `data.frame_envs`, `data.cutoff`

## Related docs

- `docs/design/pair-architecture-and-sampling-design.md` - architecture rationale and split design
- `docs/design/peptide-pair-distance.md` - pair-distance bucket definitions
- `docs/experiment/pair-graph-vs-chemprop-baseline-kelly-10splits.md` - chemprop2d-vs-baseline 10-split results (the 0.029 R2_val/MAE reference gap)
- `docs/data-analysis/kelly-pdb-helm-mismatch.md` - 9 Kelly IDs excluded from the chemprop72d cache
