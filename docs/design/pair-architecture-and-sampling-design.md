# Pairwise Delta_y Prediction — Design Notes & Takeaways

A summary of design decisions and what we learned for predicting permeability
difference Delta_y between two peptides, where the inference goal is a 3-way
decision: **negative** (Delta_y < -0.43), **hard-to-say** (-0.43 <= Delta_y <= 0.43), or
**positive** (Delta_y > 0.43).

---

## TL;DR — Final Design

**Use case**: lead optimization — peptide A binds the target but has poor
permeability; peptide B is a small modification of A (D/L swap,
N-methylation, or residue substitution); predict whether B is more permeable
than A, by how much, with enough confidence to decide go/no-go.

**Architecture**: Siamese F.
- Shared encoder over peptide features.
- `concat(f_A, f_B) -> MLP -> Delta_y` (regression).
- Antisymmetrized in the model: `pred = 0.5 * (head(f_A, f_B) - head(f_B, f_A))`,
  the same at train and at inference.

> **Superseded (2026-08-19).** This originally read "swap augmentation in
> training; symmetrize at inference" — two different combinations of the head's
> two orderings. The antisymmetrization now lives in `PairModel.pair_score`, so
> the model has one output and `loss.kind` selects only the loss applied to it.
> The measured comparisons further down this doc (including the toy-model
> "no swap aug" ablations) predate that change and are kept as recorded.

**Training data**: Graph-sampled pairs (instead of random pairs).
- Build a graph offline: edge if two peptides differ by <3 modifications.
- Sample training pairs from the edge list, balanced across zones (and
  optionally by modification count or type).

**Inference**: Input is exactly two peptides. No graph lookup, no neighbor
search, no GNN message passing. Identical to plain siamese F.

The graph is a *training-time* tool for choosing informative pairs. It's
not part of the model architecture and not part of the inference path.

---

## 1. Use Case Scope

This work is for **lead optimization**, not lead discovery. Specifically:

- We have a candidate peptide that binds a target.
- We want to make small structural modifications to improve permeability.
- We rank candidate modifications using the model so the wet lab focuses on
  promising ones.

Within this scope the model is genuinely useful (synthesis cost reduction,
faster iteration, sometimes catching non-obvious wins). It does not
predict activity, toxicity, or pharmacokinetics — those would need
complementary models.

---

## 2. Why Pairs and Not Solo Regression

Predicting Delta_y directly (not absolute permeability) buys us:

1. **Cancels per-peptide measurement noise / batch effects** — the difference
   target is cleaner than absolute targets when measurements have run-to-run
   variation.
2. **Matches the actual decision question** — "is B better than A?" is
   what the chemist needs to know, not the absolute value.
3. **Easier learning task** — relative ordering and magnitude of difference
   is simpler to learn than calibrated absolute values.

If per-peptide noise is small (as in our toy), solo regression on y followed
by subtraction at inference is nearly as good. Pair training wins more
clearly when measurement noise is large or when measurements come from
different scales/batches.

---

## 3. Why Regression, Not Classification

Earlier in the design we considered 3-class softmax (neg/hard/pos). It
underperformed regression on Delta_y because:

- Softmax outputs are bounded; predicting `P(pos) - P(neg)` compresses
  predictions to [-1, 1] and loses magnitude information.
- Regression naturally penalizes "far mistakes" (predicting +1 when true is
  -1) more than "close mistakes" (predicting +0.3 when true is +0.5).
- Threshold ±0.43 can be applied at inference without retraining; if the
  threshold changes, no retraining needed.

Apply the discrete zone thresholds **only at inference**.

---

## 4. Architecture: Siamese F

### Shared encoder
Two-layer MLP over peptide features (in the toy: `10 -> 64 -> 64` with ReLU).
In production, replaced with a stronger encoder appropriate to the input
representation (e.g., MLP over fingerprints, transformer over sequence,
or pretrained protein LM embeddings).

### Pair head: concat -> MLP
```
fa, fb = encoder(A), encoder(B)
pair_feat = concat([fa, fb])
pred = head(pair_feat)               # MLP: 2*hidden -> hidden -> 1
```

### Why concat->MLP beats subtract-scores

Tried both in toy:
- **B (subtract-scores)**: `pred = score(A) - score(B)`. Antisymmetric by
  construction. Lower head capacity.
- **F (concat->MLP)**: pair features go through a small MLP head. Not
  antisymmetric by construction; learns it from data.

F wins consistently — even on equal data with no swap augmentation. The
extra head capacity matters more than the antisymmetric prior, even when
the data-generating process is genuinely "Delta_y = g(A) - g(B)."

### Swap augmentation

For every training pair `(A, B, Delta_y)`, also include `(B, A, -Delta_y)`. This
doubles the effective training signal for non-antisymmetric models like F.
For B-style antisymmetric models, swap aug is a no-op.

In the toy, swap aug roughly halved F's MAE (0.144 -> 0.067 over 3 seeds).

### Symmetrize at inference

```
pred = 0.5 x (model(A, B) - model(B, A))
```

Costs one extra forward pass per query. Enforces antisymmetry at inference
even though the model isn't antisymmetric by construction. Slightly better
accuracy and ensures input order doesn't change the answer.

---

## 5. Graph as Sampler

The peptide library forms a natural graph: nodes are peptides, edges
connect peptides differing by <3 modifications. This graph is used **only
for training-time pair sampling**.

### Why use the graph for sampling

- **Random pair sampling** from a peptide library produces many pairs of
  unrelated peptides. Their Delta_y reflects scaffold differences, not
  modifications — noisy signal for the model.
- **Edge-sampled pairs** are structurally close, and Delta_y reflects the actual
  effect of small modifications — the regime that matches inference.
- **Natural balance points**: can sample equal numbers of 1-modification
  vs. 2-modification edges, or equal counts of D/L / N-methylation /
  substitution edges, or balance across zones.

### Why not use the graph at inference

- **B is hypothetical at inference** — it doesn't exist yet, so it has no
  experimental measurements and no real "neighbors" in the dataset.
- **A and B are intentionally close** (small modification). If we used a
  GNN to aggregate over A's neighbors and B's neighbors, the resulting
  embeddings `f_A, f_B` become very similar (over-smoothing), washing out
  the very Delta_y signal we're trying to predict.
- **GNN inference path is complex** — needs to find B's neighbors, run
  subgraph forward pass, etc. Not worth the complexity for a use case
  where one node is novel by construction.

So: **graph informs training, not inference.** Inference is just two
peptides -> encoder -> concat -> head -> Delta_y. Same as plain F.

---

## 6. Data Sampling Details

### Pair sampling from the edge list

Pre-compute the edge list once (offline):
```
For each pair (i, j) of peptides:
    count = number of modifications between i and j
    if count < 3:
        edges.append((i, j, count, modification_type_info))
```

Cost: O(N^2) once. For N = 5000, that's 12.5M pair comparisons — seconds.
Storage: O(num_edges x small_int) — typically tens of MB.

### Sampling strategy: node-uniform

The R1 training-pool sampler
(`src/pair_edge_sampler.py::PairEdgeSampler`) is single-mode:

1. **Anchor cycle.** For each batch slot, cycle deterministically through
   the R1 peptide list (shuffled per cycle; reshuffles when exhausted).
2. **Edge draw.** From the cycled peptide, draw one of its incident
   edges uniformly at random (with replacement at the edge level).
3. Yield `(batch, idx_A, idx_B, delta_y, pampa_i, pampa_j)`. The two
   `pampa_*` endpoints are the pair's `PAMPA_norm` values, consumed only by
   the out-range/censored losses (significance_bce) to locate clamped
   endpoints; plain-MSE consumers ignore them.

Effect: every R1 peptide gets equal per-epoch backbone exposure
regardless of degree. This corrects for multi-source degree imbalance —
Townsend and Furukawa contribute much denser pair graphs than Wang or
Naylor, so edge-uniform sampling would over-represent the dense sources.

**Epoch length.** `ceil(n_peptides / batch_size)`. Each peptide is
visited exactly once per epoch as the batch's "anchor" plus ~1 additional
time as someone else's anchor's partner (the count varies with degree),
giving ~2 backbone exposures per peptide per epoch. Matches the Single
convention where one epoch = one pass through train peptides.

**Epoch-equivalence vs Single (for comparing training length).** Both modes
run the *same* number of optimizer steps per epoch (`ceil(n_peptides /
batch_size)`), but each pair batch encodes `2*B` peptides (anchors + partners)
vs `B` in Single. So a pair epoch costs **~2x the backbone compute** of a
single epoch and gives each peptide **~2x the exposures** — while the gradient-
update count per epoch is identical. When comparing convergence or epoch
budgets across modes, treat one pair epoch as ~2 single epochs of per-peptide
exposure (and ~2x wall-clock, since training is backbone-bound), NOT as an
extra factor of optimizer steps.

**Featurization-decoupled.** `collate_fn` is injected at construction,
so the same sampler class works for chemprop `BatchMolGraph`, PyG
`Batch`, or the painn3d dict.

### What earlier iterations supported (removed)

Earlier versions of the sampler had three balancing axes — by Δy zone
(NEG / HARD / POS), by modification type (D/L / methylation /
substitution), by modification count (1-mod / 2-mod). All three are
gone; the only sampler is node-uniform. The simplification is
intentional:

- Zone balancing helps against regression-to-the-mean on a single-source
  training pool but becomes hard to interpret in the multi-source regime
  where the natural `pampa_diff` distribution varies per source.
- Node-uniform anchoring fixes the more acute multi-source problem
  (per-source degree imbalance) with one clean lever and no extra
  YAML knobs to tune.

The sampling strategy is fixed in code, not configured per-run; this
documents the design intent of that choice.

### What the graph threshold controls

`<3 modifications` is a reasonable default. Lower threshold = sparser graph,
cleaner edge meaning; higher threshold = denser graph, blurrier meaning.
Sanity check: average degree should land somewhere in 5–50. If the graph
is too sparse, loosen; if too dense, tighten.

### Training-test split

Avoid leaking pairs across split. The split is **at the peptide
level**: assign each peptide to one of {train, val, test}, then derive
every edge's role from where its two endpoints sit. Splitting edges
randomly lets a peptide appear on both sides of the partition, which
launders identity leakage as generalization.

#### The three edge regimes

Once peptides are split, each edge falls into one of three regimes:

| regime                 | endpoints                  | evaluates                         |
| ---------------------- | -------------------------- | --------------------------------- |
| **R1 transductive**    | both train                 | training pool — sampled for SGD; not reported as a metric |
| **R2 semi-inductive**  | one train, one val/test    | "given known A, predict Delta_y for novel modification B" — headline lead-opt metric |
| **R3 inductive**       | both val/test              | "predict Delta_y between two never-seen peptides" — hardest setting |

Edges with one endpoint in val and the other in test are dropped — no
clean assignment. Typically ~1–2 % of edges; not a meaningful loss.

R2 is the headline metric — it matches the lead-opt scenario (A is
real, B is hypothetical). R3 is the out-of-distribution stress test.
R1 is a sanity check on training-pool fit, never the headline number.

#### Per-component handling

The pair-distance rule rejects edges between peptides with different
ring topologies (see [`peptide-pair-distance.md`](peptide-pair-distance.md)
rule 4). So the graph splits into one connected component per
topology. **Run the split independently per component** — there are
no cross-component edges, and small components don't have to share a
stratification budget with large ones.

Concretely for Kelly: three components by HELM connectivity (L1
alone, L2+L3 merged, L4 alone). Each component gets its own 80/10/10
split.

#### Isolation failure mode

A held-out peptide is **same-side-isolated** if none of its graph
neighbors lands in the same val/test set — it can never appear in an
R3 (both-held-out) pair. R2 still works for that peptide, but R3
coverage is uneven.

The probability scales as `(1 - holdout_fraction) ^ degree`, so
isolation bites in **small or sparse components** with **small
holdout fractions**. Empirical Kelly numbers at dis <= 3 across the 10
existing `strat_split_*` columns:

| component        | n_peptides | avg degree | isolated test peps per split   |
| ---------------- | ---------: | ---------: | ----------------------------- |
| L1               |       1098 |       93.8 | 0 (all 10 splits)             |
| L2+L3 merged     |        213 |       57.1 | 0–1 (rare)                    |
| **L4**           |     **85** |   **32.0** | **0–1 per split, mostly L4** |

Random splitting is safe in dense components and leaves the rare
isolated peptides as a tolerable loss. In sparse components (Kelly
L4; entire Wang or Naylor sources at modest threshold) it becomes a
real coverage problem.

#### Connected-cluster holdout via K-way balanced BFS partition

When random splitting causes isolation, replace random peptide-level
sampling with a **partition** of the component into K connected
sub-clusters of roughly equal size, then assign clusters to splits.

Algorithm:

1. **Pick K seeds** by farthest-point sampling on graph distance, so
   seeds are spread across the component.
2. **Grow K clusters round-robin** — each cluster expands by one
   neighbor per round, starting from its seed. All clusters expand at
   the same rate, giving size-balanced clusters.
3. **Assign clusters to splits** — for one cluster per split per role:
   - test for split *k*  = cluster *k*
   - val  for split *k*  = cluster (*k* + offset) mod K, with offset ≠ 0
   - train for split *k* = all remaining clusters

By construction this guarantees:

- Every cluster is connected (every held-out peptide has same-side
  partners -> no R3-isolation).
- Every peptide appears in test in exactly one split and in val in
  exactly one (different) split (perfect coverage rotation).
- Test and val for a given split are different clusters of the same
  partition, hence automatically disjoint.

**Why a naive single-seed BFS rotation fails.** A simpler rotation
"pick K different seeds, one per fold; BFS *size* peptides from each
seed" looks like it should rotate too, but it doesn't on dense
graphs: BFS from neighboring seeds reaches overlapping
neighborhoods. Empirically on Kelly L4 with seeds spaced every 8
sorted-IDs, only 46 % of L4 peptides ever appear in test across 10
folds. The K-way partition fixes this because each peptide is in
*exactly one* cluster — the partition does the disjointness for you.

**Example (Kelly L4, 85 peptides, K = 10):** clusters of 8–9
peptides each, all connected; per fold test ∈ {8, 9}, val ∈ {8, 9},
train = 68; zero isolation; 100 % coverage.

#### Cluster fragmentation for larger components

For a large component, holding out *one whole cluster* per fold (test
= cluster *k*, single cluster) creates a giant connected unseen
region — fine for sparse components like L4 (a 9-peptide block is
small), but problematic for L1 where one cluster would be ~110
peptides — ~10 % of the component as a single contiguous block the
model never approaches. That over-states the difficulty of the
deployment regime, where the chemist is optimizing around a known A
and the model has typically seen many close analogs.

The fix: use **more clusters** and **multiple clusters per fold**. For
a target 10 % holdout per fold:

| component   | K (clusters) | clusters/fold | per-cluster size |
| ----------- | -----------: | ------------: | ---------------: |
| L1 (1098)   |           50 |             5 | ~22              |
| L2+L3 (213) |           20 |             2 | ~11              |
| L4 (85)     |           10 |             1 | ~9               |

Round-robin fold assignment: fold *k* uses test clusters
`{k, k+10, k+20, …}` (every 10th cluster). Each cluster appears in
test in exactly one of the 10 folds, and the 5 test fragments per L1
fold are spread across L1 by construction (not adjacent).

#### Closed-form trade-off: random vs. cluster

Let *f* = fraction of edges that are within-cluster (within-cluster
endpoints have correlated roles; cross-cluster endpoints are
independent). For a single fold under 80 / 10 / 10:

```
R1   (training pool)     = E x (0.64 + 0.16 * f)        ↑ in f
R2   (one held-out)      = E x 0.32 * (1 - f)           ↓ in f
R3   (both held-out)     = E x (0.02 + 0.18 * f)        ↑ in f
dropped (val/test mix)   = E x 0.02 * (1 - f)           ↓ in f
non-R1 (eval edges)      = E x (0.36 - 0.16 * f)        ↓ in f
```

Endpoints:

- random: *f* = 0  -> R2 = 0.32 E, R3 = 0.02 E.
- single giant cluster as test: *f* -> 1  -> R2 = 0, R3 = 0.20 E.
- cluster fragmentation: intermediate *f* ~= 0.10–0.20.

Implications:

- **Maximize R2** (lead-opt headline metric): minimize *f* -> random.
- **Maximize R3** (regional generalization): maximize *f* -> single
  big cluster, but at the cost of the giant-unseen-region problem.
- **Maximize total eval edges (R2 + R3 + dropped)**: minimize *f* ->
  random.
- **No isolation in held-out set**: random fails in sparse
  components; cluster always works.

So under almost any natural aggregate objective, **random is
theoretically optimal** — unless a constraint (isolation, low R3
sample size) forces clustering.

Empirical Kelly comparison (mean across 10 folds, all components):

| metric      | random | cluster (K=50/20/10) | Delta            |
| ----------- | -----: | -------------------: | :----------- |
| R1          | 37,649 |               39,431 | +1,782 (+5%) |
| R2_val      |  9,454 |                7,813 | -17%         |
| R2_test     |  9,481 |                8,859 | -7%          |
| R3_val      |    590 |                  858 | +45%         |
| R3_test     |    580 |                  943 | +63%         |
| dropped     |  1,192 |                1,044 | -12%         |
| non-R1 total| 21,297 |               19,517 | -8%          |

Cluster trades **8 % of total eval edges** (mostly R2 boundary edges)
for **+60 % R3 with lower per-fold variance**. The "lost" eval edges
shift to R1 (training pool grows). Whether that trade is worth it
depends on whether R3 evaluation matters and whether random isolates.

#### Principled algorithm for picking the split mode

```
for each connected component:
    if random per-peptide split has isolation = 0 across all folds:
        use random      # f = 0, optimal under R2 / total-non-R1
    else:
        use K-way balanced BFS partition with smallest K
        s.t. clusters are still connected and isolation = 0
```

For Kelly at dis <= 3:

| component   | random isolation rate | chosen split  |
| ----------- | --------------------: | ------------- |
| L1 (1098)   |  0 / 10 folds         | **random**    |
| L2+L3 (213) |  0–1 / 10 folds       | **random**    |
| L4 (85)     |  0–2 / 10 folds       | **K-way (K=10)** |

For sparser future sources (Naylor at 54 peptides, Wang at 62) random
would isolate aggressively, so cluster is mandatory there.

Empirical "try and check" only matters for two questions:

1. **In cluster mode, how small can K go before clusters disconnect?**
   Graph-structural; verified per component. K = 10 works on L4 for
   Kelly's edge density at dis <= 3.
2. **The 10/10/80 fractions themselves.** The formula above assumes
   them; if you change to e.g. 5/5/90, redo the constants.

---

## 7. Loss & Training

```
Optimizer: Adam, lr=1e-3
Loss: MSE on Delta_y
Batch: 256 pairs (toy)
Epochs: 30 (toy; real training likely needs more)
```

Plain MSE on Delta_y worked best in the toy. We tested:
- **Huber loss + sample weighting** — no improvement over MSE in the
  balanced-training regime.
- **Two-head model** (regression + classification heads, joint loss) —
  comparable to MSE; didn't reduce regression-to-mean further.

These are insurance against problems that didn't materialize because the
training was already balanced and the architecture (F + symmetrize) was
already well-suited to the task. Reach for them only if a confusion-matrix
analysis on real data reveals a specific problem.

---

## 8. Toy Experiment Final Results

From v4 (3 seeds, mean ± std):

| Variant | MAE Delta_y | Recall NEG | Recall HARD | Recall POS |
|---|---|---|---|---|
| B (subtract-scores) | 0.197 ± 0.001 | 0.929 | 0.809 | 0.934 |
| F-fair (no swap aug) | 0.144 ± 0.002 | 0.944 | 0.847 | 0.958 |
| **F-aug (with swap)** | **0.067 ± 0.002** | **0.977** | **0.928** | **0.980** |
| F-allpairs (B^2 in batch) | 0.254 ± 0.009 | 0.907 | 0.735 | 0.920 |

Variance across seeds is small — gaps are real, not noise.

---

## 9. Why GNN Was Considered and Then Dropped

The graph framing made full GNN tempting:
- Edge prediction is a textbook GNN application (LinkedIn-style link
  prediction is structurally identical).
- Neighborhood smoothing could reduce per-peptide noise.
- Semi-supervised use of unlabeled peptides could help.

But for **this specific inference setup** — A is real, B is hypothetical —
the GNN's value collapses:

- f_A benefits from graph context (A has neighbors, has measurement).
- f_B doesn't benefit — B is novel, its only "neighbor" is essentially A
  itself, and aggregating over A's neighbors makes f_B ~= f_A.
- The model then has to extract Delta_y from `concat(f_A, f_A-ish)`, which
  is harder, not easier.

Plus the engineering cost (PyG/DGL infrastructure, neighbor sampling,
inference-time subgraph construction, caching pipelines) is real. For a
5K-peptide library, it's not worth chasing for what is likely a marginal
gain.

**Conclusion**: skip GNN message passing. Use the graph only for sampling.

---

## 10. Things to Add If You Want More Mileage

In rough order of impact-per-effort:

1. **Modification metadata as edge features** in the head:
   `head(concat(f_A, f_B, modification_descriptor))`. The modification
   type, position, and residue change are cheap, discrete, and exactly the
   information the model needs. Probably the single highest-value extension.

2. **Use a stronger encoder**. Pretrained protein language models (ESM2,
   etc.) likely produce much better per-peptide features than a small MLP
   from scratch. Most of the win comes from the encoder, not the head.

3. **Train an activity-preservation companion model**. Permeability gain is
   useless if it kills target binding. A second model that predicts
   activity change for the same modification lets you filter modifications
   that look promising on permeability alone.

4. **Active learning loop**: at each round, the model proposes which
   modifications to synthesize next to maximize information gain (not
   just predicted Delta_y). Compresses experimental cycles.

---

## 11. Pseudocode Summary

```
# Offline: build the graph
edges = []
for i, j in pairs(peptides):
    n_mods = num_modifications(i, j)
    if n_mods < 3:
        edges.append((i, j, n_mods, mod_type))

# Pre-compute zone for each edge (used in analysis/breakdowns, not training)
for e in edges:
    e.zone = sign_zone(y[e.i] - y[e.j])    # 0=neg, 1=hard, 2=pos

# Training: node-uniform sampling from R1 edges
#   each batch slot draws a peptide from a per-cycle shuffled list,
#   then a random incident edge of that peptide.
peptides = unique_ids_in(edges)
n_batches_per_epoch = ceil(len(peptides) / BATCH_SIZE)

for epoch in range(N_EPOCHS):
    shuffle(peptides)
    cycler = iter_cycle(peptides)      # reshuffles each cycle
    for _ in range(n_batches_per_epoch):
        pids = [next(cycler) for _ in range(BATCH_SIZE)]
        batch_edges = [random_choice(incident_edges_of[p]) for p in pids]
        pairs = [(i, j, y[i] - y[j]) for (i, j, ...) in batch_edges]

        f_a = encoder([p[0] for p in pairs])
        f_b = encoder([p[1] for p in pairs])
        pred      = head(concat([f_a, f_b]))
        pred_swap = head(concat([f_b, f_a]))    # swap-augmented; same backbone pass
        loss = 0.5 * (MSE(pred,      [p[2] for p in pairs])
                    + MSE(pred_swap, [-p[2] for p in pairs]))

        opt.zero_grad(); loss.backward(); opt.step()

# Inference: just two peptides
def predict(A, B):
    f_a = encoder(A); f_b = encoder(B)
    pred = 0.5 * (head(concat([f_a, f_b])) - head(concat([f_b, f_a])))
    if pred > 0.43: return "POSITIVE"
    if pred < -0.43: return "NEGATIVE"
    return "HARD-TO-SAY"
```

---

## 12. Decision Checklist

When applying this design:

1. ☐ Targets are continuous? Use regression on Delta_y, not classification.
2. ☐ Training pairs sampled from the graph (close pairs, <3 modifications)?
3. ☐ Pairs balanced across zones (NEG/HARD/POS)?
4. ☐ Architecture: shared encoder + concat features + small MLP head + scalar Delta_y.
5. ☐ Swap augmentation: include `(B, A, -Delta_y)` for every `(A, B, Delta_y)`.
6. ☐ Symmetrize at inference: `pred = 0.5 x (model(A,B) - model(B,A))`.
7. ☐ Apply zone thresholds (±0.43) only at the very end of inference.
8. ☐ Train/test split at the peptide level, not the pair level.
9. ☐ Inspect confusion matrix and "mean predicted Delta_y by true zone" before
     adding any extra mechanisms.
10. ☐ Consider modification-metadata edge features as the next upgrade.

---

## 13. What's NOT in this design (and why)

- **GNN message passing**: doesn't help when one peptide is hypothetical at
  inference. Adds complexity without clear gain for this use case.
- **3-class softmax**: discards Delta_y magnitude information. Worse than
  regression + threshold.
- **Solo regression on y, subtract at inference**: works if measurement
  noise is small, but vulnerable to per-peptide noise that pair-training
  would cancel.
- **Huber loss / sample weighting / two-head**: didn't beat plain MSE in
  the balanced-training regime. Insurance against problems we don't have.
- **All-pairs B^2 within batch**: underperformed pre-built balanced pairs in
  the toy due to fewer optimizer steps and correlated within-batch
  gradients. Could be worth revisiting if the encoder becomes very
  expensive at scale.
- **Edge labels on the graph**: at the moment we use the graph only for
  sampling, not as features. If modification metadata is added later, it
  enters through the head as edge features — not via the graph at all.

---

## 14. Files

In `/mnt/user-data/outputs/`:

- `experiment.py` — first comparison (softmax / MSE / Huber+weight / two-head)
- `experiment_v2.py` — adds Model E (solo MSE on y, subtract at inference)
- `experiment_v3.py` — adds Model F (concat->MLP, with/without swap aug)
- `experiment_v4.py` — final fair comparison across 3 seeds
- `comparison*.png` — pred-vs-true scatter plots and distribution histograms
- `pair-architecture-and-sampling-design.md` — this document

---

## 15. Honest Caveats

- These results are from a small synthetic toy. Real peptide data may
  behave differently — especially the ranking among methods. Treat the
  toy as a sanity check on the design logic, not as a definitive result.
- The graph-as-sampler approach trains only on "close pairs." If at
  inference the model ever sees pairs that are structurally distant, it's
  extrapolating — performance there isn't validated.
- The model predicts permeability difference only. It says nothing about
  activity, toxicity, or any other property. Used in isolation, it can
  guide a chemist toward more permeable but less active analogs.
- Validate prospectively: train on past data, predict for novel
  modifications, then synthesize and test those. Retrospective benchmarks
  systematically overestimate real-world model performance.
