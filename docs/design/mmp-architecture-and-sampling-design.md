# Pairwise Δy Prediction — Design Notes & Takeaways

A summary of design decisions and what we learned for predicting permeability
difference Δy between two peptides, where the inference goal is a 3-way
decision: **negative** (Δy < −0.43), **hard-to-say** (−0.43 ≤ Δy ≤ 0.43), or
**positive** (Δy > 0.43).

---

## TL;DR — Final Design

**Use case**: lead optimization — peptide A binds the target but has poor
permeability; peptide B is a small modification of A (D/L swap,
N-methylation, or residue substitution); predict whether B is more permeable
than A, by how much, with enough confidence to decide go/no-go.

**Architecture**: Siamese F.
- Shared encoder over peptide features.
- `concat(f_A, f_B) → MLP → Δy` (regression).
- Swap augmentation in training; symmetrize at inference.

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

Predicting Δy directly (not absolute permeability) buys us:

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
underperformed regression on Δy because:

- Softmax outputs are bounded; predicting `P(pos) − P(neg)` compresses
  predictions to [−1, 1] and loses magnitude information.
- Regression naturally penalizes "far mistakes" (predicting +1 when true is
  −1) more than "close mistakes" (predicting +0.3 when true is +0.5).
- Threshold ±0.43 can be applied at inference without retraining; if the
  threshold changes, no retraining needed.

Apply the discrete zone thresholds **only at inference**.

---

## 4. Architecture: Siamese F

### Shared encoder
Two-layer MLP over peptide features (in the toy: `10 → 64 → 64` with ReLU).
In production, replaced with a stronger encoder appropriate to the input
representation (e.g., MLP over fingerprints, transformer over sequence,
or pretrained protein LM embeddings).

### Pair head: concat → MLP
```
fa, fb = encoder(A), encoder(B)
pair_feat = concat([fa, fb])
pred = head(pair_feat)               # MLP: 2*hidden → hidden → 1
```

### Why concat→MLP beats subtract-scores

Tried both in toy:
- **B (subtract-scores)**: `pred = score(A) − score(B)`. Antisymmetric by
  construction. Lower head capacity.
- **F (concat→MLP)**: pair features go through a small MLP head. Not
  antisymmetric by construction; learns it from data.

F wins consistently — even on equal data with no swap augmentation. The
extra head capacity matters more than the antisymmetric prior, even when
the data-generating process is genuinely "Δy = g(A) − g(B)."

### Swap augmentation

For every training pair `(A, B, Δy)`, also include `(B, A, −Δy)`. This
doubles the effective training signal for non-antisymmetric models like F.
For B-style antisymmetric models, swap aug is a no-op.

In the toy, swap aug roughly halved F's MAE (0.144 → 0.067 over 3 seeds).

### Symmetrize at inference

```
pred = 0.5 × (model(A, B) − model(B, A))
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
  unrelated peptides. Their Δy reflects scaffold differences, not
  modifications — noisy signal for the model.
- **Edge-sampled pairs** are structurally close, and Δy reflects the actual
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
  the very Δy signal we're trying to predict.
- **GNN inference path is complex** — needs to find B's neighbors, run
  subgraph forward pass, etc. Not worth the complexity for a use case
  where one node is novel by construction.

So: **graph informs training, not inference.** Inference is just two
peptides → encoder → concat → head → Δy. Same as plain F.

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

Cost: O(N²) once. For N = 5000, that's 12.5M pair comparisons — seconds.
Storage: O(num_edges × small_int) — typically tens of MB.

### Balancing strategies (apply as many as fit your data)

- **By zone** (Δy in NEG / HARD / POS): equal counts. Single most
  effective at preventing regression-to-mean.
- **By modification type** (D/L / methylation / substitution): if the
  three types have very different effect statistics, the model needs
  balanced exposure to each.
- **By modification count** (1-mod / 2-mod): the two have different Δy
  variance; balanced exposure avoids skew toward one regime.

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
| **R2 semi-inductive**  | one train, one val/test    | "given known A, predict Δy for novel modification B" — headline lead-opt metric |
| **R3 inductive**       | both val/test              | "predict Δy between two never-seen peptides" — hardest setting |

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
holdout fractions**. Empirical Kelly numbers at dis ≤ 3 across the 10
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

#### BFS slice-based holdout for sparse components

When random splitting risks isolation, hold out a **connected
sub-region** instead of random peptides. Pick a seed peptide;
breadth-first-search outward until the slice reaches the target
size. By construction every slice member has at least one slice-side
neighbor, so R3 is reachable for every held-out peptide.

```
def bfs_slice(graph, seed, size, taken):
    visited = {seed}; queue = [seed]
    while len(visited) < size and queue:
        cur = queue.pop(0)
        for nb in graph[cur]:
            if nb not in visited and nb not in taken:
                visited.add(nb)
                queue.append(nb)
    return visited
```

Pick a test seed → take that slice → pick a val seed disjoint from
test → take that slice → train = the rest.

For Kelly's L4 (seed = peptide 6983, target = 9 per side):

- 0 isolated peptides (random splits had 0–2)
- R3_test = 22 edges, R3_val = 26 edges (random average: 8 / 13)
- Dropped edges (val↔test boundary) = 43, higher than random's ~17
  because the two slices are adjacent.

#### Trade-off: random vs. slice

| approach | connectivity guarantee | chemistry coverage of test set |
| -------- | ---------------------- | ------------------------------ |
| random   | no                     | scattered — broad coverage     |
| slice    | yes                    | localized — one neighborhood   |

Random gets diversity for free but can isolate peptides in sparse
regions. Slice gets connectivity for free but concentrates evaluation
in one chemistry region.

#### Multi-fold rotation for the slice approach

A single-seed slice biases evaluation toward one corner of the
component. Mitigation: pick K seeds (one per fold), so a different
region is held out each fold. Across the K folds, every peptide
eventually appears in test, restoring coverage diversity. Mirrors the
existing 10 `strat_split_*` design.

#### Recommendation per dataset region

- **Dense, large components** (Kelly L1, L2+L3; expected for Townsend
  and most of Furukawa): random per-peptide split via the existing
  `strat_split_*` columns. Zero isolation at dis ≤ 3.
- **Sparse or small components** (Kelly L4; entire Wang and Naylor
  sources): BFS slice with multi-fold rotation. Override the random
  assignment for the affected component only.

---

## 7. Loss & Training

```
Optimizer: Adam, lr=1e-3
Loss: MSE on Δy
Batch: 256 pairs (toy)
Epochs: 30 (toy; real training likely needs more)
```

Plain MSE on Δy worked best in the toy. We tested:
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

| Variant | MAE Δy | Recall NEG | Recall HARD | Recall POS |
|---|---|---|---|---|
| B (subtract-scores) | 0.197 ± 0.001 | 0.929 | 0.809 | 0.934 |
| F-fair (no swap aug) | 0.144 ± 0.002 | 0.944 | 0.847 | 0.958 |
| **F-aug (with swap)** | **0.067 ± 0.002** | **0.977** | **0.928** | **0.980** |
| F-allpairs (B² in batch) | 0.254 ± 0.009 | 0.907 | 0.735 | 0.920 |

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
  itself, and aggregating over A's neighbors makes f_B ≈ f_A.
- The model then has to extract Δy from `concat(f_A, f_A-ish)`, which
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
   just predicted Δy). Compresses experimental cycles.

---

## 11. Pseudocode Summary

```
# Offline: build the graph
edges = []
for i, j in pairs(peptides):
    n_mods = num_modifications(i, j)
    if n_mods < 3:
        edges.append((i, j, n_mods, mod_type))

# Pre-compute zone for each edge
for e in edges:
    e.zone = sign_zone(y[e.i] - y[e.j])    # 0=neg, 1=hard, 2=pos

# Training: stratified sampling from edges
for epoch in range(N_EPOCHS):
    for batch in stratified_batches(edges, by=['zone'], size=256):
        pairs = [(p_i, p_j, y_i - y_j) for (i, j, ...) in batch]
        # Augment with swapped pairs
        pairs += [(p_j, p_i, y_j - y_i) for ...]

        f_a = encoder([p[0] for p in pairs])
        f_b = encoder([p[1] for p in pairs])
        pred = head(concat([f_a, f_b]))
        loss = MSE(pred, [p[2] for p in pairs])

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

1. ☐ Targets are continuous? Use regression on Δy, not classification.
2. ☐ Training pairs sampled from the graph (close pairs, <3 modifications)?
3. ☐ Pairs balanced across zones (NEG/HARD/POS)?
4. ☐ Architecture: shared encoder + concat features + small MLP head + scalar Δy.
5. ☐ Swap augmentation: include `(B, A, −Δy)` for every `(A, B, Δy)`.
6. ☐ Symmetrize at inference: `pred = 0.5 × (model(A,B) − model(B,A))`.
7. ☐ Apply zone thresholds (±0.43) only at the very end of inference.
8. ☐ Train/test split at the peptide level, not the pair level.
9. ☐ Inspect confusion matrix and "mean predicted Δy by true zone" before
     adding any extra mechanisms.
10. ☐ Consider modification-metadata edge features as the next upgrade.

---

## 13. What's NOT in this design (and why)

- **GNN message passing**: doesn't help when one peptide is hypothetical at
  inference. Adds complexity without clear gain for this use case.
- **3-class softmax**: discards Δy magnitude information. Worse than
  regression + threshold.
- **Solo regression on y, subtract at inference**: works if measurement
  noise is small, but vulnerable to per-peptide noise that pair-training
  would cancel.
- **Huber loss / sample weighting / two-head**: didn't beat plain MSE in
  the balanced-training regime. Insurance against problems we don't have.
- **All-pairs B² within batch**: underperformed pre-built balanced pairs in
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
- `experiment_v3.py` — adds Model F (concat→MLP, with/without swap aug)
- `experiment_v4.py` — final fair comparison across 3 seeds
- `comparison*.png` — pred-vs-true scatter plots and distribution histograms
- `mmp-architecture-and-sampling-design.md` — this document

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
