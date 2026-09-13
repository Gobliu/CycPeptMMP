# Peptide-pair distance

How we score the modification distance between two peptides for
pair-graph edge enumeration. Each chemically meaningful "event"
contributes 1 to the distance; events sum across positions. The metric
is dataset-agnostic — it works the same for Kelly, Wang, Naylor,
Furukawa, Townsend, and any future source whose residues fit the
classification below.

The complementary design context (why pair-graph at all, sampling
strategy, siamese-F head) is in
[`pair-architecture-and-sampling-design.md`](pair-architecture-and-sampling-design.md).

---

## Summary

**Residue classification.** Every residue has one main
chain — alpha-AA, peptoid, or beta-AA — and carries a canonical side-chain
id (same atoms ⇒ same id, regardless of attachment point). alpha-AA also
carries chirality (L/D) and N-methyl (yes/no); peptoid has neither; beta-AA
has chirality only if the data shows it varying.

**Per-position distance** `d(rA, rB)` at one position:

1. `rA = rB` -> 0.
2. Same main chain -> count axes that differ, only counting axes
   both residues have:
   - alpha-AA: side chain + D/L flip + N-methyl ⇒ 1, 2, or 3.
   - peptoid: side chain ⇒ 1.
   - beta-AA: side chain (+ D/L flip if both have it) ⇒ 1 or 2.
3. Different main chain -> 1 (main-chain change) + 1 if side chain also
   differs ⇒ 1 or 2.

**Pair distance** `dis(A, B)` between two peptides:

4. Different ring topology (different HELM connectivity, e.g. lariat
   vs head-to-tail, or different ring length) -> no edge.
5. Same topology:
   - Plain head-to-tail rings (`1:R1-L:R2` without anchors): `dis(A, B) = min_{0 <= r < L} sum_i d(rA[i], rB[(i+r) % L])`
     over all $L$ circular rotations of B (no chemical first residue).
   - Lariats, capped peptides, and bridged macrocycles: `dis(A, B) = sum_i d(rA[i], rB[i])`
     (fixed positional alignment anchored by the exocyclic tail/branch, cap, or bridge).

---

## Residue classification

Every residue is a record with up to five fields:

| field           | meaning                                                | when present                                  |
| --------------- | ------------------------------------------------------ | --------------------------------------------- |
| `main_chain_id` | main chain ∈ {alpha-AA, peptoid, beta-AA, capping}     | always                                        |
| `side_chain_id` | canonical side-chain key (e.g. `isobutyl`, `benzyl`)   | always (Gly carries `none`)                   |
| `stereo`        | L or D                                                 | alpha-AA only, except achiral alpha-AAs (Gly) |
| `n_methyl`      | True / False                                           | alpha-AA and beta-AA; peptoid never           |
| `anchors_ring`  | True / False (default `False`)                         | bridge units anchoring numbering (Mono115)    |

(The code field is named `stereo`; in prose we use "D/L flip" for the
distance-axis event.)

### What "side-chain id" means

Same atoms ⇒ same id. The key consequence:

- L-Leu (alpha-AA, isobutyl on Calpha) and `iBu_Gly` (peptoid, isobutyl on N)
  share the same `side_chain_id = isobutyl`, even though the attachment
  point differs.
- L-Phe (`benzyl` on Calpha) and `Bn_Gly` (`benzyl` on N) share
  `side_chain_id = benzyl`.
- L-Ala (`methyl` on Calpha) and `Sar` (= sarcosine, `methyl` on N) share
  `side_chain_id = methyl`.

This is what makes "alpha-AA ↔ peptoid with same side chain" score as a
single backbone-swap event (rule 3), not two events. Chemically it is
*the same atoms, rearranged* — that's worth flagging as a smaller
modification than a swap that changes the atoms too.

### Why peptoid has no D/L flip and no N-methyl axis

Peptoid Calpha is `–CH₂–`, two H's, achiral by construction -> no D/L flip
axis. The N already carries the side chain, so there is no separate
"is the nitrogen methylated?" axis distinct from "what is the
N-substituent?" — those collapse into `side_chain_id`.

---

## Per-position distance, with examples

### Case 1: identical residues

```
rA = rB ⇒ d = 0
```

### Case 2: same main chain

Count axes that differ, only counting axes both residues have.

**alpha-AA ↔ alpha-AA** (3 axes):

| pair            | side chain | D/L flip | N-methyl |   d   | comment                  |
| --------------- | :--------: | :------: | :------: | :---: | ------------------------ |
| L-Leu ↔ L-Leu   |     =      |    =     |    =     |   0   | identical                |
| L-Leu ↔ D-Leu   |     =      |    ≠     |    =     |   1   | D/L flip only            |
| L-Leu ↔ L-MeLeu |     =      |    =     |    ≠     |   1   | methylation only         |
| L-Leu ↔ L-Ala   |     ≠      |    =     |    =     |   1   | residue swap only        |
| L-Leu ↔ D-MeLeu |     =      |    ≠     |    ≠     |   2   | D/L flip + methyl        |
| L-Pro ↔ D-Leu   |     ≠      |    ≠     |    =     |   2   | side chain + D/L flip    |
| L-Pro ↔ D-MeLeu |     ≠      |    ≠     |    ≠     |   3   | all three axes           |
| Gly ↔ L-Ala     |     ≠      |   n/a    |    =     |   1   | Gly has no D/L flip axis |

**Peptoid ↔ peptoid** (1 axis: `side_chain_id`):

| pair                  |   d   | comment                    |
| --------------------- | :---: | -------------------------- |
| Bn_Gly ↔ Bn_Gly       |   0   | identical                  |
| Bn_Gly ↔ Pr_Gly       |   1   | Nsub differs               |
| Bn_Gly ↔ Bn(4-Cl)_Gly |   1   | Nsub differs (substituted) |

**beta-AA ↔ beta-AA** (1 or 2 axes — D/L flip only counted if both sides have it).
In our current data, beta-AA appears as `bHph` only, with no D/L variant
recorded. So in practice all beta-AA ↔ beta-AA pairs in our data score by
side chain only.

### Case 3: different main chain

`d = 1 (main-chain change) + 1 if side chain also differs.` The main-chain change
absorbs axes that exist on only one side — alpha-AA's D/L flip and N-methyl
are not counted separately when the other side is a peptoid (peptoid
has no such axes).

| pair              |  main chain   | side-chain match |   d   | comment                                                                                                             |
| ----------------- | :-----------: | :--------------: | :---: | ------------------------------------------------------------------------------------------------------------------- |
| L-Leu ↔ iBu_Gly   | alpha↔peptoid | match (isobutyl) |   1   | isomeric — same atoms, moved Calpha->N                                                                              |
| L-Phe ↔ Bn_Gly    | alpha↔peptoid |  match (benzyl)  |   1   | isomeric                                                                                                            |
| Sar ↔ L-Ala       | peptoid↔alpha |  match (methyl)  |   1   | isomeric                                                                                                            |
| L-Leu ↔ Bn_Gly    | alpha↔peptoid |     mismatch     |   2   | main-chain change + side-chain change                                                                                     |
| Me-D-Leu ↔ Bn_Gly | alpha↔peptoid |     mismatch     |   2   | D/L flip and methyl absorbed into main-chain change; differs from existing pipeline's score of 3 (see "Departures" below) |
| L-Phe ↔ bHph      |  alpha↔beta   |  match (benzyl)  |   1   | alpha↔beta isomeric                                                                                                 |
| L-Leu ↔ bHph      |  alpha↔beta   |     mismatch     |   2   | alpha↔beta main-chain change + side-chain change                                                                          |

---

## Pair distance, with examples

### Topology check

Two peptides with different HELM connectivity blocks are excluded
outright — there is no edge between them, and no distance is
computed. Different topologies in our data:

- Kelly's lariat ester closures (`2:R3-10:R2`, `3:R3-10:R2`,
  `4:R3-10:R2`) — incompatible across the four Kelly libraries unless
  L2 and L3 (which share `3:R3-10:R2`).
- Townsend's hexamer `1:R1-6:R2` vs heptamer `1:R1-7:R2`.
- Cross-source pairs in general (different scaffold families).

### Sum over positions and circular symmetry

For two same-topology peptides A and B of length L:

- **Plain head-to-tail rings (`1:R1-L:R2` without anchors):** A circular
  peptide consisting of a closed chain of identical backbone junctions has
  no chemical "first" residue: databases store it starting from whichever
  monomer the original paper selected. To make distance invariant to
  starting residue choices, B is evaluated across all $L$ circular
  rotations, taking the minimum distance:
  $$\text{dis}(A, B) = \min_{0 \le r < L} \sum_{i=0}^{L-1} d(r_A[i], r_B[(i + r) \bmod L])$$
  Ties break in favor of the smallest rotation (keeping $r=0$ whenever
  stored alignment is optimal). No sequence reversal is permitted:
  reversing sequence direction yields the retro peptide (inverted amide
  bonds $-\text{CO-NH}- \to -\text{NH-CO}-$), which is a different chemical
  entity.
- **Lariats, capped peptides, and bridged macrocycles:** Numbering is physically
  anchored by an exocyclic tail, branch point, terminal cap (e.g. `ac-` in
  Kelly), or sidechain bridge unit (e.g. `Mono115` in Faris, where
  `anchors_ring=True`), so peptides are compared strictly position by
  position ($r=0$).

**Worked example — Townsend hex pair:**

```
A = [A,    Bn_Gly, meL, dP, Bn_Gly, F]
B = [meA,  Pr_Gly, meL, dP, Bn_Gly, F]
     ^^^   ^^^^^^^^^^^  ^^  ^^^^^^^  ^

 pos  rA       rB       case                          rule fires        d_i
 ---  -------  -------  ----------------------------- ---------------- ---
 1    A        meA      alpha-AA ↔ alpha-AA                   methylation       1
 2    Bn_Gly   Pr_Gly   peptoid ↔ peptoid             Nsub differs      1
 3    meL      meL      identical                                       0
 4    dP       dP       identical                                       0
 5    Bn_Gly   Bn_Gly   identical                                       0
 6    F        F        identical                                       0
                                                       dis(A, B) =      2
```

**Multi-position examples:**

| description                                                        | d per position |  dis  |
| ------------------------------------------------------------------ | -------------- | :---: |
| Two single D/L flips at different positions (e.g. pos 4 and pos 5) | 1 + 1          |   2   |
| pos 4: L-Leu->D-MeLeu (= 2) plus pos 5: L-Leu->D-Leu (= 1)         | 2 + 1          |   3   |
| pos 1: L-Pro->D-MeLeu (= 3) plus pos 4: L-Leu->D-Leu (= 1)         | 3 + 1          |   4   |
| Three single D/L flips at three different positions                | 1 + 1 + 1      |   3   |

---

## Departures from the existing `<source>_pairs.pkl` pipeline

The legacy `compute_<source>_pairs.py` scripts also classify pairs but
use a slightly different scoring convention at one place:
**cross-backbone swaps where both D/L flip and methyl axes "vanish" on
the peptoid side count as 3 events** (D/L + methyl + residue all in
one position). Our rule scores these as 2 (main-chain change + side-chain
change), because the peptoid simply does not have D/L flip or methyl
axes — there is nothing to "flip" — so they don't get individual +1's.

Concretely, only `Me-dL ↔ Bn_Gly`-style pairs are affected
(Townsend's `n=3` category, **1,775 pairs** = 1,211 alpha↔peptoid +
564 alpha↔beta; the legacy `n=3` bucket has 1,775 entries and **all** of
them collapse to dist=2 under the new rule). For every other pair
the two pipelines agree on the count.

This is a deliberate choice consistent with the "1 event per
chemically meaningful axis change" principle. It is not a bug.

---

## Open items

The following are not yet locked down and should be confirmed before
the metric is used at scale:

- **beta-AA D/L flip handling.** `bHph` carries no D/L tag in the data, so
  for now beta-AA chirality is treated as "axis absent." If a beta-AA with
  varying chirality enters the dataset later, revisit.
- **Distance threshold for pair-graph edges.** Tentative default
  `dis <= 3` (captures every single-position triple change and small
  multi-position combinations). Looser cutoffs explode the edge count
  and dilute the "small modification" semantics.
- **Furukawa `Mono1, Mono34..45` opaque peptoid identities.** These
  are peptoids per `furukawa-summary.md` (mapping to SI codes A01–A20),
  but each individual `MonoN`'s side-chain id needs to be looked up
  from CycPeptMPDB's monomer-reference SMILES before
  `Mono*`-vs-`*_Gly` cross-naming pairs can be scored correctly. As an
  intermediate, treat each `MonoN` as its own opaque
  `side_chain_id = mono_<n>`; within-source same-naming pairs score
  correctly, cross-naming pairs may over-count.

- **Validate that all dist=1 axes have comparable effect on PAMPA.**
  The metric implicitly assumes a single D/L flip, a single methyl
  flip, a single residue substitution, a peptoid Nsub swap, and an
  isomeric cross-backbone swap all produce similar magnitudes of
  `|DeltaPAMPA|` — if not, the dist=1 lumping mis-balances the training
  pool and confuses the model about what "1 unit of distance" means
  in PAMPA terms.

  **Decision rule (the "2x rule") — heuristic trigger, not automatic
  action.** If one type's mean `|DeltaPAMPA|` is >= 2x another type's at
  the same nominal distance, **flag for review**. The decision to
  escalate the larger-effect type's distance by +1 (e.g. methylation
  becomes dist=2 instead of dist=1) is taken only after presenting
  the per-type statistics (n, mean, std, median) and getting explicit
  confirmation. Below 2x, treat the types as interchangeable at the
  same distance and rely on type-balancing in batch sampling instead.

  Kelly check (PAMPA_norm units, Hamming-1 subset):

  | dist | category                                  |     n | mean \|DeltaPAMPA_norm\| |    std | median |
  | ---- | ----------------------------------------- | ----: | -----------------------: | -----: | -----: |
  | 1    | a-a D/L flip                              | 2,208 |                   0.1786 | 0.1717 | 0.1300 |
  | 1    | a-a methyl (methylation)                  | 1,099 |                   0.2345 | 0.1992 | 0.1800 |
  | 2    | a-a methyl + D/L flip (legacy D/L+methyl) |   981 |                   0.2566 | 0.2061 | 0.2100 |

  - dist=1 max/min ratio = 0.2345 / 0.1786 = **1.31** — below 2x,
    no flag.
  - dist=2 single category; no ratio.

  Kelly's library design fixes residue identity per position, so
  Hamming-1 variation is D/L flip / methyl only — no
  `side_chain` or `main_chain` pairs occur.

  Townsend check (PAMPA_norm units, Hamming-1 subset, single-position
  axis only — multi-position pairs are checked separately by the
  graph builder, not here):

  | dist | category                                     |     n | mean \|DeltaPAMPA_norm\| |    std | median |
  | ---- | -------------------------------------------- | ----: | -----------------------: | -----: | -----: |
  | 1    | a-a D/L flip                                 | 4,570 |                   0.2501 | 0.3024 | 0.1400 |
  | 1    | a-a methyl (methylation)                     | 2,967 |                   0.3108 | 0.3186 | 0.2150 |
  | 1    | b-p main_chain (bHph ↔ Bn_Gly, both benzyl) |   295 |                   0.2669 | 0.3252 | 0.1250 |
  | 2    | a-p main_chain + side_chain                 | 4,812 |                   0.2660 | 0.2950 | 0.1700 |
  | 2    | a-a methyl + D/L flip (legacy D/L+methyl)    | 2,893 |                   0.3205 | 0.3146 | 0.2250 |
  | 2    | a-b main_chain + side_chain                 | 2,379 |                   0.3015 | 0.3298 | 0.1850 |
  | 2    | b-p main_chain + side_chain                 |   275 |                   0.2087 | 0.2360 | 0.1500 |

  - dist=1 max/min mean ratio = 0.3108 / 0.2501 = **1.24** — below 2x,
    no flag.
  - dist=2 max/min mean ratio = 0.3205 / 0.2087 = **1.54** — below 2x,
    no flag.

  Townsend's only genuinely new dist=1 category is `b-p main_chain`
  (bHph ↔ Bn_Gly, both with `side_chain_id = "benzyl"`); the candidate
  category `peptoid N-substituent swap (Bn_Gly ↔ Pr_Gly)` does not
  exist in Townsend because the two peptoid options never share a
  position (Bn_Gly only at X positions, Pr_Gly only at Y positions).
  Townsend has no new-rule dist=3 Hamming-1 pairs (every legacy `n=3`
  pair is alpha↔peptoid or alpha↔beta with absorbed D/L flip / methyl axes — see
  Departures).

  Furukawa check (PAMPA_norm units, Hamming-1 subset, after CSV
  dedup):

  | dist | category                                    |     n | mean \|DeltaPAMPA_norm\| |    std | median |
  | ---- | ------------------------------------------- | ----: | -----------------------: | -----: | -----: |
  | 1    | p-p side_chain (peptoid N-sub swap)         | 4,140 |                   0.4091 | 0.3446 | 0.3100 |
  | 1    | a-a side_chain (alpha residue substitution) |   735 |                   0.5117 | 0.3615 | 0.4700 |
  | 1    | a-a D/L flip                                |   432 |                   0.1929 | 0.1937 | 0.1400 |
  | 1    | a-a methyl (methylation)                    |   144 |                   0.2569 | 0.2212 | 0.2163 |
  | 2    | a-a side_chain + D/L flip                   |   180 |                   0.4935 | 0.3740 | 0.4000 |
  | 2    | a-a methyl + D/L flip                       |   144 |                   0.2997 | 0.2446 | 0.2475 |

  - dist=1 max/min mean ratio = 0.5117 / 0.1929 = **2.65** — **flags
    the 2x rule** (alpha residue sub vs D/L flip).
  - dist=2 max/min mean ratio = 0.4935 / 0.2997 = **1.65** — below 2x,
    no flag.

  Furukawa decision: **flag noted, escalation deferred** (2026-05-06).
  Lumping at dist=1 retained for now; revisit if Furukawa per-source
  training shows imbalance attributable to side-chain effects
  outweighing D/L flip / methyl. No alpha↔beta pairs in Furukawa (no beta residue
  in vocabulary). No isomeric cross-backbone pairs (no alpha-AA shares a
  side_chain_id with any peptoid in Furukawa's variable positions).

  Wang check (PAMPA_norm units, Hamming-1 subset):

  | dist | category                     |    n | mean \|DeltaPAMPA_norm\| |    std | median |
  | ---- | ---------------------------- | ---: | -----------------------: | -----: | -----: |
  | 1    | a-a methyl                   |   19 |                   0.2111 | 0.2270 | 0.1450 |
  | 1    | a-a side_chain               |   10 |                   0.2345 | 0.3171 | 0.1525 |
  | 1    | a-a D/L flip                 |    4 |                   0.3437 | 0.1586 | 0.3325 |
  | 2    | a-a methyl + side_chain      |    2 |                   0.3075 | 0.3571 | 0.3075 |
  | 2    | a-p main_chain + side_chain |    2 |                   0.1525 | 0.2157 | 0.1525 |

  - dist=1 max/min ratio = 0.3437 / 0.2111 = **1.63** — below 2x, no
    flag.
  - dist=2 only n=2 per category; ratio not meaningful.

  Wang's a-p main_chain pairs come from `Sar` (sarcosine =
  N-methyl-glycine, classified as peptoid with side_chain_id =
  "methyl") paired with alpha-AAs.

  Naylor check (PAMPA_norm units, Hamming-1 subset):

  | dist | category                |    n | mean \|DeltaPAMPA_norm\| |    std | median |
  | ---- | ----------------------- | ---: | -----------------------: | -----: | -----: |
  | 1    | a-a side_chain          |   99 |                   0.2473 | 0.2203 | 0.1900 |
  | 2    | a-a methyl + side_chain |    5 |                   0.1800 | 0.2363 | 0.0900 |

  Single category at each distance; no ratio to compute. Naylor's
  scaffold families fix D/L and methyl state per position by design,
  so within-family Hamming-1 variation is residue-substitution only —
  no D/L flip or methyl pairs occur.

  All five sources checked. No source escalates dist=1 categories
  past dist=2 at this time.

---

## See also

- [`pair-architecture-and-sampling-design.md`](pair-architecture-and-sampling-design.md)
  — siamese-F architecture, graph-as-sampler design, why pair training.
- [`../data-analysis/pair-data-summary.md`](../data-analysis/pair-data-summary.md)
  — cross-source Pair data summary; the legacy 7-category counts.
- [`../data-analysis/kelly-summary.md`](../data-analysis/kelly-summary.md),
  [`townsend-summary.md`](../data-analysis/townsend-summary.md),
  [`furukawa-summary.md`](../data-analysis/furukawa-summary.md),
  [`wang-summary.md`](../data-analysis/wang-summary.md),
  [`naylor-summary.md`](../data-analysis/naylor-summary.md)
  — per-source residue vocabularies and pair-set details.
