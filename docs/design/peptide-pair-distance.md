# Peptide-pair distance

How we score the modification distance between two peptides for
pair-graph edge enumeration. Each chemically meaningful "event"
contributes 1 to the distance; events sum across positions. The metric
is dataset-agnostic — it works the same for Kelly, Wang, Naylor,
Furukawa, Townsend, and any future source whose residues fit the
classification below.

The complementary design context (why pair-graph at all, sampling
strategy, siamese-F head) is in
[`mmp-architecture-and-sampling-design.md`](mmp-architecture-and-sampling-design.md).

---

## Summary

**Residue classification.** Every residue belongs to one backbone
family — α-AA, peptoid, or β-AA — and carries a canonical side-chain
id (same atoms ⇒ same id, regardless of attachment point). α-AA also
carries stereo (L/D) and N-methyl (yes/no); peptoid has neither; β-AA
has stereo only if the data shows it varying.

**Per-position distance** `d(rA, rB)` at one position:

1. `rA = rB` → 0.
2. Same backbone family → count axes that differ, only counting axes
   both residues have:
   - α-AA: side chain + stereo + N-methyl ⇒ 1, 2, or 3.
   - peptoid: side chain ⇒ 1.
   - β-AA: side chain (+ stereo if both have it) ⇒ 1 or 2.
3. Different backbone family → 1 (family swap) + 1 if side chain also
   differs ⇒ 1 or 2.

**Pair distance** `dis(A, B)` between two peptides:

4. Different ring topology (different HELM connectivity, e.g. lariat
   vs head-to-tail, or different ring length) → no edge.
5. Same topology → `dis(A, B) = sum_i d(rA[i], rB[i])`.

---

## Residue classification

Every residue is a record with up to four fields:

| field           | meaning                                              | when present                          |
| --------------- | ---------------------------------------------------- | ------------------------------------- |
| `family`        | backbone family ∈ {α-AA, peptoid, β-AA}              | always                                |
| `side_chain_id` | canonical side-chain key (e.g. `isobutyl`, `benzyl`) | always (Gly carries `none`)           |
| `stereo`        | L or D                                               | α-AA only, except achiral α-AAs (Gly) |
| `n_methyl`      | True / False                                         | α-AA and β-AA; peptoid never          |

### What "side-chain id" means

Same atoms ⇒ same id. The key consequence:

- L-Leu (α-AA, isobutyl on Cα) and `iBu_Gly` (peptoid, isobutyl on N)
  share the same `side_chain_id = isobutyl`, even though the attachment
  point differs.
- L-Phe (`benzyl` on Cα) and `Bn_Gly` (`benzyl` on N) share
  `side_chain_id = benzyl`.
- L-Ala (`methyl` on Cα) and `Sar` (= sarcosine, `methyl` on N) share
  `side_chain_id = methyl`.

This is what makes "α-AA ↔ peptoid with same side chain" score as a
single backbone-swap event (rule 3), not two events. Chemically it is
*the same atoms, rearranged* — that's worth flagging as a smaller
modification than a swap that changes the atoms too.

### Why peptoid has no stereo and no N-methyl axis

Peptoid Cα is `–CH₂–`, two H's, achiral by construction → no stereo
axis. The N already carries the side chain, so there is no separate
"is the nitrogen methylated?" axis distinct from "what is the
N-substituent?" — those collapse into `side_chain_id`.

---

## Per-position distance, with examples

### Case 1: identical residues

```
rA = rB ⇒ d = 0
```

### Case 2: same backbone family

Count axes that differ, only counting axes both residues have.

**α-AA ↔ α-AA** (3 axes):

| pair            | side chain | stereo | N-methyl |   d   | comment                |
| --------------- | :--------: | :----: | :------: | :---: | ---------------------- |
| L-Leu ↔ L-Leu   |     =      |   =    |    =     |   0   | identical              |
| L-Leu ↔ D-Leu   |     =      |   ≠    |    =     |   1   | D/L flip only          |
| L-Leu ↔ L-MeLeu |     =      |   =    |    ≠     |   1   | methylation only       |
| L-Leu ↔ L-Ala   |     ≠      |   =    |    =     |   1   | residue swap only      |
| L-Leu ↔ D-MeLeu |     =      |   ≠    |    ≠     |   2   | D/L + methyl           |
| L-Pro ↔ D-Leu   |     ≠      |   ≠    |    =     |   2   | side chain + stereo    |
| L-Pro ↔ D-MeLeu |     ≠      |   ≠    |    ≠     |   3   | all three axes         |
| Gly ↔ L-Ala     |     ≠      |  n/a   |    =     |   1   | Gly has no stereo axis |

**Peptoid ↔ peptoid** (1 axis: `side_chain_id`):

| pair                  |   d   | comment                    |
| --------------------- | :---: | -------------------------- |
| Bn_Gly ↔ Bn_Gly       |   0   | identical                  |
| Bn_Gly ↔ Pr_Gly       |   1   | Nsub differs               |
| Bn_Gly ↔ Bn(4-Cl)_Gly |   1   | Nsub differs (substituted) |

**β-AA ↔ β-AA** (1 or 2 axes — stereo only counted if both sides have it).
In our current data, β-AA appears as `bHph` only, with no D/L variant
recorded. So in practice all β-AA ↔ β-AA pairs in our data score by
side chain only.

### Case 3: different backbone family

`d = 1 (family swap) + 1 if side chain also differs.` The family swap
absorbs axes that exist on only one side — α-AA's stereo and N-methyl
are not counted separately when the other side is a peptoid (peptoid
has no such axes).

| pair              | family swap | side-chain match |   d   | comment                                                                                                           |
| ----------------- | :---------: | :--------------: | :---: | ----------------------------------------------------------------------------------------------------------------- |
| L-Leu ↔ iBu_Gly   |  α↔peptoid  | match (isobutyl) |   1   | isomeric — same atoms, moved Cα→N                                                                                 |
| L-Phe ↔ Bn_Gly    |  α↔peptoid  |  match (benzyl)  |   1   | isomeric                                                                                                          |
| Sar ↔ L-Ala       |  peptoid↔α  |  match (methyl)  |   1   | isomeric                                                                                                          |
| L-Leu ↔ Bn_Gly    |  α↔peptoid  |     mismatch     |   2   | family swap + side-chain change                                                                                   |
| Me-D-Leu ↔ Bn_Gly |  α↔peptoid  |     mismatch     |   2   | stereo and methyl absorbed into family swap; differs from existing pipeline's score of 3 (see "Departures" below) |
| L-Phe ↔ bHph      |     α↔β     |  match (benzyl)  |   1   | α↔β isomeric                                                                                                      |
| L-Leu ↔ bHph      |     α↔β     |     mismatch     |   2   | α↔β family swap + side-chain change                                                                               |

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

### Sum over positions

For two same-topology peptides A and B of length N, walk through the N
positions, apply the per-position rule at each, and sum.

**Worked example — Townsend hex pair:**

```
A = [A,    Bn_Gly, meL, dP, Bn_Gly, F]
B = [meA,  Pr_Gly, meL, dP, Bn_Gly, F]
     ^^^   ^^^^^^^^^^^  ^^  ^^^^^^^  ^

 pos  rA       rB       case                          rule fires        d_i
 ---  -------  -------  ----------------------------- ---------------- ---
 1    A        meA      α-AA ↔ α-AA                   methylation       1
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
| pos 4: L-Leu→D-MeLeu (= 2) plus pos 5: L-Leu→D-Leu (= 1)           | 2 + 1          |   3   |
| pos 1: L-Pro→D-MeLeu (= 3) plus pos 4: L-Leu→D-Leu (= 1)           | 3 + 1          |   4   |
| Three single D/L flips at three different positions                | 1 + 1 + 1      |   3   |

---

## Departures from the existing `<source>_pairs.pkl` pipeline

The legacy `compute_<source>_pairs.py` scripts also classify pairs but
use a slightly different scoring convention at one place:
**cross-backbone swaps where both stereo and methyl axes "vanish" on
the peptoid side count as 3 events** (D/L + methyl + residue all in
one position). Our rule scores these as 2 (family swap + side-chain
change), because the peptoid simply does not have stereo or methyl
axes — there is nothing to "flip" — so they don't get individual +1's.

Concretely, only `Me-dL ↔ Bn_Gly`-style pairs are affected
(Townsend's `n=3` category, ~1.7K pairs). For every other pair the
two pipelines agree on the count.

This is a deliberate choice consistent with the "1 event per
chemically meaningful axis change" principle. It is not a bug.

---

## Open items

The following are not yet locked down and should be confirmed before
the metric is used at scale:

- **β-AA stereo handling.** `bHph` carries no D/L tag in the data, so
  for now β-AA stereo is treated as "axis absent." If a β-AA with
  varying stereo enters the dataset later, revisit.
- **Distance threshold for pair-graph edges.** Tentative default
  `dis ≤ 3` (captures every single-position triple change and small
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
  `|ΔPAMPA|` — if not, the dist=1 lumping mis-balances the training
  pool and confuses the model about what "1 unit of distance" means
  in PAMPA terms.

  Kelly-only check (the only dist=1 categories present in Kelly are
  D/L flip and methylation; no residue sub / peptoid by library design):

  | type   |   n   | mean \|ΔPAMPA\| | std    | median |
  | ------ | ----: | --------------: | -----: | -----: |
  | methyl | 1,099 |          0.2345 | 0.1992 |   0.18 |
  | stereo | 2,208 |          0.1786 | 0.1717 |   0.13 |

  Welch t-test: Δmean = +0.056, p = 3 × 10⁻¹⁵. Statistically
  distinguishable (huge n inflates significance), but the practical
  effect is modest — Δmean ≈ 0.3 within-type SD, and methylation is
  only ~31 % larger in mean than D/L flip. Lumping at dist=1 is fine
  for Kelly.

  **Decision rule (the "2× rule") — heuristic trigger, not automatic
  action.** If one type's mean `|ΔPAMPA|` is ≥ 2× another type's at
  the same nominal distance, **flag for review**. The decision to
  escalate the larger-effect type's distance by +1 (e.g. methylation
  becomes dist=2 instead of dist=1) is taken only after presenting
  the per-type statistics (n, mean, std, median, quartiles, t-test)
  and getting explicit confirmation. Below 2×, treat the types as
  interchangeable at the same distance and rely on type-balancing in
  batch sampling instead.

  Kelly check: methyl/stereo ratio = 0.2345 / 0.1786 = **1.31** —
  below 2×, no flag raised.

  **TODO when extending to other sources** (Townsend, Furukawa, Wang,
  Naylor): re-run the same analysis with the additional dist=1
  categories that appear there, and apply the 2× rule:

  - residue substitution (α-AA, e.g. Leu ↔ Ala) — present in all four
    non-Kelly sources
  - peptoid N-substituent swap (e.g. Bn_Gly ↔ Pr_Gly) — Townsend,
    Furukawa
  - α↔peptoid isomeric swap (same side chain, e.g. L-Phe ↔ Bn_Gly) —
    Townsend, Furukawa where both partners exist
  - α↔β isomeric swap (e.g. L-Phe ↔ bHph) — Townsend
  - non-isomeric cross-backbone (different side chain) — Townsend,
    Furukawa

  Same logic applies to dist=2 and dist=3 categories: if a particular
  multi-axis combination produces a mean `|ΔPAMPA|` ≥ 2× the others
  in its distance bucket, bump it up one level.

---

## See also

- [`mmp-architecture-and-sampling-design.md`](mmp-architecture-and-sampling-design.md)
  — siamese-F architecture, graph-as-sampler design, why pair training.
- [`../data-analysis/matched-molecular-pair-data-summary.md`](../data-analysis/matched-molecular-pair-data-summary.md)
  — cross-source MMP data summary; the legacy 7-category counts.
- [`../data-analysis/kelly-summary.md`](../data-analysis/kelly-summary.md),
  [`townsend-summary.md`](../data-analysis/townsend-summary.md),
  [`furukawa-summary.md`](../data-analysis/furukawa-summary.md),
  [`wang-summary.md`](../data-analysis/wang-summary.md),
  [`naylor-summary.md`](../data-analysis/naylor-summary.md)
  — per-source residue vocabularies and pair-set details.
