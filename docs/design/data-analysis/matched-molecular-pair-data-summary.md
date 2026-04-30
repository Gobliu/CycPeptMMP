# Matched-molecular-pair data — cross-source summary

Aggregate view of the matched-molecular-pair (MMP) sets we have built
from the five CycPeptMPDB-4D source subsets. This doc rolls up what is
spelled out per source in
[`kelly-summary.md`](kelly-summary.md),
[`wang-summary.md`](wang-summary.md),
[`naylor-summary.md`](naylor-summary.md),
[`furukawa-summary.md`](furukawa-summary.md),
[`townsend-summary.md`](townsend-summary.md).

Pair training (loss, gradient, validation metrics, future dataloader)
is a separate concern — see
[`../matched-molecular-pair-design.md`](../matched-molecular-pair-design.md).

## Scope

In scope (this file):

- Within-source Hamming-1 pairs only.
- Counts and category breakdown across all 5 sources, for the canonical
  pair files `<source>_pairs.pkl`.
- Pointers to adjacent analyses (random-pair baseline, D/L flip sign
  effect, RDKit-topology cross-check).

Out of scope (covered elsewhere or not yet built):

- Cross-source pairs (Kelly ↔ Wang, etc.) — would need cross-source
  HELM monomer reconciliation.
- Hamming ≥ 2 modifications — every pair file is Hamming-1 by design.
- Cross-length pairs in Townsend (hex ↔ hep) — distinct HELM
  connectivity makes the comparison undefined.
- Per-position / per-monomer drill-down — see the per-source docs.

## Pair-construction recipe

All five `<source>_pairs.pkl` files are produced by
`scripts/compute_<source>_pairs.py` with the same recipe:

1. Parse `Sequence` and `HELM` independently per row; confirm per-row
   monomer agreement.
2. Hamming-1 screen on the residue list (`Sequence` column of
   `CycPeptMPDB-4D.csv`).
3. HELM verification per pair: paired peptides must share an identical
   HELM connectivity block (rejects cross-library pairs whose lariat /
   length connectivity differs).
4. Categorise by which of three independent properties differ at the
   single differing position: **D/L stereo**, **N-methylation**,
   **residue identity**. Combining with `n_changes ∈ {1, 2, 3}` gives
   a 7-category taxonomy.

No `|pampa_diff|` filter is applied at enumeration time; consumers
filter at use time with `df[df.pampa_diff.abs() >= ...]`.

### The 7-category taxonomy

| `n_changes` | category                                      | meaning                                     |
| ----------: | --------------------------------------------- | ------------------------------------------- |
|           1 | D/L flip                                      | stereo flip only                            |
|           1 | methylation                                   | add/remove backbone N-methyl                |
|           1 | residue substitution                          | swap residue identity                       |
|           2 | D/L flip + methylation                        | stereo + methyl change at the same position |
|           2 | D/L flip + residue substitution               | stereo + residue swap at the same position  |
|           2 | methylation + residue substitution            | methyl + residue swap at the same position  |
|           3 | D/L flip + methylation + residue substitution | all three change at the same position       |

Peptoid residues (N-substituted glycines) decode as
`(code, False, False)` — peptoid α-carbon is achiral, so peptoid changes
register as **residue substitution**, never as D/L flip or methylation.

## Source × category pair counts

Headline table. Numbers are exact `len(df)` reads of the canonical
`<source>_pairs.pkl` files (no PAMPA filter).

| source    |     n_pep |   n=1 D/L |    n=1 Me |   n=1 sub | n=2 DL+Me | n=2 DL+sub | n=2 Me+sub |   n=3 all |      total |
| --------- | --------: | --------: | --------: | --------: | --------: | ---------: | ---------: | --------: | ---------: |
| Kelly     |     1,396 |     2,208 |     1,099 |         0 |       981 |          0 |          0 |         0 |      4,288 |
| Wang      |        62 |         4 |        20 |        10 |         0 |          1 |          2 |         0 |         37 |
| Naylor    |        54 |         0 |         0 |        99 |         0 |          0 |          5 |         0 |        104 |
| Furukawa  |       688 |       486 |       162 |     5,298 |       162 |        198 |          0 |         0 |      6,306 |
| Townsend  |     2,960 |     4,570 |     2,967 |     2,381 |     2,893 |      1,821 |      1,784 |     1,775 |     18,191 |
| **total** | **5,160** | **7,268** | **4,248** | **7,788** | **4,036** |  **2,020** |  **1,791** | **1,775** | **28,926** |

Three-property pairs (`n=3`) only exist in Townsend, because Townsend
is the only source whose vocabulary co-locates peptoid residues
(`Bn_Gly`) with positions that can also carry methylated D-residues
(`Me_dL`) — the swap `Me_dL ↔ Bn_Gly` flips D/L, removes the methyl,
and changes the underlying residue in one Hamming-1 step.

### What dictates each source's category pattern

- **Kelly** is residue-locked (Leu/Ala at every variable position by
  design) → only D/L flip and methylation appear. Cross-library pairs
  exist only between L2 and L3 (the only library pair that shares HELM
  connectivity), and those are pure methylation flips at scaffold
  position 3 (`D-MeLeu³ ↔ D-Leu³`).
- **Wang** has full residue/stereo/methyl freedom but only 62 peptides
  → broad category coverage, tiny counts. No methylation+residue and no
  3-property pairs occur in this small sample.
- **Naylor** fixes D/L state and N-methyl state at every position
  by design → the only residual Hamming-1 axis is residue identity.
  The 5 `methylation + residue substitution` pairs are Naylor's
  N-methyl boundary cases — same scaffold family, residue swap that
  also changes methyl state at the destination.
- **Furukawa** has fixed methyl state at most positions; methylation
  variation is confined to position 3 (Library 2 only) → no
  `methylation + residue substitution` pairs.
- **Townsend** is the only source with peptoid residues co-located
  with stereo-and-methyl positions, so all 7 categories are populated.

### Townsend hex / hep split

Townsend is the only multi-length source. Cross-length pairs are
impossible by HELM connectivity construction (`1:R1-6:R2` vs
`1:R1-7:R2`).

| `n_changes` | category                                      |       hex |        hep |      total |
| ----------: | --------------------------------------------- | --------: | ---------: | ---------: |
|           1 | D/L flip                                      |     1,543 |      3,027 |      4,570 |
|           1 | methylation                                   |     1,154 |      1,813 |      2,967 |
|           1 | residue substitution                          |       901 |      1,480 |      2,381 |
|           2 | D/L flip + methylation                        |     1,123 |      1,770 |      2,893 |
|           2 | D/L flip + residue substitution               |       708 |      1,113 |      1,821 |
|           2 | methylation + residue substitution            |       627 |      1,157 |      1,784 |
|           3 | D/L flip + methylation + residue substitution |       623 |      1,152 |      1,775 |
|             | **total**                                     | **6,679** | **11,512** | **18,191** |

Townsend alone supplies 63 % of the project's total pair budget
(18,191 / 28,926).

## Pair density

Pairs per `C(n_pep, 2)` peptide pair — how exhaustively each source's
peptide grid has been mined for Hamming-1 neighbours. Higher density
means a smaller library more fully cross-modified.

| source   | pairs / C(n_pep, 2) | n=1 / C(n_pep, 2) |
| -------- | ------------------: | ----------------: |
| Kelly    |              0.44 % |            0.34 % |
| Wang     |              1.96 % |            1.80 % |
| Naylor   |              7.27 % |            6.92 % |
| Furukawa |              2.67 % |            2.52 % |
| Townsend |              0.42 % |            0.23 % |

Naylor is densest because its scaffold is essentially a small
fully-enumerated residue-substitution lattice. Townsend is the
sparsest by total fraction because cross-length pairs are excluded by
HELM connectivity (within-length densities are 1.23 % for hex and
0.63 % for hep). The 5,160-peptide grand total has no single density
number — pairs are within-source only, so the natural denominator is
per-source.

## Pair budget held out for evaluation

A pair is **cotest** in stratified split `k` (`k ∈ 0..9`) when both
endpoints are in that split's test set. `cotest_any` is `True` if the
pair is cotest in at least one of the 10 splits. These are the pairs
usable for held-out ranking / pair-direction metrics where neither
endpoint was seen during training.

| source    | total pairs | cotest_any | cotest_any % |
| --------- | ----------: | ---------: | -----------: |
| Kelly     |       4,288 |        414 |        9.7 % |
| Wang      |          37 |          3 |        8.1 % |
| Naylor    |         104 |          8 |        7.7 % |
| Furukawa  |       6,306 |        554 |        8.8 % |
| Townsend  |      18,191 |      1,779 |        9.8 % |
| **total** |  **28,926** |  **2,758** |    **9.5 %** |

The 9–10 % rate matches the C(0.1, 2) ≈ 1 % per-split expectation
multiplied across the 10 splits (any-of-10 union ≈ 9.6 %).

The `cotest_splits` column on each row lists the actual split indices
where the pair is cotest, for finer-grained slicing.

## PAMPA Δ statistics

Detail in
[`../../experiments/random-pair-pampa-diff.md`](../../experiments/random-pair-pampa-diff.md).
Headline numbers (PAMPA clipped to `[-8, -4]`, n_changes == 1):

| source   | random-pair \|Δ\| mean | one-step \|Δ\| mean | one-step / random |
| -------- | ---------------------: | ------------------: | ----------------: |
| Wang     |                   1.03 |                0.45 |              0.44 |
| Naylor   |                   0.86 |                0.49 |              0.58 |
| Furukawa |                   1.04 |                0.80 |              0.77 |
| Kelly    |                   0.74 |                0.39 |              0.53 |
| Townsend |                   0.80 |                0.55 |              0.69 |

D/L-flip sign decomposition (positive / hard / negative categories at
τ = 0.3, across the 7,268 single-property D/L-flip pairs) is in
[`../../experiments/dl-flip-effect.md`](../../experiments/dl-flip-effect.md).
Aggregate: 24.2 % positive / 53.4 % hard / 22.4 % negative; mean
δ = +0.024.

## Independent cross-check via RDKit topology clustering

`stereo_diff_matrices.pkl` is a stereo-flip-pair set built by RDKit
topology clustering (`Chem.RemoveStereochemistry` + canonical SMILES) —
**independent** of the Sequence-Hamming pipeline that produces
`<source>_pairs.pkl`. The two pipelines should agree on 1-stereo-flip
pairs (same data, different mechanism); confirmed agreement on the
1,166 within-library variable-position Kelly flips, 486 Furukawa
flips, and the full 2,208 Kelly figure (incl. sub-library bit flips)
gives high confidence in both pipelines. Detail and per-source numbers
in [`stereo-flip-pairs.md`](stereo-flip-pairs.md).

Naylor contributes zero single-source clusters — by design, every
Naylor row has fixed stereo at every position. Wang and Naylor share
two mixed clusters (cluster ids 192 and 203), the only cross-source
multi-member topology clusters in the dataset.

## Files

| file                                                             | content                                                                    |
| ---------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_pairs.pkl`          | 4,288 Kelly pairs                                                          |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/wang_pairs.pkl`           | 37 Wang pairs                                                              |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/naylor_pairs.pkl`         | 104 Naylor pairs                                                           |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/furukawa_pairs.pkl`       | 6,306 Furukawa pairs                                                       |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/townsend_pairs.pkl`       | 18,191 Townsend pairs                                                      |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/stereo_diff_matrices.pkl` | RDKit-topology stereo-flip pair set, all sources — independent cross-check |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv`       | per-peptide table (5,160 rows, `PAMPA`, `PAMPA_norm`, `strat_split_0..9`)  |
| `scripts/compute_<source>_pairs.py`                              | builds `<source>_pairs.pkl` from `CycPeptMPDB-4D.csv`                      |
| `scripts/cluster_by_topology.py`                                 | builds topology clusters                                                   |
| `scripts/compute_stereo_diff_matrices.py`                        | builds `stereo_diff_matrices.pkl` from clusters                            |

All `<source>_pairs.pkl` files share a common column schema:
`id_i, id_j, name_i, name_j, position, monomer_i, monomer_j, category,
n_changes, pampa_i, pampa_j, pampa_diff, cotest_any, cotest_splits`,
with extras for sources that need them (`library_i/library_j` for
Kelly and Furukawa, `sublib_i/sublib_j` for Kelly/Furukawa/Townsend,
`length` for Townsend).

## See also

Per-source data summaries (scaffold, monomer vocabulary, position
breakdown, library structure):

- [`kelly-summary.md`](kelly-summary.md) — Kelly 2021, 1,396 peptides, 4 lariat libraries
- [`wang-summary.md`](wang-summary.md) — Wang 2015, 62 hexapeptides
- [`naylor-summary.md`](naylor-summary.md) — Naylor 2018, 54 hexapeptides
- [`furukawa-summary.md`](furukawa-summary.md) — Furukawa 2016, 688 peptomers
- [`townsend-summary.md`](townsend-summary.md) — Townsend 2020, 2,960 hex+hep peptomers

Adjacent analyses:

- [`stereo-flip-pairs.md`](stereo-flip-pairs.md) — RDKit topology cross-check
- [`kelly-name-decoding.md`](kelly-name-decoding.md) — Kelly compound-name encoding rules
- [`../../experiments/random-pair-pampa-diff.md`](../../experiments/random-pair-pampa-diff.md) — random-pair vs one-step Δ-PAMPA baselines
- [`../../experiments/dl-flip-effect.md`](../../experiments/dl-flip-effect.md) — D/L flip sign effect (positive/hard/negative)
- [`../matched-molecular-pair-design.md`](../matched-molecular-pair-design.md) — pair-loss design and gradient analysis
