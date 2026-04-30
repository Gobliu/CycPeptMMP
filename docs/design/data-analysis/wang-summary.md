# Wang 2015 — dataset summary and pair enumeration

A unified reference for the Wang subset of CycPeptMPDB and the pair set we
have built from it.

## Source

- Paper: Wang et al. 2015 (Lokey lab) — early cyclic-hexapeptide PAMPA series.
- In CycPeptMPDB: rows where `Source == "2015_Wang"`. **62 peptides total.**
- Lokey-lab PAMPA protocol — values directly comparable to Townsend/Naylor/
  Furukawa/Kelly.

## What the dataset contains

All 62 Wang peptides are **length-6 head-to-tail amide cyclic peptides**
(HELM connectivity `1:R1-6:R2`). No lariats, no depsipeptide bonds, no
length variation.

Mean PAMPA = -7.14 (range [-10.0, -5.4]); roughly 1.2% of CycPeptMPDB.

## Names contain no information

`Original_Name_in_Source_Literature` is `Compound.1`..`Compound.62` — pure
sequential numbering. Pair discovery instead uses the residue list parsed
from HELM into the `Sequence` column of `CycPeptMPDB-4D.csv`.

Wang's HELM monomer-code conventions:

| code form          | meaning                           | examples                             |
| ------------------ | --------------------------------- | ------------------------------------ |
| bare `<X>`         | L-X (or non-standard residue X)   | `L`, `T`, `F`, `Ala(indol-2-yl)`     |
| `d<X>` (capital X) | D-X                               | `dL`, `dP`, `dF`, `dAla(indol-2-yl)` |
| `me<X>`            | N-methyl-L-X                      | `meL`, `meT`, `meY`                  |
| `Me_<X>`           | N-methyl-L-X (multi-letter codes) | `Me_Ala(indol-2-yl)`                 |
| `Me_d<X>`          | N-methyl-D-X                      | `Me_dL`, `Me_dA`                     |
| `Sar`              | sarcosine = N-methyl-Gly          | (special case)                       |

Residue alphabet observed in Wang: standard amino acids
(L/A/F/P/V/I/R/K/N/T/Y/G), their D forms, N-methyl variants,
and one non-standard residue `Ala(indol-2-yl)` (beta-substituted alanine
carrying an indole side chain).

## Pair enumeration

Script: `scripts/data_analysis/compute_wang_pairs.py`.
Method: Hamming-1 on the residue list, categorised by which of the three
independent properties at the differing position changed: D/L
stereochemistry, N-methylation, residue identity. Up to all three can
change at the same position, so there are **7 categories** in total.

No `|pampa_diff|` filter is applied during enumeration; all Hamming-1
pairs are kept. Consumer code can apply a threshold at use time with
`df[df.pampa_diff.abs() >= ...]`.

| `n_changes` | category                                      |  count |
| ----------: | --------------------------------------------- | -----: |
|           1 | D/L flip                                      |      4 |
|           1 | methylation                                   |     20 |
|           1 | residue substitution                          |     10 |
|           2 | D/L flip + methylation                        |      0 |
|           2 | D/L flip + residue substitution               |      1 |
|           2 | methylation + residue substitution            |      2 |
|           3 | D/L flip + methylation + residue substitution |      0 |
|             | **total**                                     | **37** |

So 34 of the 37 pairs are clean 1-step modifications and 3 are 2-step
(simultaneous residue swap plus another change). No 3-step pairs occur in
Wang.

Examples (one per non-empty category):

- **D/L flip** — `Compound.46` vs `Compound.42`, position 4: `meL` <-> `Me_dL` (same Leu, both N-methyl, D-stereo flips)
- **methylation** — `Compound.62` vs `Compound.61`, position 2: `meT` <-> `T`
- **residue substitution** — `Compound.36` vs `Compound.35`, position 5: `L` <-> `P`
- **D/L flip + residue substitution** — `Compound.48` vs `Compound.47`, position 2: `Me_dL` <-> `Sar` (Leu->Gly, with `is_D` flag toggled — note Gly is achiral so the D/L flip is bookkeeping rather than physical chirality)
- **methylation + residue substitution** — `Compound.43` vs `Compound.42`, position 5: `meL` <-> `P` (Leu->Pro and methyl removed)

All 6 residue positions appear in some pair; modification placement is
not concentrated at a single position.

## Files

| file                                                             | content                                                                                                   |
| ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `scripts/data_analysis/compute_wang_pairs.py`                                  | builds the Wang pair file from the `Sequence` column                                                      |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/wang_pairs.pkl`           | 37 Wang pairs (no PAMPA filter)                                                                           |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/wang_pairs.log`           | per-category and per-position counts                                                                      |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/stereo_diff_matrices.pkl` | stereo-flip pair set across all sources, including 3 within-Wang and a few mixed Wang+Naylor stereo pairs |

The 4 "D/L flip only" Wang rows in `wang_pairs.pkl` overlap with the
within-Wang stereo-flip pairs in `stereo_diff_matrices.pkl`. Kept here so
the file is self-contained for the 1-residue-modification analysis.

## What is and is not in scope

In scope (this file enumerates them):
- Within-Wang Hamming-1 modification pairs, all four categories above.

Out of scope (not enumerated here):
- Cross-source pairs (Wang <-> Naylor / Furukawa / Townsend / Kelly) — would
  require resolving HELM monomer-code differences across sources and
  filtering by matching connectivity.
- Multi-residue modifications (Hamming >= 2).
- Non-Hamming-1 changes (e.g., insertions/deletions). Wang's hexapeptide
  length is fixed, so this case does not arise.
