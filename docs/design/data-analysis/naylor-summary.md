# Naylor 2018 — dataset summary and pair enumeration

A unified reference for the Naylor subset of CycPeptMPDB and the pair set
we have built from it.

## Source

- Paper: Naylor et al. 2018 (Lokey lab) — cyclic-hexapeptide PAMPA
  optimisation series.
- In CycPeptMPDB: rows where `Source == "2018_Naylor"`. **54 peptides total.**
- Lokey-lab PAMPA protocol — comparable to Wang/Furukawa/Townsend/Kelly.

## What the dataset contains

All 54 peptides are **length-6 head-to-tail amide cyclic peptides**
(HELM connectivity `1:R1-6:R2`). No length variation. No lariats. No
depsipeptide bonds.

Mean PAMPA ~ -5.71 (range [-7.9, -4.9]); roughly 1.0% of CycPeptMPDB.

## Two scaffold families

Naylor names start with `1NMe3` or `1NMe3perNH`, identifying two scaffold
families that share the same backbone topology but differ in the
**N-methylation pattern** at the constant positions:

| family       | rows | example sequence              | character                                                                                 |
| ------------ | ---: | ----------------------------- | ----------------------------------------------------------------------------------------- |
| `1NMe3`      |   30 | `[L, Me_dL, meL, L, dP, meF]` | heavily N-methylated; pos 2 always `Me_d<X>`, pos 3 always N-methyl, pos 6 always `me<X>` |
| `1NMe3perNH` |   24 | `[L, dL, L, L, dP, Y]`        | most amide N–H preserved; pos 2 always `d<X>`, pos 3 unmethylated, pos 6 unmethylated     |

Position 1 is almost always `L` (one exception: `1NMe3-1Ala6F` carries `A`).
Position 5 is always `dP`. Cross-family pairs are *not* Hamming-1 — the two
families differ at four positions simultaneously by methylation state, so
they never produce a 1-residue-modification pair.

## Names are structured but redundant

Names like `1NMe3-2P6F(73)` parse as scaffold (`1NMe3`) + per-position
modifications (`2P6F` = Pro at position 2, Phe at position 6) + compound id
(`73`). The same residue-level information is available in the `Sequence`
column, so pair discovery uses `Sequence` directly without name parsing.

## Monomer vocabulary

Standard amino acids (`L`, `A`, `F`, `Y`, plus `P` only at pos 5) and three
non-standard residues:

| code  | residue             | notes                         |
| ----- | ------------------- | ----------------------------- |
| `Cha` | cyclohexyl-alanine  | bulky aliphatic side chain    |
| `Abu` | alpha-aminobutyric acid | smaller than Leu, no beta-branch |
| `Nva` | norvaline           | linear C5 side chain          |

All also appear in their D, N-methyl, and N-methyl-D forms (`dCha`, `meCha`,
`Me_Cha`, `dAbu`, `Me_dAbu`, `dNva`, `Me_dNva`, etc.). The Wang
`decode_monomer` rules handle them without modification.

## Pair enumeration

Script: `scripts/data_analysis/compute_naylor_pairs.py`. Method:

1. Hamming-1 screen on the residue list (`Sequence` column).
2. HELM verification per pair: paired peptides must share an identical
   HELM connectivity block. (`Sequence`/`HELM` per-row agreement is
   pre-checked once for all 54 rows.)
3. Bin into the 7 categories
   (`{D/L flip, methylation, residue substitution}` in which of the three
   independent properties changed).

No `|pampa_diff|` filter is applied during enumeration; consumer code
applies one with `df[df.pampa_diff.abs() >= ...]` if needed.

| `n_changes` | category                           |   count |
| ----------: | ---------------------------------- | ------: |
|           1 | residue substitution               |      99 |
|           2 | methylation + residue substitution |       5 |
|             | **all other categories**           |       0 |
|             | **total**                          | **104** |

**Naylor is essentially a residue-substitution library.** Each scaffold
family fixes the D/L state and N-methyl state at every position by design,
so within-family variation is residue identity only. No `D/L flip` and no
`methylation` (alone) pairs occur — all 104 pairs are residue
substitutions, with 5 additionally adopting a methyl change at the same
position.

## Files

| file                                                             | content                                                                                                                                           |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/data_analysis/compute_naylor_pairs.py`                                | Sequence-based enumeration with per-pair HELM verification                                                                                        |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/naylor_pairs.pkl`         | 104 Naylor pairs (no PAMPA filter)                                                                                                                |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/naylor_pairs.log`         | per-category, per-position, per-cotest counts                                                                                                     |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/stereo_diff_matrices.pkl` | within-source stereo-flip pairs across all sources — Naylor contributes zero single-source clusters and only mixed Wang+Naylor cluster membership |

## Position breakdown

| position | residue substitution | methylation + residue substitution | total |
| -------: | -------------------: | ---------------------------------: | ----: |
|        1 |                    2 |                                  0 |     2 |
|        2 |                   44 |                                  3 |    47 |
|        3 |                   20 |                                  0 |    20 |
|        4 |                    6 |                                  0 |     6 |
|        5 |                    0 |                                  2 |     2 |
|        6 |                   27 |                                  0 |    27 |

Position 5 (always `dP`) and position 1 (almost always `L`) carry
essentially no design variation. Modifications concentrate at positions 2,
6, 3, and 4.

## Out of scope

- Cross-source pairs (Naylor <-> Wang / Furukawa / Townsend / Kelly).
- Multi-residue modifications (Hamming >= 2).
- Cross-family pairs (`1NMe3` <-> `1NMe3perNH`) — these differ at four
  positions simultaneously by methylation pattern and never qualify as
  Hamming-1.
