# Furukawa 2016 — dataset summary and pair enumeration

A unified reference for the Furukawa subset of CycPeptMPDB and the pair set
we have built from it.

## Source

- Paper: Furukawa et al. 2016 (Lokey lab) — "Passive membrane permeability
  in cyclic peptomer scaffolds is robust to extensive variation in side
  chain functionality and backbone geometry."
- SI: `papers/Furukawa_2016_si.pdf` (Schemes S1, S2 on page S4 give the
  split-pool synthesis layout for Library 1 and Library 2).
- In CycPeptMPDB: rows where `Source == "2016_Furukawa"`. **688 peptides
  total.** All length 6, all head-to-tail amide cyclic
  (HELM connectivity `1:R1-6:R2`).

Lokey-lab PAMPA protocol — values directly comparable to
Wang/Naylor/Townsend/Kelly.

## Library structure (matches SI Schemes S1, S2)

The hexameric scaffold has fixed positions and variable positions. Position
4 is `Nle` and position 3 (Library 1) or Library-2-determined Leu^3.

| HELM pos | role       | Library 1             | Library 2                  |
| -------- | ---------- | --------------------- | -------------------------- |
| 1        | R¹ peptide | L, A, F, Nal (all L)  | A, dA, F, dF               |
| 2        | R^2 peptoid | 10 peptoids (A11–A20) | 3 peptoids (A12, A14, A15) |
| 3        | Leu^3       | meL (fixed)           | L, dL, meL, Me_dL          |
| 4        | Nle⁴       | Nle (fixed)           | Nle (fixed)                |
| 5        | Pro⁵       | dP (fixed)            | P, dP                      |
| 6        | R⁶ peptoid | 10 peptoids (A01–A10) | 3 peptoids (A01, A04, A08) |

**Library 1** (400 rows, 10 sub-libraries 1.1–1.10): the sub-library is
defined by R⁶ (1.1 = A01, 1.2 = A02, …, 1.10 = A10). Within each
sub-library: 10 R^2 x 4 R¹ = 40 compounds, numbered 01–40.

**Library 2** (288 rows, 8 sub-libraries 2.1–2.8): the sub-library encodes
three stereo choices simultaneously — Leu^3 stereo (L vs D), R¹ stereo
(L vs D for Ala/Phe), Pro⁵ stereo (L vs D). Within each sub-library:
3 R^2 x 2 (R¹ residue) x 2 (Leu^3 X = Me/H) x 3 R⁶ = 36 compounds.

400 + 288 = **688**, exactly the CycPeptMPDB Furukawa row count.

## Names are structured (`<sublib>.<cpd>[H|Me]`)

Library 1 names: `<sublib>.<cpd>` (e.g. `1.10-40`).
Library 2 names: `<sublib>.<cpd><H|Me>` (e.g. `2.2-02H`, `2.2-02Me`). The
trailing `H` / `Me` toggles the Leu^3 N-methylation state.

**Caveat — the compound number in Library 2 does NOT pair H and Me forms
by construction.** `2.2-02H` and `2.2-02Me` look like a clean methyl flip,
but their actual Sequence shows the residues at position 2 (and sometimes
positions 1 or 6) also differ:

```
2.2-02Me: [A,  cHexCH2_Gly, meL, Nle, dP, Et_Gly]
2.2-02H:  [A,  pentyl_Gly,  L,   Nle, dP, Et_Gly]   <- positions 2 AND 3 differ
```

Across 143 (sublib, cpd) groups in Library 2 with both H and Me present,
only 126 (88%) differ exclusively at position 3; the rest differ at
multiple positions, and 2 compound numbers (`2.2-01`, `2.2-19`) have only
one suffix variant present. So the H and Me halves of Library 2 are
**independently numbered**, not paired.

This script ignores the name pattern and pairs by Hamming-1 on the
residue list (`Sequence` column). Misleading-name pairs that aren't
actually Hamming-1 are filtered out automatically.

## Monomer vocabulary

Peptide residues at position 1 (and position 3 in Library 2): `L`, `A`,
`F`, `Nal`, `dF`, `dA`, plus the standard L/D/N-methyl forms of Leu at
position 3.

Peptoid residues at positions 2 and 6 are N-substituted glycines, written
either as `<group>_Gly` (e.g. `Bn_Gly`, `Et_Gly`, `iBu_Gly`, `Pr_Gly`,
`pentyl_Gly`, `cHexCH2_Gly`, `PhPr_Gly`, `MeOEt_Gly`, `Bn(4-Cl)_Gly`,
`3-pyridylethyl_Gly`) or as opaque CycPeptMPDB internal IDs `Mono1`,
`Mono34`, `Mono38`, `Mono39`, `Mono40`, `Mono41`, `Mono42`, `Mono43`,
`Mono44`, `Mono45`. These map onto the SI Scheme codes A01–A20.

Peptoids decode (via `decode_monomer`) as `(code, False, False)` — pure
residue identity, no D/L (peptoid alpha-carbon is achiral here), no methyl.
Peptoid changes therefore register as `residue substitution`.

## Pair enumeration

Script: `scripts/data_analysis/compute_furukawa_pairs.py`. Method:

1. Parse names into `library` and `sublib`; parse `Sequence` and `HELM`
   independently and confirm per-row monomer agreement.
2. Hamming-1 screen on the residue list (across both libraries).
3. HELM verification per pair: paired peptides must share an identical
   HELM connectivity block.
4. Bin into the 7 categories
   (`{D/L flip, methylation, residue substitution}` in which of the three
   independent properties changed).

No `|pampa_diff|` filter is applied during enumeration; consumer code
applies one with `df[df.pampa_diff.abs() >= ...]` if needed.

| `n_changes` | category                                      |     count |
| ----------: | --------------------------------------------- | --------: |
|           1 | D/L flip                                      |       486 |
|           1 | methylation                                   |       162 |
|           1 | residue substitution                          |     5,298 |
|           2 | D/L flip + methylation                        |       162 |
|           2 | D/L flip + residue substitution               |       198 |
|           2 | methylation + residue substitution            |         0 |
|           3 | D/L flip + methylation + residue substitution |         0 |
|             | **total**                                     | **6,306** |

Furukawa is dominated by **residue substitution** at the peptoid positions
2 and 6. Methylation pairs occur exclusively at position 3 (Library 2
only), as designed.

By library pair:

| library_i | library_j | pairs |
| --------- | --------- | ----: |
| Library 1 | Library 1 | 4,200 |
| Library 2 | Library 2 | 1,584 |
| Library 2 | Library 1 |   522 |

The 522 cross-library pairs exist because the two libraries share three
peptoid codes at position 2 (`Mono38`, `cHexCH2_Gly`, `pentyl_Gly`),
three at position 6 (`Mono1`, `Mono34`, `Et_Gly`), the residues `A`/`F`
at position 1, the methylated state `meL` at position 3, and `dP` at
position 5 — so a Library 1 row whose 6 monomers all sit in this shared
intersection can be Hamming-1 to a Library 2 row.

## Position breakdown

| category                        | pos 1 | pos 2 | pos 3 | pos 5 | pos 6 |
| ------------------------------- | ----: | ----: | ----: | ----: | ----: |
| D/L flip                        |   162 |     0 |   162 |   162 |     0 |
| methylation                     |     0 |     0 |   162 |     0 |     0 |
| residue substitution            |   798 | 2,250 |     0 |     0 | 2,250 |
| D/L flip + methylation          |     0 |     0 |   162 |     0 |     0 |
| D/L flip + residue substitution |   198 |     0 |     0 |     0 |     0 |

Position 4 (`Nle`) never changes.

## Files

| file                                                             | content                                                                                                                                    |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `scripts/data_analysis/compute_furukawa_pairs.py`                              | Sequence-based enumeration with per-pair HELM verification                                                                                 |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/furukawa_pairs.pkl`       | 6,306 Furukawa pairs (no PAMPA filter)                                                                                                     |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/furukawa_pairs.log`       | per-category, per-position, per-library, per-cotest counts                                                                                 |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/stereo_diff_matrices.pkl` | within-source stereo-flip pairs across all sources via RDKit topology clustering — independent cross-check for D/L-flip pairs in this file |

The 1-step `D/L flip` Furukawa pairs in `furukawa_pairs.pkl` overlap with
the within-Furukawa stereo-flip pairs in `stereo_diff_matrices.pkl`. Kept
here so the file is self-contained for the 1-residue-modification
analysis.

## Out of scope

- Cross-source pairs (Furukawa <-> Wang / Naylor / Townsend / Kelly).
- Multi-residue modifications (Hamming >= 2).
- Length variation (none — all 688 are length 6).
