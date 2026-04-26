# Townsend 2020 — dataset summary and pair enumeration

A unified reference for the Townsend subset of CycPeptMPDB and the pair
set we have built from it.

## Source

- Paper: Townsend et al. 2020 (Lokey lab) — *The passive permeability
  landscape around geometrically diverse hexa- and heptapeptide
  macrocycles*.
- SI: `papers/Townsend_2020_si.pdf` (Section 2.2 / Figure S1 give the
  split-pool synthesis layout for the hexamer and heptamer libraries;
  Section 5.2, Tables S4–S7 and Figures SI 5.2.1–5.2.3 contain the
  authors' own matched-pair analysis).
- In CycPeptMPDB: rows where `Source == "2020_Townsend"`. **2,960
  peptides** = 1,041 hexamers + 1,919 heptamers, the largest single
  source in CycPeptMPDB-4D (57 % of the 5,160 rows).

Lokey-lab PAMPA protocol — values directly comparable to
Wang/Naylor/Furukawa/Kelly.

## Library structure (matches SI Figure S1)

Both libraries are head-to-tail amide cyclic peptomers built on
L-phenylalanine 2-chlorotrityl resin. Synthesis goes from the C-terminal
F (resin) toward the N-terminus, and three positions are kept-separate
during synthesis (these define the sub-library), with the remaining
variable positions being split-and-pooled. Position labels below match
the SI tables (Y = kept-separate amine, X = pool, Pro = kept-separate
stereo, L-Phe = fixed).

**Hexamer library** (1,041 rows; 12 sub-libraries; 150 theoretical
compounds each = 5 × 6 × 5; HELM connectivity `1:R1-6:R2`):

| pos | label | role | options |
|---:|---|---|---|
| 1 | Y¹ | kept-separate amine | 6: A, dA, meA, Me_dA, bHph, Pr_Gly |
| 2 | X² | pool | 5: L, dL, meL, Me_dL, Bn_Gly |
| 3 | X³ | pool | 6: L, dL, meL, Me_dL, Bn_Gly, bHph |
| 4 | Pro⁴ | kept-separate stereo | 2: P, dP |
| 5 | X⁵ | pool | 5: L, dL, meL, Me_dL, Bn_Gly |
| 6 | L-Phe⁶ | fixed (resin) | F |

Sub-library = (Y¹ amine, Pro⁴ stereo) → 6 × 2 = 12.

**Heptamer library** (1,919 rows; 24 sub-libraries; 150 theoretical
compounds each = 5 × 6 × 5; HELM connectivity `1:R1-7:R2`):

| pos | label | role | options |
|---:|---|---|---|
| 1 | Pro¹ | kept-separate stereo | 2: P, dP |
| 2 | Y² | kept-separate amine | 6: A, dA, meA, Me_dA, bHph, Pr_Gly |
| 3 | X³ | pool | 5: L, dL, meL, Me_dL, Bn_Gly |
| 4 | X⁴ | pool | 6: L, dL, meL, Me_dL, Bn_Gly, bHph |
| 5 | Pro⁵ | kept-separate stereo | 2: P, dP |
| 6 | X⁶ | pool | 5: L, dL, meL, Me_dL, Bn_Gly |
| 7 | L-Phe⁷ | fixed (resin) | F |

Sub-library = (Pro¹ stereo, Y² amine, Pro⁵ stereo) → 2 × 6 × 2 = 24.
SI uses three- or four-letter codes (`DBD`, `DDAL`, `DDMAD`, …) of the
form `<Pro⁵><Y²-code><Pro¹>`; this script uses the canonical residue
strings directly (e.g. `hep/P/Me_dA/dP`).

After data attrition (~60 % retained for hex, 57 % for hep — Figure SI
3.3.1 in the paper), per-sub-library counts in our data range from 24
(`hep/P/dA/dP` = SI sub-library DDAL, low MS signal flagged in the SI)
to 107 (`hep/dP/meA/P`).

## Names are sequential, not structured

CSV `Original_Name_in_Source_Literature` values are `hexa_NNNN` and
`hepta_NNNN` (sequential IDs). Library identity comes from the residue
list length (6 vs 7); sub-library identity is recovered from the
residues at the kept-separate positions, not from the name.

## Monomer vocabulary

- L-amino acids (no prefix): `L`, `A`, `F`, `P`
- D-amino acids (`d` + capital): `dL`, `dA`, `dP`
- N-methyl L (`me` + capital): `meL`, `meA`
- N-methyl D (`Me_d` + capital): `Me_dL`, `Me_dA`
- β-homo-Phe: `bHph` (one residue identity, no D/L tag)
- N-substituted glycines (peptoids): `Bn_Gly` (benzyl), `Pr_Gly`
  (n-propyl). Decode as `(code, False, False)` — no D/L (peptoid α-C is
  achiral), no methyl. Peptoid changes therefore register as pure
  `residue substitution`.

`decode_monomer` in the script handles every Townsend monomer with no
extra cases beyond what Furukawa/Kelly already needed.

## Pair enumeration

Script: `scripts/compute_townsend_pairs.py`. Method (mirrors
`compute_furukawa_pairs.py`):

1. Parse `Sequence` and `HELM` independently and confirm per-row
   monomer agreement.
2. Verify HELM connectivity: every length-6 row carries `1:R1-6:R2`,
   every length-7 row carries `1:R1-7:R2`.
3. Hamming-1 screen on the residue list, **separately per length**
   (hex vs hep — different connectivity blocks make cross-length
   matches impossible by construction).
4. HELM verification per pair: paired peptides must share an identical
   HELM connectivity block.
5. Categorise via the 7-bucket taxonomy (`{D/L flip, methylation,
   residue substitution}` — which of the three independent properties
   changed at the differing position).
6. Filter by `|pampa_diff| ≥ 0.3`.

| `n_changes` | category | hex raw | hex kept | hep raw | hep kept |
|---:|---|---:|---:|---:|---:|
| 1 | D/L flip                                       | 1,253 | 699 | 3,317 | 1,487 |
| 1 | methylation                                    | 1,279 | 725 | 1,688 | 1,099 |
| 1 | residue substitution                           | 909 | 518 | 1,472 | 830 |
| 2 | D/L flip + methylation                         | 1,135 | 726 | 1,758 | 1,113 |
| 2 | D/L flip + residue substitution                | 730 | 404 | 1,091 | 624 |
| 2 | methylation + residue substitution             | 624 | 342 | 1,160 | 643 |
| 3 | D/L flip + methylation + residue substitution  | 749 | 298 | 1,026 | 595 |
| | **total**                                          | **6,679** | **3,712** | **11,512** | **6,391** |

Combined: **18,191 raw / 10,103 kept** — by far the largest pair set in
the project.

Three-property pairs (`D/L flip + methylation + residue substitution`)
appear in Townsend but not in Furukawa, because Townsend's vocabulary
includes peptoid residues (`Bn_Gly`) co-located with positions that
also carry methylated D-residues (e.g. `Me_dL`): the pair
`Me_dL ↔ Bn_Gly` flips D/L, removes the methyl, and changes the
underlying residue, all in one Hamming-1 step.

## Position breakdown (post-filter)

**Hex** — pos 4 (Pro⁴, only P/dP) admits stereo flips only; pos 6
(L-Phe⁶) is fixed and never changes:

| category | pos 1 | pos 2 | pos 3 | pos 4 | pos 5 |
|---|---:|---:|---:|---:|---:|
| D/L flip                                       | 127 | 139 | 109 | 207 | 117 |
| methylation                                    | 205 | 218 | 109 | 0   | 193 |
| residue substitution                           | 209 |  35 | 183 | 0   |  91 |
| D/L flip + methylation                         | 196 | 213 | 132 | 0   | 185 |
| D/L flip + residue substitution                | 153 |  29 | 132 | 0   |  90 |
| methylation + residue substitution             | 118 |  23 | 120 | 0   |  81 |
| D/L flip + methylation + residue substitution  |  94 |  21 | 110 | 0   |  73 |

**Hep** — pos 1 (Pro¹) and pos 5 (Pro⁵) each admit stereo flips only;
pos 7 (L-Phe⁷) is fixed:

| category | pos 1 | pos 2 | pos 3 | pos 4 | pos 5 | pos 6 |
|---|---:|---:|---:|---:|---:|---:|
| D/L flip                                       | 299 | 210 | 263 | 191 | 295 | 229 |
| methylation                                    | 0   | 265 | 285 | 200 | 0   | 349 |
| residue substitution                           | 0   | 336 |  72 | 299 | 0   | 123 |
| D/L flip + methylation                         | 0   | 256 | 296 | 219 | 0   | 342 |
| D/L flip + residue substitution                | 0   | 215 |  71 | 223 | 0   | 115 |
| methylation + residue substitution             | 0   | 194 |  84 | 246 | 0   | 119 |
| D/L flip + methylation + residue substitution  | 0   | 199 |  86 | 194 | 0   | 116 |

The position pattern is consistent with the library design: only the
"X"/"Y" amine positions can host residue identity or methylation
changes; the "Pro" positions and the fixed "L-Phe" position cannot.

## Cross-sublibrary structure

Hamming-1 forces a clean split between within- and cross-sub-library
pairs: a pair differing at a kept-separate position (hex pos 1, 4;
hep pos 1, 2, 5) is **always cross sub-library** (one of the
sub-library-defining components differs and the rest of the residues,
including the other kept-separate positions, are identical), while a
pair differing at a pool position is **always within sub-library**
(both kept-separate positions are identical by Hamming-1).

Post-filter (`|ΔPAMPA| ≥ 0.3`):

| length | within sub-library | cross sub-library | total |
|---|---:|---:|---:|
| hex | 2,403 | 1,309 | 3,712 |
| hep | 4,122 | 2,269 | 6,391 |
| **total** | **6,525** (65 %) | **3,578** (35 %) | 10,103 |

The script enumerates all Hamming-1 pairs without filtering by
sub-library, so both halves are present in `townsend_pairs.pkl`. To
slice: `cross_sublib = (df['sublib_i'] != df['sublib_j'])`.

## Files

| file | content |
|---|---|
| `scripts/compute_townsend_pairs.py` | Sequence-based enumeration with per-pair HELM verification, length-split, sub-library inference |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/townsend_pairs.pkl` | 10,103 Townsend pairs (after `\|ΔPAMPA\| ≥ 0.3`) |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/townsend_pairs.log` | per-category, per-position, per-length, per-sub-library counts |

## Comparison to Townsend's own matched-pair analysis (SI §5.2)

The SI's Tables S4 (hex stereoinversions), S5 (hep), S6 (hex other
substitutions), S7 (hep other) cover:

- L↔D stereoinversion at Ala, NMe-Ala, Leu, NMe-Leu, Pro
- Residue substitutions: Ala→bHph, Leu→bHph, Leu→Bn_Gly, NMe-Leu→Bn_Gly
- Methylation (buried in Table S6/S7 as `L/D-Leu to L/D-NMe-Leu`)

These map onto the 1-step categories of the 7-bucket taxonomy, with
the SI splitting them by residue identity rather than property.

The SI does **not** report multi-property pairs (the 2-step and 3-step
buckets). Our enumeration extends the SI by adding 4,034 multi-property
pairs (1,044 hex 2-step, 298 hex 3-step, 2,380 hep 2-step, 595 hep
3-step) on top of the 5,358 single-property pairs.

## Out of scope

- Cross-source pairs (Townsend ↔ Furukawa / Wang / Naylor / Kelly).
- Cross-length pairs (hex ↔ hep — distinct HELM connectivity, so
  Hamming-1 on the residue list is undefined across them).
- Multi-residue (Hamming ≥ 2) modifications.
