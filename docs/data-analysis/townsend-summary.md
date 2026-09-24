# Townsend 2020 — dataset summary and pair enumeration

A unified reference for the Townsend subset of CycPeptMPDB and the pair
set we have built from it.

## Source

- Paper: Townsend et al. 2020 (Lokey lab) — *The passive permeability
  landscape around geometrically diverse hexa- and heptapeptide
  macrocycles*.
- SI: `references/Townsend_2020_passive_si.pdf` (Section 2.2 / Figure S1 give the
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
chirality, L-Phe = fixed).

**Hexamer library** (1,041 rows; 12 sub-libraries; 150 theoretical
compounds each = 5 x 6 x 5; HELM connectivity `1:R1-6:R2`):

| pos | label | role | options |
|---:|---|---|---|
| 1 | Y¹ | kept-separate amine | 6: A, dA, meA, Me_dA, bHph, Pr_Gly |
| 2 | X^2 | pool | 5: L, dL, meL, Me_dL, Bn_Gly |
| 3 | X^3 | pool | 6: L, dL, meL, Me_dL, Bn_Gly, bHph |
| 4 | Pro⁴ | kept-separate chirality | 2: P, dP |
| 5 | X⁵ | pool | 5: L, dL, meL, Me_dL, Bn_Gly |
| 6 | L-Phe⁶ | fixed (resin) | F |

Sub-library = (Y¹ amine, Pro⁴ chirality) -> 6 x 2 = 12.

**Heptamer library** (1,919 rows; 24 sub-libraries; 150 theoretical
compounds each = 5 x 6 x 5; HELM connectivity `1:R1-7:R2`):

| pos | label | role | options |
|---:|---|---|---|
| 1 | Pro¹ | kept-separate chirality | 2: P, dP |
| 2 | Y^2 | kept-separate amine | 6: A, dA, meA, Me_dA, bHph, Pr_Gly |
| 3 | X^3 | pool | 5: L, dL, meL, Me_dL, Bn_Gly |
| 4 | X⁴ | pool | 6: L, dL, meL, Me_dL, Bn_Gly, bHph |
| 5 | Pro⁵ | kept-separate chirality | 2: P, dP |
| 6 | X⁶ | pool | 5: L, dL, meL, Me_dL, Bn_Gly |
| 7 | L-Phe⁷ | fixed (resin) | F |

Sub-library = (Pro¹ chirality, Y^2 amine, Pro⁵ chirality) -> 2 x 6 x 2 = 24.
SI uses three- or four-letter codes (`DBD`, `DDAL`, `DDMAD`, …) of the
form `<Pro⁵><Y^2-code><Pro¹>`; this script uses the canonical residue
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
- beta-homo-Phe: `bHph` (one residue identity, no D/L tag)
- N-substituted glycines (peptoids): `Bn_Gly` (benzyl), `Pr_Gly`
  (n-propyl). Decode as `(code, False, False)` — no D/L (peptoid alpha-C is
  achiral), no methyl. Peptoid changes therefore register as pure
  `residue substitution`.

`decode_monomer` in the script handles every Townsend monomer with no
extra cases beyond what Furukawa/Kelly already needed.

## Pair enumeration

Script: `scripts/data_analysis/compute_townsend_pairs.py`. Method (mirrors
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
5. Bin into the 7 categories (`{D/L flip, methylation,
   residue substitution}` — which of the three independent properties
   changed at the differing position).

No `|pampa_diff|` filter is applied during enumeration; consumer code
applies one with `df[df.pampa_diff.abs() >= ...]` if needed.

| `n_changes` | category | hex | hep |
|---:|---|---:|---:|
| 1 | D/L flip                                       | 1,543 | 3,027 |
| 1 | methylation                                    | 1,154 | 1,813 |
| 1 | residue substitution                           |   901 | 1,480 |
| 2 | D/L flip + methylation                         | 1,123 | 1,770 |
| 2 | D/L flip + residue substitution                |   708 | 1,113 |
| 2 | methylation + residue substitution             |   627 | 1,157 |
| 3 | D/L flip + methylation + residue substitution  |   623 | 1,152 |
| | **total**                                          | **6,679** | **11,512** |

Combined: **18,191 pairs** — by far the largest pair set in the project.

Three-property pairs (`D/L flip + methylation + residue substitution`)
appear in Townsend but not in Furukawa, because Townsend's vocabulary
includes peptoid residues (`Bn_Gly`) co-located with positions that
also carry methylated D-residues (e.g. `Me_dL`): the pair
`Me_dL <-> Bn_Gly` flips D/L, removes the methyl, and changes the
underlying residue, all in one Hamming-1 step.

## Position breakdown

**Hex** — pos 4 (Pro⁴, only P/dP) admits D/L flips only; pos 6
(L-Phe⁶) is fixed and never changes:

| category | pos 1 | pos 2 | pos 3 | pos 4 | pos 5 |
|---|---:|---:|---:|---:|---:|
| D/L flip                                       | 282 | 348 | 235 | 392 | 286 |
| methylation                                    | 289 | 355 | 235 |   0 | 275 |
| residue substitution                           | 333 |  52 | 383 |   0 | 133 |
| D/L flip + methylation                         | 280 | 334 | 228 |   0 | 281 |
| D/L flip + residue substitution                | 242 |  54 | 258 |   0 | 154 |
| methylation + residue substitution             | 237 |  46 | 190 |   0 | 154 |
| D/L flip + methylation + residue substitution  | 240 |  53 | 176 |   0 | 154 |

**Hep** — pos 1 (Pro¹) and pos 5 (Pro⁵) each admit D/L flips only;
pos 7 (L-Phe⁷) is fixed:

| category | pos 1 | pos 2 | pos 3 | pos 4 | pos 5 | pos 6 |
|---|---:|---:|---:|---:|---:|---:|
| D/L flip                                       | 592 | 396 | 516 | 393 | 612 | 518 |
| methylation                                    |   0 | 384 | 530 | 390 |   0 | 509 |
| residue substitution                           |   0 | 543 | 150 | 589 |   0 | 198 |
| D/L flip + methylation                         |   0 | 381 | 515 | 378 |   0 | 496 |
| D/L flip + residue substitution                |   0 | 329 | 163 | 414 |   0 | 207 |
| methylation + residue substitution             |   0 | 395 | 139 | 395 |   0 | 228 |
| D/L flip + methylation + residue substitution  |   0 | 416 | 153 | 335 |   0 | 248 |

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

| length | within sub-library | cross sub-library | total |
|---|---:|---:|---:|
| hex | 4,384 | 2,295 | 6,679 |
| hep | 7,464 | 4,048 | 11,512 |
| **total** | **11,848** (65 %) | **6,343** (35 %) | 18,191 |

The script enumerates all Hamming-1 pairs without filtering by
sub-library, so both halves are present in `townsend_pairs.pkl`. To
slice: `cross_sublib = (df['sublib_i'] != df['sublib_j'])`.

## Pair graph (new rule, dis <= 3)

Built by `scripts/data_analysis/build_townsend_pair_graph.py` using the
residue-axis distance metric defined in
[`../design/peptide-pair-distance.md`](../design/peptide-pair-distance.md).
Unlike `townsend_pairs.pkl` (Hamming-1 only), the graph also includes
multi-position pairs whose total distance is at most 3.

PAMPA values in the graph are `PAMPA_norm` (clipped, scaled to [-1, 1]).

| stat | hex + hep |
|---|---:|
| Peptides | 2,960 (1,041 hex + 1,919 hep) |
| All ordered pairs | 4,379,320 |
| Skipped (different ring topology, every hex↔hep pair) | 1,997,679 |
| Skipped (dis > 3) | 2,230,739 |
| **Edges (dis <= 3)** | **150,902** |

Edge breakdown:

| dis | edges |  | n_pos_changed | edges |
| --: | ----: | -- | ------------: | ----: |
| 1 | 7,832 |  | 1 (Hamming-1) | 18,191 |
| 2 | 35,230 |  | 2 | 90,409 |
| 3 | 107,840 |  | 3 | 42,302 |

Zone breakdown (tau = 0.43 in PAMPA_norm units): HARD 112,236, POS 21,815, NEG 16,851.

By library pair: hep ↔ hep 101,781, hex ↔ hex 49,121. **Zero hex ↔ hep
edges by construction** (different HELM connectivity -> topology check
rejects every cross-length pair).

The Hamming-1 subset (n_pos_changed = 1) numbers match `townsend_pairs.pkl`
exactly: 18,191 total, of which 7,832 score new-rule dist=1 and 10,359
score new-rule dist=2. The 1,775 legacy `n=3` pairs (`Me_dL ↔ Bn_Gly`-style,
`Me_dA ↔ bHph`-style) all collapse to dist=2 under the new rule because
the alpha-side D/L flip and methyl axes have no counterpart on the peptoid or
beta side; see the Departures section in `peptide-pair-distance.md`.

## Files

| file | content |
|---|---|
| `scripts/data_analysis/compute_townsend_pairs.py` | Sequence-based Hamming-1 enumeration (legacy 7-category scheme) with HELM verification |
| `scripts/data_analysis/build_townsend_pair_graph.py` | New-rule pair graph builder (dis <= 3, hex/hep split via HELM connectivity check) |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/townsend_pairs.pkl` | 18,191 Hamming-1 pairs (legacy 7-category scheme) |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/townsend_pairs.log` | per-category, per-position, per-length, per-sub-library counts |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/townsend_pair_graph.pkl` | 150,902 edges (dis <= 3, includes Hamming-1 + multi-position) |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/townsend_pair_graph.log` | by-dis / by-n_pos_changed / by-zone / by-library-pair counts |

## Comparison to Townsend's own matched-pair analysis (SI §5.2)

The SI's Tables S4 (hex D/L inversions), S5 (hep), S6 (hex other
substitutions), S7 (hep other) cover:

- L<->D flip at Ala, NMe-Ala, Leu, NMe-Leu, Pro
- Residue substitutions: Ala->bHph, Leu->bHph, Leu->Bn_Gly, NMe-Leu->Bn_Gly
- Methylation (buried in Table S6/S7 as `L/D-Leu to L/D-NMe-Leu`)

These map onto the 1-step entries of the 7-category scheme, with
the SI splitting them by residue identity rather than property.

The SI does **not** report multi-property pairs (the 2-step and 3-step
categories). Our enumeration extends the SI by adding 7,373 multi-property
pairs (2,458 hex 2-step + 623 hex 3-step + 4,040 hep 2-step + 1,152 hep
3-step) on top of the 9,918 single-property pairs.

## Out of scope

- Cross-source pairs (Townsend <-> Furukawa / Wang / Naylor / Kelly).
- Cross-length pairs (hex <-> hep — distinct HELM connectivity, so
  Hamming-1 on the residue list is undefined across them).
- Multi-residue (Hamming >= 2) modifications.
