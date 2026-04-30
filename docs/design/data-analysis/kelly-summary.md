# Kelly 2021 — dataset summary and pair enumeration

A unified reference for the Kelly subset of CycPeptMPDB and the pair set
we have built from it. For full technical detail on the name format and
per-position encoding see [`kelly-name-decoding.md`](kelly-name-decoding.md).

## Source

- Paper: Kelly et al. 2021 (Lokey lab) — lariat-style cyclic peptide library
  designed for permeability optimisation.
- SI files in `references/papers/Kelly_2021_si_001.pdf` (and the matching
  Excel SI in the same folder).
- In CycPeptMPDB: rows where `Source == "2021_Kelly"`. **1,396 peptides
  total.**

PAMPA is measured under the same Lokey-lab protocol shared with Townsend,
Naylor, Wang, and Furukawa subsets, so PAMPA values are directly
comparable across all five sources.

## What the dataset contains

The CycPeptMPDB Kelly entries cover four library scaffolds:

| library | count | scaffold variant                                                                 |
| ------- | ----: | -------------------------------------------------------------------------------- |
| L1      | 1,098 | sublibrary-controlled stereo at backbone positions 1, 2, 8, 9 (16 sub-libraries) |
| L2      |    85 | fixed scaffold (`Ac-L-Pro` / `L-Thr` / **`D-MeLeu`** / `D-Pro` / `L-Leu`)        |
| L3      |   128 | same as L2 except position 3 is **`D-Leu`** (one less methyl)                    |
| L4      |    85 | same as L2 except positions 1<->2 carry Thr/Pro instead of Pro/Thr                 |

Library 5 (Kelly's residue-substitution library) appears in the paper SI
but is **not** in CycPeptMPDB.

Per-position scaffold table (L1–L4):

| position | L1                 | L2           | L3           | L4           |
| -------- | ------------------ | ------------ | ------------ | ------------ |
| 1        | L/D-Pro (sublib)   | Ac-L-Pro     | Ac-L-Pro     | **Ac-L-Thr** |
| 2        | L/D-MeLeu (sublib) | L-Thr        | L-Thr        | **L-Pro**    |
| 3        | L-Thr              | D-MeLeu      | **D-Leu**    | D-MeLeu      |
| 4        | variable Leu       | variable Leu | variable Leu | variable Leu |
| 5        | variable Leu       | variable Leu | variable Leu | variable Leu |
| 6        | variable Leu       | variable Leu | variable Leu | variable Leu |
| 7        | variable Ala       | variable Ala | variable Ala | variable Ala |
| 8        | L/D-Leu (sublib)   | D-Pro        | D-Pro        | D-Pro        |
| 9        | L/D-Pro (sublib)   | L-Leu        | L-Leu        | L-Leu        |

In CycPeptMPDB the `Sequence` column is length 10 — the leading `ac-`
encodes the N-terminal acetyl group as a separate monomer, then 9 backbone
residues follow. **The position numbers above (1–9) are scaffold positions;
the `position` column in `kelly_pairs.pkl` is 1-indexed into the 10-element
Sequence (so scaffold position N corresponds to `position = N + 1`).**

## HELM connectivity differs per library — no MCS needed

Each library has its own lariat ester connectivity:

| library | HELM connectivity | side-chain donor -> backbone acceptor                          |
| ------- | ----------------- | ------------------------------------------------------------- |
| L1      | `4:R3-10:R2`      | Thr⁴ side-chain hydroxyl -> backbone of position 10 (Pro/dPro) |
| L2      | `3:R3-10:R2`      | Thr^3 side-chain -> position 10 (dPro)                          |
| L3      | `3:R3-10:R2`      | same as L2                                                    |
| L4      | `2:R3-10:R2`      | Thr^2 side-chain (positions 1/2 swapped) -> position 10 (dPro)  |

The per-pair HELM connectivity check in `compute_kelly_pairs.py` therefore
**automatically rejects** all cross-library Hamming-1 candidates except
L2<->L3, since L1, L4 carry distinct connectivity strings. (In practice no
candidate is even Hamming-1 across libraries with different connectivity
— scaffolds differ at multiple positions — so the check rejects 0 pairs;
it remains in place as a guard.)

## Sub-library

L1 has 16 sub-libraries from a 4-bit stereo encoding at sequence
positions 2, 3, 9, 10 (= scaffold positions Pro¹, MeLeu^2, Leu⁸, Pro⁹).
L2 / L3 / L4 have no further sub-library structure.

The script encodes sub-library as:
- L1: `L1/<seq[1]>/<seq[2]>/<seq[8]>/<seq[9]>` (16 distinct values, e.g. `L1/P/meL/L/dP`)
- L2 / L3 / L4: just the library code (`L2`, `L3`, `L4`)

19 unique sub-libraries total. The bit-pattern decoding (Pro¹/MeLeu^2/Leu⁸/Pro⁹
in binary) is documented in [`kelly-name-decoding.md`](kelly-name-decoding.md).

## Pair enumeration

Script: `scripts/data_analysis/compute_kelly_pairs.py`. Method (mirrors Furukawa /
Townsend pipeline):

1. Parse `Sequence` and `HELM` independently and confirm per-row monomer
   agreement.
2. Verify each library has a single, consistent HELM connectivity.
3. Hamming-1 screen on the `Sequence` column.
4. HELM connectivity verification per pair.
5. Bin into the 7 categories (`{D/L flip, methylation,
   residue substitution}`; `n_changes in {1, 2, 3}`).

No `|pampa_diff|` filter is applied during enumeration; consumer code
applies one with `df[df.pampa_diff.abs() >= ...]` if needed.

## Why only 3 of 7 categories are populated

Kelly's library design is **residue-locked** at every variable position:
positions 4–6 are always Leu (in some D/L/Me state) and position 7 is
always Ala. So a Hamming-1 pair can only differ in `{stereo, methyl}` at
one position — residue identity at variable positions never changes.
Sub-library positions (Pro¹/Pro⁹ in L1) are stereo-only by design, and
the L2<->L3 cross-library difference at position 4 is also stereo+methyl
(Me_dL <-> dL: D stays, methyl removed) -> **methylation alone**.

Resulting categories:

| n_changes | category                                      |                     count |
| --------: | --------------------------------------------- | ------------------------: |
|         1 | D/L flip                                      |                     2,208 |
|         1 | methylation                                   |                     1,099 |
|         1 | residue substitution                          | 0 (physically impossible) |
|         2 | D/L flip + methylation                        |                       981 |
|         2 | D/L flip + residue substitution               |                         0 |
|         2 | methylation + residue substitution            |                         0 |
|         3 | D/L flip + methylation + residue substitution |                         0 |
|           | **total**                                     |                 **4,288** |

## By library pair

| library_i | library_j | pairs |
| --------- | --------- | ----: |
| L1        | L1        | 3,449 |
| L2        | L2        |   191 |
| L3        | L2        |    49 |
| L3        | L3        |   411 |
| L4        | L4        |   188 |

Only 49 cross-library pairs (all L2<->L3, all at scaffold position 3 =
Sequence position 4 = methyl flip on the Me_dL <-> dL scaffold). All other
library combinations have either different HELM connectivity (blocked by
construction) or scaffold differences at >=3 positions (Hamming distance
>=2, never enumerated).

## Position breakdown

Sequence position numbering (1 = `ac-`; 2–10 = scaffold positions 1–9):

| category               | seq pos 2 (Pro¹) | seq pos 3 (MeLeu^2) | seq pos 4 (Thr/scaffold) | seq pos 5–8 (variable Leu/Ala) | seq pos 9 (Leu⁸) | seq pos 10 (Pro⁹) |
| ---------------------- | ---------------: | -----------------: | -----------------------: | -----------------------------: | ---------------: | ----------------: |
| D/L flip               |              305 |                291 |                        0 |                          1,166 |              220 |               226 |
| methylation            |                0 |                  0 |                       49 |                          1,050 |                0 |                 0 |
| D/L flip + methylation |                0 |                  0 |                        0 |                            981 |                0 |                 0 |

The 49 methylation pairs at sequence position 4 are exactly the cross-library
L2<->L3 scaffold-methyl pairs (D-MeLeu^3 <-> D-Leu^3). Variable-position breakdowns
(seq positions 5/6/7/8): D/L flip 296/286/284/300; methylation 272/271/270/237;
D/L flip + methylation 269/254/245/213.

## Cross-check against `stereo_diff_matrices.pkl`

The new Sequence-based Hamming-1 enumeration recovers 1,166 D/L-flip
pairs at variable positions (sequence positions 5–8) — **exact match**
with `stereo_diff_matrices.pkl`'s within-library 1-flip count for Kelly.
The remaining 1,042 D/L-flip pairs in `kelly_pairs.pkl` (seq positions
2, 3, 9, 10) are sub-library bit flips — pairs of L1 peptides that
differ in exactly one of the four sub-library-controlled stereo
positions, which the old name-based methyl script excluded as
"multi-flip stereoisomers" but the new script captures correctly because
they are 1-position changes on the Sequence.

The two enumeration methods (Sequence Hamming-1 here vs RDKit topology
clustering in `stereo_diff_matrices.pkl`) are independent: their
agreement on the 1,166 within-library variable-position D/L flips is a
high-confidence cross-validation of both pipelines.

## Files

| file                                                             | content                                                                          |
| ---------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `scripts/data_analysis/compute_kelly_pairs.py`                                 | Sequence-based enumeration with per-pair HELM verification                       |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_pairs.pkl`          | 4,288 Kelly pairs (no PAMPA filter)                                              |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_pairs.log`          | per-category, per-position, per-library, per-cotest counts                       |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/stereo_diff_matrices.pkl` | RDKit-topology stereo-flip pair set across all sources — independent cross-check |
| `docs/experiments/kelly-name-decoding.md`                        | full technical detail on name format and pair-categorisation rules               |

## Out of scope

- Cross-source pairs (Kelly <-> Wang / Naylor / Furukawa / Townsend).
- Multi-residue (Hamming >= 2) modifications.
- Multi-bit sub-library swaps in L1 (Hamming >= 2 by construction).
- Pairs differing at L1 field 5 (the tail field, values 1–2) — encoding
  not yet decoded; pairs are excluded by the per-row Sequence/HELM check
  if the two peptides differ at that position alone (the script will
  raise on a Sequence/HELM mismatch).
- L2<->L4, L3<->L4 cross-library (>=2 scaffold differences; blocked by both
  Hamming distance and HELM connectivity).
- L1<->{L2,L3,L4} cross-library (different macrocyclic backbone:
  Leu⁸/Pro⁹ vs Pro⁸/Leu⁹; blocked by HELM connectivity).
