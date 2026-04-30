# Kelly compound-name decoding for pair enumeration

## What this doc covers

Kelly's `Original_Name_in_Source_Literature` column in
`/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv` is fully structured
— every Kelly peptide encodes its library design coordinates in the name. With
the encoding decoded, small-modification pair enumeration (D/L flips,
methylation add/remove) is **pure string matching**. No RDKit, no SMILES join,
no MCS.

## Name format

```
L<library>_<f0>.<f1>.<f2>.<f3>.<f4>[.<f5>]
```

| library |  rows | format after `L<n>_`                                           | field meaning                                                                                                                                                        |
| ------- | ----: | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| L1      | 1,098 | `<sublib:1-16>.<v1:1-4>.<v2:1-4>.<v3:1-4>.<v4:1-4>.<tail:1-2>` | f0 = sublibrary (encodes a 4-bit L/D pattern at backbone positions 1, 2, 8, 9); f1–f4 = variable positions 4–7 (one of each); f5 = tail (encoding not fully decoded) |
| L2      |    85 | `<v1>.<v2>.<v3>.<v4>.1`                                        | f0–f3 = variable positions 4–7; f4 always `1`                                                                                                                        |
| L3      |   128 | same as L2                                                     | same                                                                                                                                                                 |
| L4      |    85 | same as L2                                                     | same                                                                                                                                                                 |

Source: Kelly 2021 SI (`papers/Kelly_2021_si_001.pdf`) — Scheme S1 on page S9
for L2–L4, Tables S5 and S9 (around page S25–S26) for L1.

## Library scaffolds (fixed positions)

Side-by-side per peptide position:

| position | L1                 | L2           | L3           | L4           |
| -------- | ------------------ | ------------ | ------------ | ------------ |
| 1        | L/D-Pro (sublib)   | Ac-L-Pro     | Ac-L-Pro     | **Ac-L-Thr** |
| 2        | L/D-MeLeu (sublib) | L-Thr        | L-Thr        | **L-Pro**    |
| 3        | L-Thr              | D-MeLeu      | **D-Leu**    | D-MeLeu      |
| 4        | variable Leu (1–4) | variable Leu | variable Leu | variable Leu |
| 5        | variable Leu       | variable Leu | variable Leu | variable Leu |
| 6        | variable Leu       | variable Leu | variable Leu | variable Leu |
| 7        | variable Ala       | variable Ala | variable Ala | variable Ala |
| 8        | L/D-Leu (sublib)   | D-Pro        | D-Pro        | D-Pro        |
| 9        | L/D-Pro (sublib)   | L-Leu        | L-Leu        | L-Leu        |

L1 has Leu at position 8 and Pro at position 9, while L2–L4 have those
two swapped (Pro at 8, Leu at 9) — a different macrocyclic backbone, not
a small modification.

In L2–L4 the four backbone positions {1, 2, 3, 8} are fixed per library
(the residues are the per-library scaffold). In L1 those slots become
sublibrary-controlled stereo: positions 1, 2, 8, 9 each pick L or D
according to the sublibrary number, while Thr^3 stays L (1099 / 1099 in
Table S9).

### L1 sublibrary number -> 4-bit stereo pattern

From Table S5 (the 1NMe3 standard's L/D state in each L1 sublibrary):

| sublib | Pro¹  | MeLeu^2 | Leu⁸  | Pro⁹  |
| -----: | :---: | :----: | :---: | :---: |
|      1 |   L   |   L    |   L   |   L   |
|      2 |   L   |   L    |   L   |   D   |
|      3 |   D   |   L    |   L   |   L   |
|      4 |   D   |   L    |   L   |   D   |
|      5 |   L   |   D    |   L   |   L   |
|      6 |   L   |   D    |   L   |   D   |
|      7 |   D   |   D    |   L   |   L   |
|      8 |   D   |   D    |   L   |   D   |
|      9 |   L   |   L    |   D   |   L   |
|     10 |   L   |   L    |   D   |   D   |
|     11 |   D   |   L    |   D   |   L   |
|     12 |   D   |   L    |   D   |   D   |
|     13 |   L   |   D    |   D   |   L   |
|     14 |   L   |   D    |   D   |   D   |
|     15 |   D   |   D    |   D   |   L   |
|     16 |   D   |   D    |   D   |   D   |

Bit ordering with L=0, D=1 and `sublib - 1` written in binary: bit 0 (lsb)
flips Pro⁹, bit 1 flips Pro¹, bit 2 flips MeLeu^2, bit 3 (msb) flips Leu⁸.
Sublibraries 1–8 share Leu⁸ = L, sublibraries 9–16 share Leu⁸ = D —
matches the SI synthesis text on page S8 ("sublibraries 1–8 from
L-Leu-2CT and 9–16 from D-Leu-2CT").

A change in L1 field 0 by `Deltasublib` is therefore an `n`-flip stereoisomer
where `n` = `popcount(sublib_i - 1 XOR sublib_j - 1)` over the four
sublibrary-controlled positions. Two sublibraries differing in one bit
(e.g. 1 <-> 2, 1 <-> 3, 1 <-> 5, 1 <-> 9) are 1-flip pairs; arbitrary sublibrary
swaps are multi-flip.

## Variable-position encoding (positions 4–7)

At each of the four variable positions the library installs one of 4
residues. Empirically verified mapping:

| value | residue at variable position | stereo | N-methyl |
| ----- | ---------------------------- | ------ | -------- |
| 1     | L-{Leu/Ala}                  | L      | no       |
| 2     | D-{Leu/Ala}                  | D      | no       |
| 3     | L-Me{Leu/Ala}                | L      | yes      |
| 4     | D-Me{Leu/Ala}                | D      | yes      |

(Side chain is Leu at three of the four variable positions and Ala at one;
which physical position holds Ala is not relevant for pair categorisation.)

## Pair categorisation rule

For two Kelly peptides `A` and `B` in the same library with **Hamming distance
1** on the numeric fields, restrict the changed field index `k` to the
variable-position set (L1: `k in {1,2,3,4}`; L2/L3/L4: `k in {0,1,2,3}`), then
classify by the value pair `{A[k], B[k]}`:

| value pair           | modification                          | Deltaheavy |
| -------------------- | ------------------------------------- | -----: |
| `{1, 2}` or `{3, 4}` | D/L flip only                         |      0 |
| `{1, 3}` or `{2, 4}` | methyl add/remove only                |      1 |
| `{1, 4}` or `{2, 3}` | D/L flip + methylation (both at once) |      1 |

Changes at L1 field 0 (sublibrary) are multi-flip stereoisomer pairs and
are **not** counted as 1-modification pairs. L1 field 5 (tail) is excluded
pending decoding.

## Sanity-check results

Counts are over all Hamming-1 same-library Kelly pairs (no PAMPA filter):

### D/L flip pairs

| metric                                                                     |        value |
| -------------------------------------------------------------------------- | -----------: |
| Name-based D/L flip pairs (variable fields, value pair `{1,2}` or `{3,4}`) |        1,166 |
| In `stereo_diff_matrices.pkl` with `flip_count = 1`                        | 1,166 (100%) |
| Missing                                                                    |            0 |

The two independent methods (name parsing vs SMILES topology clustering)
agree on the Kelly D/L 1-flip set exactly.

### Methyl-affecting pairs

| metric                                                                   | value |
| ------------------------------------------------------------------------ | ----: |
| Name-based methyl-only (value pair `{1,3}` or `{2,4}`)                   | 1,050 |
| Name-based combo, D/L flip + methylation (value pair `{1,4}` or `{2,3}`) |   981 |
| Union (any single-position change involving methylation)                 | 2,031 |
| RDKit Deltaheavy=1 ground truth (Kelly, Hamming-1 same-library)              | 2,031 |
| Match                                                                    | exact |

Element-diff signature for all 2,031 Deltaheavy=1 pairs is `('C', +1)` only —
no other element changes appear, confirming all single-field changes that
affect heavy-atom count are pure methylation events.

## Cross-library L2 <-> L3 methyl pairs

L2 and L3 share the same backbone {Ac-L-Pro¹, L-Thr^2, D-Pro⁸, L-Leu⁹} and
differ at exactly one fixed scaffold position: position 3 carries D-MeLeu in
L2 and D-Leu in L3. Any L2/L3 row pair with **identical numeric suffix** is
therefore a single-methyl modification at that scaffold position.

| metric                                      |            value |
| ------------------------------------------- | ---------------: |
| Shared numeric suffixes between L2 and L3   |               49 |
| Element-diff signature (L3 - L2) for all 49 | `('C', -1)` only |
| Cross-library pairs passing `               |           DeltaPAMPA | >= 0.3` | 19 |

Other library combinations are not 1-residue scaffold differences:

| pair            | scaffold-position differences                             | element diff (B - A) |
| --------------- | --------------------------------------------------------- | -------------------- |
| L2 <-> L3         | pos 3 only (D-MeLeu / D-Leu)                              | `('C', -1)`          |
| L2 <-> L4         | pos 1 (Pro/Thr), pos 2 (Thr/Pro) — two simultaneous swaps | zero (cancels)       |
| L3 <-> L4         | pos 1, pos 2, pos 3 — three simultaneous changes          | `('C', +1)`          |
| L1 <-> {L2,L3,L4} | backbone reordered: Leu⁸/Pro⁹ vs Pro⁸/Leu⁹                | not 1-mod            |

Only L2 <-> L3 is enumerated as a cross-library pair source.

## Files

- Script: `scripts/data_analysis/compute_kelly_pairs.py` (Sequence-based Hamming-1, 7-category scheme; replaces the older `compute_kelly_methyl_pairs.py`)
- Output (no PAMPA filter): `/home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_pairs.pkl` (4,288 pairs total: 4,239 within-library + 49 cross-library L2<->L3)

## TODO

- **Decode L1 field 5 (tail, values 1–2).** Not yet pinned down. With the
  four sublibrary-controlled stereo positions already accounting for Pro¹,
  MeLeu^2, Leu⁸, Pro⁹, the remaining unverified DOFs are the lariat ester
  Pro at the branch position and possibly N-terminal acetylation state.
- **Apply the same name-decoding approach to Furukawa**, whose names follow
  `<sublib>.<cpd><H/Me>` (e.g. `2.8-18H`, `11b (2.2-02H)`). The H/Me suffix
  encodes one N-methyl flip pair by construction — same idea as Kelly's
  `1<->3 / 2<->4` rule.
