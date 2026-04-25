# Kelly 2021 — dataset summary and pair enumeration

A unified reference for everything we know about the Kelly subset of
CycPeptMPDB and the pair sets we have built from it. For full technical
detail on the name format and per-position encoding see
[`kelly-name-decoding.md`](kelly-name-decoding.md). For the stereo-flip pair
set see [`stereo-flip-pairs.md`](stereo-flip-pairs.md).

## Source

- Paper: Kelly et al. 2021 (Lokey lab) — lariat-style cyclic peptide library
  designed for permeability optimisation.
- SI files in `references/papers/Kelly_2021_si_001.pdf` (and the matching
  Excel SI in the same folder).
- In CycPeptMPDB: rows where `Source == "2021_Kelly"`. **1,396 peptides
  total.**

PAMPA is measured under the same Lokey-lab protocol shared with Townsend,
Naylor, and Furukawa subsets, so PAMPA values are directly comparable across
those four sources.

## What the dataset contains

The CycPeptMPDB Kelly entries cover four libraries:

| library | count | scaffold variant |
|---|---:|---|
| L1 | 1,098 | sublibrary-controlled stereo at backbone positions 1, 2, 8, 9 |
| L2 | 85 | fixed scaffold (`Ac-L-Pro` / `L-Thr` / **`D-MeLeu`** / `D-Pro` / `L-Leu`) |
| L3 | 128 | same as L2 except position 3 is **`D-Leu`** (one less methyl) |
| L4 | 85 | same as L2 except positions 1↔2 carry Thr/Pro instead of Pro/Thr |

Library 5 (Kelly's residue-substitution library) appears in the paper SI but
is **not** in CycPeptMPDB.

Per-position scaffold table (L1–L4):

| position | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| 1 | L/D-Pro (sublib) | Ac-L-Pro | Ac-L-Pro | **Ac-L-Thr** |
| 2 | L/D-MeLeu (sublib) | L-Thr | L-Thr | **L-Pro** |
| 3 | L-Thr | D-MeLeu | **D-Leu** | D-MeLeu |
| 4 | variable Leu | variable Leu | variable Leu | variable Leu |
| 5 | variable Leu | variable Leu | variable Leu | variable Leu |
| 6 | variable Leu | variable Leu | variable Leu | variable Leu |
| 7 | variable Ala | variable Ala | variable Ala | variable Ala |
| 8 | L/D-Leu (sublib) | D-Pro | D-Pro | D-Pro |
| 9 | L/D-Pro (sublib) | L-Leu | L-Leu | L-Leu |

L1 has Leu⁸/Pro⁹; L2–L4 have those swapped (Pro⁸/Leu⁹) — a different
macrocyclic backbone, so L1 ↔ {L2,L3,L4} is never a 1-residue modification.

## Naming convention

Every Kelly entry's `Original_Name_in_Source_Literature` field is
fully structured:

```
L<library>_<f0>.<f1>.<f2>.<f3>.<f4>[.<f5>]
```

- L1: 6 numeric fields. f0 = sublibrary index (1–16, encodes a 4-bit
  L/D pattern at backbone positions 1, 2, 8, 9 — see `kelly-name-decoding.md`
  for the bit mapping). f1–f4 = variable-position residues (positions 4–7).
  f5 = tail (1–2, encoding not yet decoded).
- L2/L3/L4: 5 numeric fields. f0–f3 = variable-position residues
  (positions 4–7). f4 always equals 1.

At each variable position, value `1`–`4` selects {L, D, L-Me, D-Me}-{Leu/Ala}.
This makes every pair-discovery question a string-matching problem on the
numeric fields — no RDKit, no SMILES join, no MCS.

## Pair sets we have built

All counts use `|ΔPAMPA| ≥ 0.3` (~ 1σ for the difference of two Lokey-lab
PAMPA measurements).

### D/L stereo flip pairs (Δheavy = 0)

Enumerated independently via SMILES topology clustering, see
[`stereo-flip-pairs.md`](stereo-flip-pairs.md). Stored in
`/home/liuw/GitHub/Data/CycPeptMPDB_4D/stereo_diff_matrices.pkl`.

Within-library Hamming-1 1-flip pairs from name parsing exactly match the
clustering-based 1-flip set (1,166 pairs, 100% match).

### Methyl pairs (Δheavy = 1)

Enumerated by name parsing in `scripts/compute_kelly_methyl_pairs.py`.
Stored in `/home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_methyl_pairs.pkl`.

| pair source | count |
|---|---:|
| within-library Hamming-1 (variable-position changes, all four libraries) | 1,191 |
| cross-library L2 ↔ L3 (identical numeric suffix, scaffold methyl at position 3) | 19 |
| **total** | **1,210** |

Cross-library coverage is restricted to L2↔L3 because every other library
combination differs at multiple scaffold positions:

| pair | scaffold-position differences | classification |
|---|---|---|
| L2 ↔ L3 | pos 3 only (D-MeLeu / D-Leu) | 1-methyl modification ✓ |
| L2 ↔ L4 | pos 1 + pos 2 (Pro/Thr swap) | 2-residue swap |
| L3 ↔ L4 | pos 1, 2, 3 | 3-residue change |
| L1 ↔ {L2,L3,L4} | backbone reordered (Leu⁸/Pro⁹ vs Pro⁸/Leu⁹) | not 1-mod |

Element-diff signatures are clean: all 2,031 within-library Δheavy=1 pairs
are `('C', +1)` only, and all 49 L2↔L3 same-suffix pairs are `('C', −1)`
only — confirming that single name-field changes that affect heavy-atom
count are pure methylation events.

## Files

| file | content |
|---|---|
| `scripts/compute_kelly_methyl_pairs.py` | builds the methyl-pair file (within-lib + cross-lib L2↔L3) |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_methyl_pairs.pkl` | 1,210 methyl pairs |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_methyl_pairs.log` | per-library counts and breakdowns |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/stereo_diff_matrices.pkl` | stereo-flip pair set (all sources, including Kelly) |
| `docs/experiments/kelly-name-decoding.md` | full technical detail on name format and pair-categorisation rules |
| `docs/experiments/stereo-flip-pairs.md` | stereo-flip pair enumeration |

## Known gaps / open items

- **L1 field 5 (tail, values 1–2) is not decoded.** Likely encodes the lariat
  ester Pro stereo or the N-terminal acetylation state, but not yet pinned
  down. Pairs differing only in this field are currently excluded from the
  methyl-pair set.
- **`kelly_methyl_pairs.pkl` does not split categories.** The 1,210 rows
  mix three modification types:
  - 1,050 within-library methyl-only (variable-position value pair `{1,3}` or `{2,4}`)
  - 981 within-library flip + methylation combo (value pair `{1,4}` or `{2,3}`)
  - 19 cross-library L2↔L3 scaffold methyl-only

  A `category` column would let downstream analyses separate these.
- **Library 5 is not in CycPeptMPDB.** Kelly's residue-substitution library
  exists in the paper SI but not in our dataset. Out of scope until a row
  source is found.

## Out of scope for the 1-modification pair set

- Multi-residue changes (Hamming ≥ 2 within library; L2↔L4 and L3↔L4 cross-library).
- Multi-flip stereoisomers (L1 sublibrary swaps differing at 2+ bits).
- L1 ↔ {L2,L3,L4} cross-library (backbone difference, not a 1-modification).
