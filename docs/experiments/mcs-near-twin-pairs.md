# MCS-based near-twin pair enumeration (overnight run)

## Goal

Find non-stereo **near-twin** pairs for the test-test ranking metric: peptide
pairs from the same source that differ by a small chemical modification
(N-methylation, α-methylation, amide→ester, single-atom substitution, etc.) and
that both fall in the test set of at least one `strat_split_*`.

Stereo-flip pairs already cover L/D swaps (see
[stereo-flip-pairs.md](stereo-flip-pairs.md)). This run targets the
**orthogonal** axis — topology changes on a shared backbone.

## Approach

Maximum Common Substructure (RDKit `rdFMCS.FindMCS`), with the
symmetric-difference heavy-atom count as the modification size:

```
k2 = heavy_i + heavy_j − 2 · |MCS(i, j)|
```

Pair is kept if `k2 ∈ {1, 2, 3}`.

### Pre-filters (cheap, run first)
1. same `Source`
2. different topology cluster (stereo pairs excluded)
3. `|Δheavy| ≤ 3`  (algebraic bound, since `k2 ≥ |Δheavy|`)
4. both peptides labelled `test` in at least one `strat_split_*`

### FMCS parameters
```python
dict(
    timeout = 3,                     # seconds per pair
    matchValences = True,
    ringMatchesRingOnly = True,
    completeRingsOnly = False,       # macrocycles: backbone is one giant ring
    bondCompare = CompareOrderExact,
    atomCompare = CompareElements,
)
```

Script: `scripts/compute_mcs_near_twin_pairs.py`.
Output: `/home/liuw/GitHub/Data/CycPeptMPDB_4D/mcs_test_test_pairs.pkl`
(DataFrame: id_i, id_j, source, heavy_i, heavy_j, mcs_n_atoms, k2,
pampa_i, pampa_j, pampa_diff, mcs_canceled, mcs_smarts).

Scope for this run: the three small sources only
(`2018_Naylor`, `2015_Wang`, `2016_Furukawa`). Kelly (85k pairs) and Townsend
(163k pairs) were deferred pending parallelization.

## Results

Single-process run, 3 s/pair timeout, wall-time 336 min (5.6 h).

| Source | Candidate pairs | Kept (k₂≤3) | Timeouts | Timeout % |
|---|---:|---:|---:|---:|
| 2018_Naylor | 53 | 11 | 13 | 25% |
| 2015_Wang | 98 | 29 | 50 | 51% |
| 2016_Furukawa | 7,442 | 329 | 5,422 | **73%** |
| **Total** | **7,593** | **369** | **5,485** | 72% |

### Furukawa progression (per 500-pair checkpoint)
- By pair 2000: kept = 167
- By pair 3500: kept = 258
- By pair 5000: kept = 306
- By pair 6500: kept = 310
- Final (7442): kept = 329

Kept count plateaus hard after ~5000 pairs; the remaining 2.4k pairs yield
+23 kept against ~1.8k timeouts.

## Observations

1. **Timeout rate is the dominant failure mode**, not low-k₂ scarcity. On
   Furukawa 73% of pairs hit the 3 s wall — FMCS on macrocyclic peptides is
   genuinely pathological. The 329 kept pairs are a **lower bound**; an unknown
   fraction of timed-out pairs are true k₂ ≤ 3 that simply didn't finish.
2. **Runtime scaling is unworkable.** Single-process, Furukawa (7.4k pairs)
   took 5.5 h. Kelly (86k) extrapolates to ~66 h, Townsend (163k) to ~125 h —
   even with 32-way parallelism and a shorter timeout, completing all five
   sources would eat >24 h and still miss pairs.
3. **Plateau confirms FMCS is the bottleneck, not the chemistry.** Easy pairs
   resolve in the first few hundred ms; everything past the plateau is FMCS
   grinding against the timeout with no k₂ payoff.
4. **`completeRingsOnly = False` was essential.** Macrocyclic peptides are a
   single giant ring; with the flag set to True FMCS drops the whole backbone
   the moment any atom differs, inflating k₂ absurdly. Even with this fix, the
   timeout rate remains >70% on Furukawa.

## Conclusion — MCS is the wrong tool

Residue-name comparison off the PDB files replaces this entire pipeline:

- PDBs at `…/Hexane/Structures/{source}_{id}_Hexane_Str.pdb` contain 3-letter
  residue codes (`LEU`, `PRO`, `MLE`, `MAL`, `MCH`, source-specific codes like
  `A11`, `BHF`).
- Hamming distance over the cyclic residue sequence (min over rotations/
  reflections) directly gives the number of residue mutations.
- Modifications that FMCS struggles with — N-methyl-Leu vs Leu (3 s timeout,
  k₂ = 1 if it finishes) — are one-character diffs at the residue level,
  computed in microseconds.
- No timeouts, interpretable diffs (we know *which* residue changed at *which*
  position), and stereo orthogonality is automatic since residue codes don't
  encode D/L.

Next step: enumerate **single-residue-mutation pairs** (Hamming = 1 on cyclic
residue sequence, different topology cluster) as the non-stereo analog of the
stereo-flip 1-flip standard. Extend to indel pairs and 2-residue pairs
separately if sample size warrants.

The MCS output (369 Furukawa/Wang/Naylor pairs) is kept as a cross-check
dataset for the residue-based enumerator — any pair the sequence method finds
in these three sources should appear in the MCS output (modulo the 73%
timeout fraction). Divergences diagnose the sequence method's alignment logic.
