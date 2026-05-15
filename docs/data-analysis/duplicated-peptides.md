# Duplicated peptides in CycPeptMPDB-4D — handling

A reference for how within-source and cross-source duplicate sequences in
`CycPeptMPDB-4D.csv` are handled, and what still needs to follow.

## Problem

20 sequences appeared in multiple rows of the original 5,160-row CSV
(see `Structurally_Unique_ID` column — 5,140 unique vs 5,160 rows).

| group type | count | rows | notes |
|---|---:|---:|---|
| within-Furukawa (Library 1 ↔ Library 2 overlap) | 18 SUIs | 36 | every Library 2 `2.2-NNMe` whose 6 monomers all sit in the L1∩L2 intersection has an exact-sequence twin in Library 1 |
| cross-source (Naylor ↔ Wang) | 2 SUIs | 4 | same sequence string, separate published studies |

Each duplicate row corresponds to an **independent MD trajectory** plus an
**independent PAMPA assay measurement** of the same chemistry — the two
rows are not merely a copy-paste artefact but a genuine pair of
observations.

## Findings before fix

Split leakage on every existing `strat_split_*` column: 6–10 of the 18
Furukawa SUI groups landed in different train/val/test on each split.
LOSO columns leaked Wang ↔ Naylor identically (both held in test
when their respective source was held out).

MD-feature spread between independent trajectories of the same chemistry
(across the 20 dup groups):

| column | column std (over 5,160 rows) | mean dup-pair abs diff | dup as fraction of column std |
|---|---:|---:|---:|
| Water_avgRMSD_All | 0.039 | 0.032 | 82% |
| Water_3D_SASA     | 1.197 | 0.348 | 29% |
| Hexane_RepFrame   | 28.3  | 34.2  | 121% |
| Water_RepFrame    | 28.3  | 35.9  | 127% |

Implication: SASA / NPSA / PSA are mostly chemistry-driven; RMSDs are
half trajectory-noise; RepFrame indices are per-trajectory pointers and
do not have a meaningful scalar interpretation across runs.

## Resolution applied (2026-05-06)

### Within-source duplicates (Furukawa, 18 SUIs / 36 rows)

The two rows belong to the same per-source pair graph, so any split that
puts one in train and the other in test/val leaks. Merged:

- Keep the canonical row = lowest `CycPeptMPDB_ID` in the SUI group.
- Replace its `PAMPA` with the mean of the group's `PAMPA` values.
- Recompute `PAMPA_norm = (clip(PAMPA, -8, -4) + 6) / 2`.
- Keep the canonical row's MD-feature block verbatim (RMSD / SASA /
  NPSA / PSA / RepFrame). Do not average — RepFrame indices are
  trajectory-internal pointers, and the other MD scalars are tied to
  the same conformer ensemble that the canonical RepFrame indexes
  into; mixing them would produce a row whose stats don't correspond
  to any actual ensemble.
- Drop the other rows.

5,160 -> 5,142 rows.

### Cross-source duplicates (Naylor ↔ Wang, 2 SUIs / 4 rows)

The two rows belong to **different per-source pair graphs**, so neither
graph leaks internally. Both rows are kept. They are flagged so the
upcoming split generator can place them in `train` (preventing leakage
in any cross-source / global split that may be added later).

### New column

A new `dedup_note` column records what happened per row:

- `merged_with=[ids]; pampa_mean_of_N` — canonical row of a within-source
  merge; lists the dropped IDs.
- `cross_source_dup_of=[ids]; force_train` — cross-source duplicate row;
  the splitter must place it in `train`.
- empty otherwise.

### Dropped columns

`strat_split_0` … `strat_split_9`, `loso_Furukawa`, `loso_Wang`,
`loso_Naylor` — invalidated by the row removal and by the original
splitter not respecting SUI. To be regenerated.

### Backup

Original CSV preserved at
`/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv.bak_before_dedup`.

## TODOs

1. **Regenerate `strat_split_*`.** New splitter must:
   - Operate on `Structurally_Unique_ID`, not `CycPeptMPDB_ID`, so that no
     SUI ever appears in two different splits.
   - Force every row with `dedup_note` starting `cross_source_dup_of` into
     `train`.
   - Stratify on whatever balance criterion the previous splitter used
     (probably PAMPA distribution; needs to be re-derived since no
     in-repo splitter script exists for the global multi-source splits).

2. **Regenerate `loso_*` columns.** Same SUI-aware rule: a SUI's rows
   must all share the same `loso_<source>` label.

3. **Rebuild artifacts that embed the dropped 18 CycPeptMPDB_IDs.**
   - `/home/liuw/GitHub/Data/CycPeptMPDB_4D/furukawa_pairs.pkl` — legacy
     Hamming-1 pair file. Re-run `compute_furukawa_pairs.py`.
   - Any chemprop72d cache that includes Furukawa (currently the Kelly
     cache is Kelly-only, so unaffected; check before adding Furukawa
     to a multi-source cache).
   - Furukawa pair-graph PKL — `build_furukawa_pair_graph.py` written
     but pending a re-run after dedup is applied.
   - Kelly and Townsend pair-graph PKLs are unaffected (their sources
     have no duplicates).

4. **Confirm PAMPA-norm boundary handling.** All 18 Furukawa-merged
   PAMPA values fall inside the clip range (-8, -4); spot-checked at
   apply time. Re-verify if the merge logic ever changes.

5. **Cross-source duplicate provenance.** The Naylor / Wang rows
   continue to point at separate MD trajectories. If a future global
   model wants the chemistry to appear only once, it can reuse the
   `dedup_note` column to identify the cross-source pair and pick one
   trajectory. No action required for the current per-source pipeline.

## See also

- [`matched-molecular-pair-data-summary.md`](matched-molecular-pair-data-summary.md) — cross-source MMP data summary; counts predate the dedup.
- [`furukawa-summary.md`](furukawa-summary.md) — Furukawa library structure including the L1∩L2 intersection that produces the 18 dup groups.
- [`../design/peptide-pair-distance.md`](../design/peptide-pair-distance.md) — pair-distance rule used by the per-source pair graphs.
