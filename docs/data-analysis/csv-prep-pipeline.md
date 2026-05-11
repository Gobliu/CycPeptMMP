# CSV preparation pipeline (CycPeptMPDB-4D -> training CSV)

End-to-end record of how the per-row CSV used by training is built
from the raw CycPeptMPDB-4D dump. Five transformations applied in
sequence; each step is reversible from artifacts kept on disk.

The canonical training input is
`/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D_postWuXi.csv`
(5,142 rows, 36 columns, 10 stratified splits).

## Step 1 -- Source CSV

`/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv.bak_before_pampa_norm`
is the raw source. 5,160 rows, one per literature peptide. Columns
include `CycPeptMPDB_ID`, `Source`, `SMILES`, `HELM`, `Sequence`,
`Structurally_Unique_ID` (SUI), raw `PAMPA` (log10 P_app, varies
[-10, -4]), plus MD-derived features (RMSD / SASA / NPSA / PSA /
RepFrame).

Five sources: 2021_Kelly (1,396), 2020_Townsend (2,960),
2018_Naylor (54), 2016_Furukawa (688 pre-dedup), 2015_Wang (62).

## Step 2 -- PAMPA clip + normalization

Clip raw PAMPA to `[-8, -4]` and linearly map to `[-1, +1]`:

```
PAMPA_norm = clip(0.5 * PAMPA + 3, -1, 1)
```

- Raw PAMPA = -8 -> PAMPA_norm = -1 (lower clip / floor).
- Raw PAMPA = -4 -> PAMPA_norm = +1 (upper clip / ceiling).

Backup before this step:
`CycPeptMPDB-4D.csv.bak_before_pampa_norm`. The `PAMPA_norm` column
is the value used by every downstream artifact (pair graphs, training
loss, all stats in `peptide-pair-graph-summary.md`).

A PAMPA_norm of exactly +/- 1 is a censored observation (true raw
PAMPA was beyond the clip range, exact value unknown). Treat clipped
endpoints as one-sided bounds in pair-distance and outlier reasoning;
see `peptide-pair-graph-summary.md` (Dist=1 outlier audit).

## Step 3 -- Duplicate handling

20 sequences appeared in multiple rows of the original 5,160-row CSV
(detected via `Structurally_Unique_ID`):

- 18 within-Furukawa SUIs (Library 1 <-> Library 2 sequence overlap),
  36 rows. Merged into single canonical rows: keep the lowest
  `CycPeptMPDB_ID`, replace its `PAMPA` with the SUI-group mean,
  recompute `PAMPA_norm`. Dropped 18 rows. Canonical row's MD-feature
  block kept verbatim (RepFrame indices are trajectory-internal
  pointers; mixing them across runs would produce stats that don't
  correspond to any actual ensemble).
- 2 cross-source SUIs (Naylor <-> Wang same-Sequence pairs), 4 rows.
  Both rows kept (each points at an independent MD trajectory) and
  flagged via `dedup_note=cross_source_dup_of=...` so the splitter
  forces them to `train`.

Backup before dedup: `CycPeptMPDB-4D.csv.bak_before_dedup`.

5,160 -> 5,142 rows after this step. Full provenance in
[`duplicated-peptides.md`](duplicated-peptides.md).

## Step 4 -- WuXi PAMPA corrections (selective)

`CycPeptMPDB-4D_WuXiFixed.csv` is an independent retest panel from
WuXi covering 23 peptides (21 Furukawa, 2 Townsend). WuXi PAMPA
values range from -7.54 to -4.81 (no values below -8, since WuXi's
reporting floor is -8).

Of the 23 retests:

| corrections                        | count | applied? | reason                                                    |
| ---------------------------------- | ----: | :------: | --------------------------------------------------------- |
| within-noise on unclipped peptides |    18 |    no    | \|delta_norm\| < 0.2, within PAMPA test-retest noise      |
| partial outlier resolution         |     3 |    no    | retest only fixes some of the peptide's bucket-A pairs    |
| full outlier resolution            |     2 |   YES    | retest fixes ALL bucket-A pairs the peptide participates in |

The 2 applied corrections:

| ID   | source   | name        | orig PAMPA | WuXi PAMPA | orig PAMPA_norm | new PAMPA_norm |
| ---: | -------- | ----------- | ---------: | ---------: | --------------: | -------------: |
| 5556 | Townsend | hepta_1979  |    -10.000 |     -5.750 |          -1.000 |         +0.125 |
| 1820 | Furukawa | 2.8-17H     |     -8.270 |     -6.490 |          -1.000 |         -0.245 |

Selection rationale lives in
[`peptide-pair-graph-summary.md`](peptide-pair-graph-summary.md)
(`### Repeat offenders ... and WuXi-fix tally`). The 3 partial-fix
peptides (1801, 1729, 5557) are left at original values: their
remaining bucket-A pairs after correction suggest residual extreme
behavior is not pure measurement error. The 18 within-noise retests
are not applied because they do not change PAMPA_norm meaningfully
(\|delta_norm\| <= 0.19).

## Step 5 -- Stratified split generation

10 columns `strat_split_0` ... `strat_split_9`, each labelling every
row as `train` / `val` / `test`. Generated with:

- **SUI grouping**: every row of the same `Structurally_Unique_ID`
  lands in the same split. After step 3, only the 2 cross-source SUIs
  have multiple rows (4 rows total).
- **Force-train rule**: every row with `dedup_note` starting
  `cross_source_dup_of` is `train` in every split.
- **Stratification key**: `(Source, PAMPA_norm quartile per source)`.
  Quartiles computed AFTER the WuXi correction in step 4 so 5556's
  release from the floor is reflected.
- **Ratio**: 80 / 10 / 10 train / val / test.
- **Seeds**: 0 .. 9.

Per-split totals: train=4,112 / val=514 / test=516 (5,142 rows
total; identical across all 10 splits since the strata sizes are
fixed). Per-source split distribution is proportional within each
quartile.

## Output: canonical training CSV

`/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D_postWuXi.csv`

5,142 rows, 36 columns:

- All input columns from `CycPeptMPDB-4D.csv` verbatim
- Updated `PAMPA` and `PAMPA_norm` for IDs 5556 and 1820 (step 4)
- 10 new `strat_split_0..9` columns (step 5)

Schema (column order):

```
CycPeptMPDB_ID, Source, SMILES, Original_Name_in_Source_Literature,
HELM, Sequence, Structurally_Unique_ID, PAMPA, PAMPA_norm,
Monomer_Length, Monomer_Length_in_Main_Chain, Molecule_Shape,
Water_avgRMSD_All, Water_avgRMSD_BackBone, Desolvation_Free_Energy,
Water_3D_SASA, Water_3D_NPSA, Water_3D_PSA,
Hexane_avgRMSD_All, Hexane_avgRMSD_BackBone,
Hexane_3D_SASA, Hexane_3D_NPSA, Hexane_3D_PSA,
Water_RepFrame, Hexane_RepFrame, dedup_note,
strat_split_0, ..., strat_split_9
```

LOSO columns (`loso_Furukawa`, `loso_Wang`, `loso_Naylor`) listed in
`duplicated-peptides.md` as needing regeneration are NOT yet
regenerated in this output -- add when needed.

## Step 6 -- Per-source pair-graph PKLs

The training pipeline consumes per-source pair-graph PKLs (one per
source) in addition to the canonical CSV. Each PKL is built from the
canonical CSV by its source-specific builder and stores edges with
`(id_i, id_j, dis, n_pos_changed, events, pampa_i, pampa_j,
pampa_diff, zone, helm_connectivity, library_i, library_j)`.

Because the PKLs cache `pampa_i`, `pampa_j`, and `pampa_diff` from
the CSV, they must be rebuilt whenever step 4 changes (i.e., whenever
the WuXi corrections set is updated). The 5 builders read
`CSV_PATH = CycPeptMPDB-4D_postWuXi.csv` so they stay in sync with the
canonical CSV.

| source   | builder                                                | output PKL                |
| -------- | ------------------------------------------------------ | ------------------------- |
| Kelly    | `scripts/data_analysis/build_kelly_pair_graph.py`      | `kelly_pair_graph.pkl`    |
| Townsend | `scripts/data_analysis/build_townsend_pair_graph.py`   | `townsend_pair_graph.pkl` |
| Furukawa | `scripts/data_analysis/build_furukawa_pair_graph.py`   | `furukawa_pair_graph.pkl` |
| Naylor   | `scripts/data_analysis/build_naylor_pair_graph.py`     | `naylor_pair_graph.pkl`   |
| Wang     | `scripts/data_analysis/build_wang_pair_graph.py`       | `wang_pair_graph.pkl`     |

The current PKLs were rebuilt against the post-WuXi CSV; pairs
incident to IDs 5556 (Townsend) and 1820 (Furukawa) reflect the new
PAMPA values directly. Edge counts and graph topology are unchanged
from before WuXi (PAMPA values don't enter the distance / topology
computation).

Each PKL is filtered at `dis <= 3` by construction; the loader
applies a per-source `pair_dist_cutoff` (1, 2, or 3) at init to
restrict the edge pool further. See
[`peptide-pair-graph-summary.md`](peptide-pair-graph-summary.md)
(Connectivity by distance cutoff) and
[`../design/peptide-pair-distance.md`](../design/peptide-pair-distance.md)
for the distance rule and per-cutoff stats.

## Reproducibility

Steps 1-3 were applied prior to this writeup; backups
(`*.bak_before_pampa_norm`, `*.bak_before_dedup`) are preserved so
those steps can be re-derived if the input source ever changes.

Steps 4 + 5 are applied by:

```
scripts/data_analysis/regenerate_csv_post_wuxi.py
```

This reads `CycPeptMPDB-4D.csv` (post-dedup, 5,142 rows) and
`CycPeptMPDB-4D_WuXiFixed.csv`, applies the 2 selected WuXi
corrections, generates 10 stratified splits with SUI / force-train
rules, and writes `CycPeptMPDB-4D_postWuXi.csv`. Idempotent: re-running
produces the same splits since seeds 0..9 are fixed.

Step 6 is applied by re-running each of the 5
`build_<source>_pair_graph.py` scripts after the CSV changes. They
all read from `CycPeptMPDB-4D_postWuXi.csv`.

## See also

- [`duplicated-peptides.md`](duplicated-peptides.md) -- detailed dedup
  resolution applied in step 3.
- [`peptide-pair-graph-summary.md`](peptide-pair-graph-summary.md) --
  WuXi retest panel cross-reference and outlier audit that drives
  step 4's selective application.
- [`../design/peptide-pair-distance.md`](../design/peptide-pair-distance.md)
  -- pair-distance rule used by every per-source pair graph (which
  consume the canonical CSV from this pipeline).
- [`matched-molecular-pair-data-summary.md`](matched-molecular-pair-data-summary.md)
  -- legacy 7-category Hamming-1 view of the data (built from the
  same canonical CSV).
