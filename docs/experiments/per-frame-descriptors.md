# Per-Frame Descriptors

Per-frame molecular descriptors computed from MD trajectories for each molecule in CycPeptMPDB-4D.
All stored under `Data/CycPeptMPDB_4D/` with the structure `{env}_{descriptor}_iframe/{study}/{molecule}`.

## Overview

| Descriptor | Folders                           | File suffix     | Frames | Envs           |
|------------|-----------------------------------|-----------------|--------|----------------|
| SASA       | `{env}_sasa_iframe`               | (none)          | 100    | hexane, water  |
| HB         | `{env}_hb_iframe`                 | `_hb.xvg`       | 100    | hexane, water  |
| MM-PBSA    | `{env}_mmpbsa_iframe`             | `_100frames.dat`, `_avg.dat` | 100 | hexane, water |

Total: 5,160 molecules × 2 environments × 3 descriptors.

### Filename Convention

`{year}_{author}_{CycPeptMPDB_ID}-{Structurally_Unique_ID}[suffix]`

Examples:
- `2020_Townsend_3393-hexa_879` (SASA)
- `2021_Kelly_6423_hb.xvg` (HB)
- `2020_Townsend_2852-hexa_338_100frames.dat` (MM-PBSA)

The `CycPeptMPDB_ID` can be extracted via regex: split on `_` twice, then match leading digits from the third part.

---

## SASA (Solvent-Accessible Surface Area)

### Format

Space-delimited, no header, 100 rows per file.

| Column | Meaning                  | Verified against CSV |
|--------|--------------------------|----------------------|
| 1      | Frame label (`frame_N`)  | —                    |
| 2      | **SASA** (total)         | `{Env}_3D_SASA`      |
| 3      | **NPSA** (non-polar SA)  | `{Env}_3D_NPSA`      |
| 4      | **PSA** (polar SA)       | `{Env}_3D_PSA`       |
| 5      | Derived ratio            | not in CSV           |
| 6      | Derived ratio            | not in CSV           |
| 7      | Derived ratio            | not in CSV           |

### Verification

Averages of cols 2–4 across 100 frames were compared against `CycPeptMPDB-4D.csv` for all 10,318 files:

| Max abs error | Files  | Cumulative % |
|---------------|--------|--------------|
| <= 0.01       | 5,954  | 57.7%        |
| <= 0.05       | 8,879  | 86.1%        |
| <= 0.1        | 9,937  | 96.3%        |
| <= 0.5        | 10,304 | 99.9%        |

381 files with error > 0.1 are logged in `Data/CycPeptMPDB_4D/sasa_iframe_mismatches.csv`.
14 files with error > 0.5 are concentrated in Furukawa and Kelly studies — likely computed from a different frame sampling than the CSV averages.

### Auxiliary Task Recommendation

Predict **SASA** and **PSA** per frame (2 targets). NPSA = SASA − PSA, so it is redundant.

---

## HB (Hydrogen Bonds)

### Format

GROMACS `gmx hbond` output (`.xvg`), no header, 100 rows per file.

| Column | Meaning                                    | Value range            |
|--------|--------------------------------------------|------------------------|
| 1      | MD timestep                                | —                      |
| 2      | **Hydrogen bond count**                    | 0–5.5 (hex), 0–3.8 (wat) |
| 3      | Donor-acceptor pairs within distance cutoff | 3–33 (hex), 2–29 (wat) |

**Col 2 is the actual HB count.** Col 3 is the number of donor-acceptor pairs within the geometric cutoff — not real hydrogen bonds (values too high for intramolecular HBs).

### Cross-Environment Trends

- 86.9% of peptides have more HBs in hexane than water (mean diff = +0.79)
- Pearson r between hexane and water HB means: 0.512
- Hexane HBs correlate with peptide size (r = 0.413); water HBs less so (r = 0.139)

### Correlation with Permeability

| Feature                    | Pearson r vs PAMPA |
|----------------------------|--------------------|
| Hexane HB mean             | −0.142             |
| Water HB mean              | −0.114             |
| Diff (hexane − water)      | −0.073             |
| Hexane HB / monomer length | −0.152             |

ROC-AUC for HB diff predicting permeability (PAMPA > −6): **0.435** — worse than random. High HB diff (chameleon signal) is a weak **anti-predictor** of permeability at the population level, driven by size confound (large Lariats dominate the high-diff tail).

Full analysis with outlier tables: [`hydrogen-bond-analysis.md`](hydrogen-bond-analysis.md)
ROC and enrichment plot: [`hb_diff_permeability_roc.png`](hb_diff_permeability_roc.png)

### Auxiliary Task Recommendation

Predict **col 2 (HB count)** per frame. Col 3 (pairs within cutoff) is not meaningful as a target. Inter-molecular HBs depend on solvent positions the model cannot observe — only useful if the file contains intramolecular HBs.

---

## MM-PBSA (Molecular Mechanics Poisson-Boltzmann Surface Area)

### Format

Two file types per molecule per environment:

**`_100frames.dat`** — CSV with 2 header lines + 100 data rows.

| Column     | Meaning                         |
|------------|---------------------------------|
| Frame #    | Frame index (0–99)              |
| BOND       | Bond energy                     |
| ANGLE      | Angle energy                    |
| DIHED      | Dihedral energy                 |
| UB         | Urey-Bradley (always 0)         |
| IMP        | Improper (always 0)             |
| CMAP       | CMAP correction (always 0)      |
| VDWAALS    | van der Waals                   |
| EEL        | Electrostatic                   |
| 1-4 VDW    | 1-4 van der Waals               |
| 1-4 EEL    | 1-4 electrostatic               |
| EPB        | Poisson-Boltzmann solvation     |
| ENPOLAR    | Non-polar solvation             |
| EDISPER    | Dispersion solvation            |
| G gas      | Gas-phase free energy           |
| G solv     | Solvation free energy           |
| TOTAL      | G gas + G solv                  |

**`_avg.dat`** — Single-line summary: molecule ID, mean energy, std error, std error / sqrt(n).

### Radii Note

These per-frame files were computed with **mbondi2 radii (Onufriev, Bashford & Case, *Proteins* 2004)** (recommended). The CSV column `Desolvation_Free_Energy` was computed with default Bondi radii — the two are **not directly comparable**. The per-frame data is authoritative.

### Verification

- 103 lines is the norm (header + blank + 100 data rows)
- No CSV column to cross-validate against (different radii parameters)

### Auxiliary Task Recommendation

The full energy decomposition provides rich per-frame targets. Most relevant components for auxiliary prediction: **G solv**, **EPB**, **VDWAALS**. TOTAL includes bonded terms (BOND, ANGLE, DIHED) that are topology-dependent and less informative for learning geometric representations.

---

## Preprocessed Cache

All per-frame descriptors are saved in `data/per_frame_descriptors.pt` (43.8 MB).

- **5,101 molecules** with complete data across all 3 descriptors in both environments
- **7 features × 100 frames × 2 environments** per molecule
- Keyed by `CycPeptMPDB_ID` string for joining with the conformer cache
- `metadata` key documents each feature name, unit, and description

### Features

| Key        | Description                                                    |
|------------|----------------------------------------------------------------|
| `sasa`     | Solvent-Accessible Surface Area (nm²)                          |
| `psa`      | Polar Surface Area (nm²)                                       |
| `hb`       | Intramolecular hydrogen bond count                             |
| `da_pairs` | Intramolecular donor-acceptor pairs within distance cutoff     |
| `epb`      | Poisson-Boltzmann electrostatic solvation energy (kcal/mol)    |
| `vdwaals`  | Intramolecular van der Waals energy (kcal/mol)                 |
| `g_solv`   | Solvation free energy: EPB + ENPOLAR + EDISPER (kcal/mol)      |

---

## Sanity Check: RMSD vs Descriptor Variance

High RMSD (more conformational flexibility) should correlate with higher per-frame descriptor variance. Confirmed:

| Feature  | r(RMSD, std) hexane | r(RMSD, std) water |
|----------|---------------------|--------------------|
| SASA     | 0.570               | 0.585              |
| PSA      | 0.496               | 0.501              |
| G solv   | 0.529               | 0.498              |
| EPB      | 0.495               | 0.469              |
| VDWAALS  | 0.302               | 0.330              |
| DA pairs | 0.244               | 0.305              |
| HB       | 0.190               | 0.250              |

SASA, PSA, EPB, and G solv show strong correlations (r ~ 0.5–0.6). HB is weakest due to low dynamic range (integer counts 0–5).

---

## Sanity Check: Frame-to-Frame Smoothness

Consecutive frames from the same trajectory should not jump wildly. Verified by checking max frame-to-frame difference per molecule:

| Feature  | Mean jump (hex) | p99 max jump (hex) | p99 max jump (wat) |
|----------|-----------------|--------------------|--------------------|
| SASA     | 0.305           | 1.827              | 1.921              |
| PSA      | 0.118           | 0.741              | 0.828              |
| HB       | 0.610           | 4.000              | 4.000              |
| DA pairs | 1.084           | 8.000              | 8.000              |
| EPB      | 1.681           | 11.398             | 22.696             |
| VDWAALS  | 3.344           | 18.336             | 17.573             |
| G solv   | 1.922           | 13.379             | 24.506             |

No dramatic discontinuities. Molecules flagged at >5σ are just low-variance cases where a normal fluctuation exceeds the threshold.

---

## Sanity Check: Per-Frame Feature Variability

Coefficient of variation (CV = std/mean) measures whether features vary enough across frames to distinguish conformers:

| Feature  | Median CV (hexane) | Median CV (water) | Assessment |
|----------|--------------------|--------------------|------------|
| SASA     | 0.029              | 0.031              | Low — ~3% variation |
| NPSA     | 0.031              | 0.033              | Low — ~3%, similar to SASA |
| PSA      | 0.087              | 0.087              | Good — ~9% |
| HB       | 0.436              | 0.798              | High CV but integer-valued; 41/244 molecules have zero variance |
| DA pairs | 0.093              | 0.103              | Good — ~10% |
| EPB      | 0.062              | 0.080              | Moderate — 6–8% |
| VDWAALS  | 0.124              | 0.120              | Good — ~12% |
| G solv   | 0.148              | 0.140              | Good — ~15% |

### Why SASA has low CV but PSA does not

NPSA dominates SASA (~85% of total surface area). PSA is small in absolute terms but varies more in relative terms. Since SASA = NPSA + PSA, the PSA fluctuations are diluted by the large NPSA base. NPSA and PSA are **not** anti-correlated (median r ≈ 0) — they vary independently.

Swapping SASA → NPSA does not help (same low CV). PSA is the only surface area feature with meaningful relative variation.

---

## Data Quality Issues

### Resolved

Previously 5 short/empty files — all fixed by copying updated data from `/cluster/scratch`:
- water mmpbsa 2515, hexane sasa 2882, water sasa 6013, hexane hb 6352, hexane mmpbsa 6352

### Excluded

- **ID 1481 (Furukawa 1.9-28)**: hexane SASA file has 10 incomplete lines (frame label only, no data). Excluded from cache.

### Missing MMPBSA (58 Furukawa molecules)

- **40 missing both envs**: series 1.5, IDs 1294–1333 (1.5-01 to 1.5-40)
- **18 missing water only**: series 2.2/2.3, IDs 1579–1639

### Junk Files

Removed during rename: 49 junk files (`a`, `hb`, `out`, `em1.mdp`, etc.) and 36 empty study subdirectories. All descriptor folders are now flat.

### SASA Frame Ordering Bug (fixed 2026-04-02)

The SASA files use `frame_N` labels that sort lexicographically (1, 10, 100, 11, ...) not numerically. The initial `per_frame_descriptors.pt` stored `npsa` and `psa` in this wrong order, causing misaligned aux targets when merged with the conformer cache. Fixed by reordering on the numeric frame index. See `docs/code/bugs.md` for details.

### File Naming Convention

Unified to match PDB trajectory naming: `{year}_{author}_{CycPeptMPDB_ID}_{descriptor}.dat`

Examples: `2015_Wang_1045_sasa.dat`, `2015_Wang_1045_hb.dat`, `2015_Wang_1045_mmpbsa.dat`, `2015_Wang_1045_mmpbsa_avg.dat`

### SASA Mismatches

381 files with per-frame average deviating > 0.1 from CSV value, likely due to different frame sampling. See `Data/CycPeptMPDB_4D/sasa_iframe_mismatches.csv`.
