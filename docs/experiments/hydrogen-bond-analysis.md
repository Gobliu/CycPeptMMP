# Hydrogen Bond Per-Frame Analysis

## Data Source

Per-frame hydrogen bond counts from MD trajectories (GROMACS `gmx hbond`), stored in:
- `Data/CycPeptMPDB_4D/{hexane,water}_hb_iframe/{study}/{molecule}_hb.xvg`
- 100 frames per file, 3 columns: timestep, hydrogen bonds, donor-acceptor pairs within cutoff
- 5,160 unique molecules x 2 environments = 10,320 valid files (+ 16 junk files per env)
- No corresponding column in `CycPeptMPDB-4D.csv`

## Column Interpretation

| Column | Meaning                                     | Range (hexane)          | Range (water)          |
|--------|---------------------------------------------|-------------------------|------------------------|
| 1      | MD timestep                                 | —                       | —                      |
| 2      | **Hydrogen bonds** (actual HB count)        | 0–5.5, mean 1.56        | 0–3.8, mean 0.77       |
| 3      | Donor-acceptor pairs within distance cutoff | 3–33, mean 11.57        | 2–29, mean 10.70       |

Col 2 is the actual HB count. Col 3 is the number of donor-acceptor pairs within the geometric cutoff — not real hydrogen bonds (values are unreasonably high for intramolecular HBs). **Only col 2 is used in this analysis.**

## Cross-Environment Trends

- **86.9%** of peptides have more HBs in hexane than water (mean diff = +0.79)
- This is expected: non-polar solvent drives peptides to bury polar groups internally
- **Pearson r = 0.512** between hexane and water HB means — moderate correlation, less dominated by molecule identity than the pairs column
- Diff (hex - water): mean = 0.79, median = 0.68, std = 0.79

### Correlation with peptide size

| Feature              | Pearson r vs Monomer_Length |
|----------------------|-----------------------------|
| Hexane HB mean       | 0.413                       |
| Water HB mean        | 0.139                       |

Hexane HBs scale with size; water HBs are less size-dependent.

## Correlation with Permeability (PAMPA)

| Feature                          | Pearson r vs PAMPA |
|----------------------------------|--------------------|
| Hexane HB mean                   | -0.142             |
| Water HB mean                    | -0.114             |
| Diff (hexane - water)            | -0.073             |
| Hexane HB / monomer length       | -0.152             |
| Water HB / monomer length        | -0.112             |
| Diff / monomer length            | -0.071             |

Weak negative correlations across the board. More HBs = slightly less permeable.

### PAMPA by HB Diff Quartile

| Quartile             | Diff range       | PAMPA mean | PAMPA median | Permeable (PAMPA > -6) |
|----------------------|------------------|------------|--------------|------------------------|
| Q1 (more in water)   | [-2.04, 0.23]    | -6.012     | -5.660       | 66.4%                  |
| Q2                   | [0.23, 0.68]     | -5.870     | -5.640       | 72.3%                  |
| Q3                   | [0.68, 1.25]     | -5.910     | -5.720       | 68.4%                  |
| Q4 (more in hexane)  | [1.25, 4.55]     | -6.157     | -5.940       | 53.0%                  |

### Permeability Breakdown (cutoff: PAMPA > -6)

| Group                              | Permeable | Total | Fraction |
|------------------------------------|-----------|-------|----------|
| High outliers (chameleon)          | 81        | 209   | 38.8%    |
| Low outliers (more HB in water)    | 33        | 49    | 67.3%    |
| Normal (within 2sigma)                 | 3,243     | 4,902 | 66.2%    |
| All molecules                      | 3,357     | 5,160 | 65.1%    |

High outliers (chameleon-like) are significantly **less permeable** than the population. Q4 also has the lowest permeable fraction. The chameleon effect measured by HB diff does not predict higher permeability at the population level — these extreme HB-switchers tend to be large peptides (10-mer Lariats) that are inherently less permeable.

## Outlier Definition

Outliers are defined as molecules where the HB diff (hexane - water) exceeds 2 standard deviations from the mean:
- **Mean diff = 0.79, std = 0.79**
- **High threshold (chameleon, more HBs in hexane): > 2.36**
- **Low threshold (more HBs in water): < -0.78**

## High Outliers — More HBs in Hexane (209 molecules)

These are potential chameleon peptides that form significantly more hydrogen bonds in hexane.

| ID   | Source          | UID                   | Length | Shape  | PAMPA  | Hex mean | Hex std | Wat mean | Wat std | Diff  |
|------|-----------------|---------------------- |--------|--------|--------|----------|---------|----------|---------|-------|
| 6872 | 2021_Kelly      | 6872                  | 10     | Lariat | -5.18  | 4.8      | 0.88    | 0.3      | 0.50    | +4.5  |
| 5871 | 2021_Kelly      | 5871                  | 10     | Lariat | -6.66  | 4.4      | 0.77    | 0.3      | 0.61    | +4.1  |
| 6322 | 2021_Kelly      | 6322                  | 10     | Lariat | -7.10  | 5.2      | 0.76    | 1.1      | 1.10    | +4.1  |
| 6482 | 2021_Kelly      | 6482                  | 10     | Lariat | -7.26  | 4.3      | 0.75    | 0.3      | 0.49    | +3.9  |
| 6279 | 2021_Kelly      | 6279                  | 10     | Lariat | -5.34  | 4.1      | 0.74    | 0.2      | 0.45    | +3.9  |
| 5964 | 2021_Kelly      | 5964                  | 10     | Lariat | -6.72  | 4.3      | 0.70    | 0.5      | 0.63    | +3.8  |
| 6398 | 2021_Kelly      | 6398                  | 10     | Lariat | -7.01  | 4.0      | 0.89    | 0.2      | 0.39    | +3.8  |
| 5852 | 2021_Kelly      | 5852                  | 10     | Lariat | -6.82  | 5.4      | 0.74    | 1.6      | 0.97    | +3.8  |
| 5870 | 2021_Kelly      | 5870                  | 10     | Lariat | -6.64  | 4.3      | 0.85    | 0.6      | 0.58    | +3.8  |
| 6995 | 2021_Kelly      | 6995                  | 10     | Lariat | -7.32  | 4.0      | 1.22    | 0.2      | 0.53    | +3.7  |
| 6881 | 2021_Kelly      | 6881                  | 10     | Lariat | -5.28  | 4.0      | 0.70    | 0.3      | 0.44    | +3.7  |
| 6039 | 2021_Kelly      | 6039                  | 10     | Lariat | -6.59  | 4.0      | 0.91    | 0.3      | 0.46    | +3.7  |
| 5766 | 2021_Kelly      | 5766                  | 10     | Lariat | -7.68  | 4.0      | 0.85    | 0.4      | 0.49    | +3.7  |
| 6912 | 2021_Kelly      | 6912                  | 10     | Lariat | -5.41  | 4.7      | 0.77    | 1.1      | 0.64    | +3.6  |
| 6658 | 2021_Kelly      | 6658                  | 10     | Lariat | -7.33  | 4.5      | 0.72    | 1.0      | 0.42    | +3.6  |
| 2897 | 2020_Townsend   | 2897                  | 6      | Circle | -10.00 | 4.2      | 1.00    | 0.7      | 0.58    | +3.5  |
| 6489 | 2021_Kelly      | 6489                  | 10     | Lariat | -6.89  | 3.5      | 0.78    | 0.0      | 0.14    | +3.5  |
| 5780 | 2021_Kelly      | 5780                  | 10     | Lariat | -7.16  | 3.9      | 0.86    | 0.5      | 0.64    | +3.4  |
| 6907 | 2021_Kelly      | 6907                  | 10     | Lariat | -6.16  | 4.2      | 0.74    | 0.8      | 0.63    | +3.4  |
| 5698 | 2021_Kelly      | 5698                  | 10     | Lariat | -5.49  | 3.7      | 0.81    | 0.4      | 0.54    | +3.3  |
| 6860 | 2021_Kelly      | 6860                  | 10     | Lariat | -4.89  | 4.0      | 0.88    | 0.7      | 0.87    | +3.3  |
| 6791 | 2021_Kelly      | 6791                  | 10     | Lariat | -6.10  | 3.4      | 0.65    | 0.1      | 0.37    | +3.3  |
| 1080 | 2015_Wang       | 1080                  | 6      | Circle | -7.70  | 3.6      | 1.17    | 0.3      | 0.55    | +3.3  |
| 6958 | 2021_Kelly      | 6958                  | 10     | Lariat | -6.13  | 4.0      | 0.85    | 0.7      | 0.66    | +3.3  |
| 6889 | 2021_Kelly      | 6889                  | 10     | Lariat | -6.68  | 5.5      | 0.64    | 2.2      | 0.86    | +3.3  |
| 6597 | 2021_Kelly      | 6597                  | 10     | Lariat | -6.31  | 3.8      | 0.45    | 0.5      | 0.61    | +3.3  |
| 3816 | 2020_Townsend   | 3816                  | 7      | Circle | -6.37  | 3.3      | 0.69    | 0.0      | 0.17    | +3.3  |
| 6901 | 2021_Kelly      | 6901                  | 10     | Lariat | -5.95  | 4.9      | 0.65    | 1.6      | 0.89    | +3.3  |
| 3745 | 2020_Townsend   | 3745                  | 7      | Circle | -5.90  | 3.2      | 0.74    | 0.0      | 0.10    | +3.2  |
| 6543 | 2021_Kelly      | 6543                  | 10     | Lariat | -6.31  | 4.4      | 0.76    | 1.2      | 0.86    | +3.2  |

(Showing top 30 by diff. Full list: 209 molecules with diff > +2.36.)

## Low Outliers — More HBs in Water (49 molecules)

These peptides form more hydrogen bonds in water than hexane — the opposite of the typical trend.

| ID   | Source          | UID                   | Length | Shape  | PAMPA  | Hex mean | Hex std | Wat mean | Wat std | Diff  |
|------|-----------------|---------------------- |--------|--------|--------|----------|---------|----------|---------|-------|
| 3132 | 2020_Townsend   | 3132                  | 6      | Circle | -5.93  | 0.4      | 0.54    | 2.5      | 0.89    | -2.0  |
| 2638 | 2020_Townsend   | 2638                  | 6      | Circle | -5.57  | 0.3      | 0.69    | 2.0      | 0.90    | -1.7  |
| 5537 | 2020_Townsend   | 5537                  | 7      | Circle | -10.00 | 0.1      | 0.26    | 1.6      | 0.73    | -1.5  |
| 3358 | 2020_Townsend   | 3358                  | 6      | Circle | -4.81  | 0.0      | 0.00    | 1.5      | 0.63    | -1.5  |
| 2688 | 2020_Townsend   | 2688                  | 6      | Circle | -5.54  | 0.3      | 0.63    | 1.8      | 0.94    | -1.5  |
| 5338 | 2020_Townsend   | 5338                  | 7      | Circle | -5.61  | 0.2      | 0.37    | 1.6      | 0.62    | -1.4  |
| 3099 | 2020_Townsend   | 3099                  | 6      | Circle | -6.27  | 0.4      | 0.51    | 1.7      | 0.99    | -1.3  |
| 2634 | 2020_Townsend   | 2634                  | 6      | Circle | -5.10  | 0.4      | 0.59    | 1.6      | 0.72    | -1.3  |
| 3045 | 2020_Townsend   | 3045                  | 6      | Circle | -6.21  | 0.7      | 0.65    | 1.9      | 0.55    | -1.3  |
| 6467 | 2021_Kelly      | 6467                  | 10     | Lariat | -6.10  | 0.4      | 0.49    | 1.6      | 0.60    | -1.2  |
| 2563 | 2020_Townsend   | 2563                  | 6      | Circle | -5.63  | 0.0      | 0.14    | 1.2      | 0.82    | -1.2  |
| 3793 | 2020_Townsend   | 3793                  | 7      | Circle | -6.36  | 0.7      | 0.61    | 1.9      | 0.82    | -1.2  |
| 1090 | 2015_Wang       | 1090                  | 6      | Circle | -10.00 | 0.0      | 0.14    | 1.2      | 0.52    | -1.2  |
| 2558 | 2020_Townsend   | 2558                  | 6      | Circle | -5.51  | 1.7      | 0.58    | 2.9      | 0.92    | -1.1  |
| 4029 | 2020_Townsend   | 4029                  | 7      | Circle | -6.09  | 0.1      | 0.35    | 1.2      | 0.49    | -1.1  |
| 1745 | 2016_Furukawa   | 1745                  | 6      | Circle | -4.97  | 0.0      | 0.17    | 1.1      | 0.77    | -1.1  |
| 2571 | 2020_Townsend   | 2571                  | 6      | Circle | -5.13  | 0.8      | 0.64    | 1.9      | 0.41    | -1.1  |
| 2561 | 2020_Townsend   | 2561                  | 6      | Circle | -5.38  | 0.3      | 0.54    | 1.3      | 0.70    | -1.0  |
| 3070 | 2020_Townsend   | 3070                  | 6      | Circle | -4.89  | 1.0      | 0.26    | 2.0      | 0.95    | -1.0  |
| 2654 | 2020_Townsend   | 2654                  | 6      | Circle | -5.57  | 0.2      | 0.44    | 1.2      | 0.54    | -1.0  |
| 1369 | 2016_Furukawa   | 1369                  | 6      | Circle | -8.45  | 0.3      | 0.48    | 1.2      | 0.70    | -1.0  |
| 4532 | 2020_Townsend   | 4532                  | 7      | Circle | -6.70  | 1.7      | 0.81    | 2.7      | 0.53    | -0.9  |
| 5522 | 2020_Townsend   | 5522                  | 7      | Circle | -6.98  | 1.0      | 0.75    | 1.9      | 1.16    | -0.9  |
| 2745 | 2020_Townsend   | 2745                  | 6      | Circle | -6.09  | 1.9      | 0.69    | 2.8      | 0.94    | -0.9  |
| 5033 | 2020_Townsend   | 5033                  | 7      | Circle | -5.51  | 0.4      | 0.51    | 1.3      | 0.73    | -0.9  |
| 1615 | 2016_Furukawa   | 1615                  | 6      | Circle | -5.14  | 0.0      | 0.14    | 0.9      | 0.51    | -0.9  |
| 6722 | 2021_Kelly      | 6722                  | 10     | Lariat | -5.96  | 1.0      | 0.53    | 1.9      | 0.37    | -0.9  |
| 3352 | 2020_Townsend   | 3352                  | 6      | Circle | -4.85  | 0.1      | 0.29    | 1.0      | 0.67    | -0.9  |
| 3759 | 2020_Townsend   | 3759                  | 7      | Circle | -5.87  | 0.0      | 0.20    | 0.9      | 0.26    | -0.9  |
| 3916 | 2020_Townsend   | 3916                  | 7      | Circle | -6.11  | 1.0      | 0.39    | 1.9      | 0.61    | -0.9  |
| 3470 | 2020_Townsend   | 3470                  | 6      | Circle | -5.53  | 0.6      | 0.49    | 1.5      | 0.69    | -0.9  |
| 4107 | 2020_Townsend   | 4107                  | 7      | Circle | -5.38  | 1.2      | 0.55    | 2.1      | 0.75    | -0.9  |
| 4891 | 2020_Townsend   | 4891                  | 7      | Circle | -6.45  | 1.4      | 0.67    | 2.3      | 0.78    | -0.9  |
| 3561 | 2020_Townsend   | 3561                  | 6      | Circle | -5.66  | 0.0      | 0.14    | 0.9      | 0.34    | -0.8  |
| 4800 | 2020_Townsend   | 4800                  | 7      | Circle | -5.92  | 0.8      | 0.78    | 1.7      | 0.54    | -0.8  |
| 3648 | 2020_Townsend   | 3648                  | 7      | Circle | -10.00 | 0.5      | 0.61    | 1.3      | 0.56    | -0.8  |
| 4159 | 2020_Townsend   | 4159                  | 7      | Circle | -5.79  | 0.3      | 0.47    | 1.1      | 0.63    | -0.8  |
| 5493 | 2020_Townsend   | 5493                  | 7      | Circle | -6.49  | 1.7      | 0.74    | 2.6      | 0.54    | -0.8  |
| 3769 | 2020_Townsend   | 3769                  | 7      | Circle | -5.61  | 0.0      | 0.10    | 0.8      | 0.37    | -0.8  |
| 3318 | 2020_Townsend   | 3318                  | 6      | Circle | -5.71  | 0.0      | 0.00    | 0.8      | 0.38    | -0.8  |
| 1218 | 2016_Furukawa   | 1218                  | 6      | Circle | -6.26  | 0.2      | 0.37    | 1.0      | 0.78    | -0.8  |
| 3348 | 2020_Townsend   | 3348                  | 6      | Circle | -4.96  | 0.4      | 0.60    | 1.2      | 0.63    | -0.8  |
| 2829 | 2020_Townsend   | 2829                  | 6      | Circle | -4.97  | 0.0      | 0.00    | 0.8      | 0.41    | -0.8  |
| 2742 | 2020_Townsend   | 2742                  | 6      | Circle | -4.87  | 0.0      | 0.10    | 0.8      | 0.38    | -0.8  |
| 3593 | 2020_Townsend   | 3593                  | 7      | Circle | -5.46  | 1.3      | 0.45    | 2.1      | 0.84    | -0.8  |
| 1484 | 2016_Furukawa   | 1484                  | 6      | Circle | -5.64  | 0.4      | 0.51    | 1.2      | 0.73    | -0.8  |
| 1755 | 2016_Furukawa   | 1755                  | 6      | Circle | -5.30  | 0.3      | 0.49    | 1.1      | 0.70    | -0.8  |
| 3301 | 2020_Townsend   | 3301                  | 6      | Circle | -4.76  | 0.0      | 0.00    | 0.8      | 0.40    | -0.8  |
| 3322 | 2020_Townsend   | 3322                  | 6      | Circle | -5.49  | 1.0      | 0.67    | 1.8      | 0.56    | -0.8  |

## Notable Patterns

- **High outliers are dominated by Kelly 10-mer Lariats** — large peptides with flexible tails that can rearrange extensively in hexane
- **Low outliers are almost entirely small Circles** (6–7 mers from Townsend/Furukawa) — these form very few HBs overall (0–2), so the reversed trend may reflect low signal-to-noise rather than meaningful biology
- *** (41% permeable vs 65% baseline at PAMPA > -6 cutoff), contradicting the simple chameleon hypothesis at the population level
- The size confound is likely the driver: large peptides have more HBs to rearrange (producing extreme diffs) but are inherently less permeable
- The chameleon effect's relationship to permeability likely depends on additional structural factors not captured by HB count alone
