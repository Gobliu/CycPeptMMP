# Hydrogen Bond Per-Frame Analysis

## Data Source

Per-frame intramolecular hydrogen bond counts from MD trajectories, stored in:
- `Data/CycPeptMPDB_4D/{hexane,water}_hb_iframe/{study}/{molecule}_hb.xvg`
- 100 frames per file, 3 columns: timestep, inter-molecular HB, intra-molecular HB
- 5,160 unique molecules × 2 environments = 10,320 valid files (+ 16 junk files per env)
- No corresponding column in `CycPeptMPDB-4D.csv`

## Column Interpretation

| Column | Meaning                                | Range (hexane)          | Range (water)          |
|--------|----------------------------------------|-------------------------|------------------------|
| 1      | MD timestep                            | —                       | —                      |
| 2      | Inter-molecular HBs (peptide–solvent)  | 0–7, mean 1.56          | 0–6, mean 0.77         |
| 3      | Intra-molecular HBs (within peptide)   | 2–38, mean 11.57        | 2–34, mean 10.70       |

Inter-molecular HBs depend on solvent molecule positions, which the GNN backbone cannot observe. Only **intra-molecular HBs** (col 3) are relevant as auxiliary targets.

## Cross-Environment Trends

- **74.0%** of peptides have more intra-HBs in hexane than water (mean diff = +0.87)
- This is expected: non-polar solvent drives peptides to bury polar groups internally
- **Pearson r = 0.949** between hexane and water intra-HB means — most signal is molecule identity (size/sequence)
- Frame-to-frame std is similar across envs (~1.0)

## Correlation with Permeability (PAMPA)

| Feature                                | Pearson r vs PAMPA |
|----------------------------------------|--------------------|
| Hexane intra-HB mean                   | −0.204             |
| Water intra-HB mean                    | −0.200             |
| Diff (hexane − water)                  | −0.068             |
| Hexane intra-HB / monomer length       | −0.234             |
| Water intra-HB / monomer length        | −0.231             |
| Diff / monomer length                  | −0.070             |

Raw intra-HB correlates with monomer length (r ≈ 0.50), confounding the permeability signal. Normalizing by length slightly improves single-env correlations but the cross-env diff remains weak globally.

### PAMPA by Intra-HB Diff Quartile

| Quartile             | Diff range    | PAMPA mean | PAMPA median | Permeable (PAMPA > −6) |
|----------------------|---------------|------------|--------------|------------------------|
| Q1 (more in water)   | [−5.2, 0.0]  | −5.991     | −5.680       | 67.0%                  |
| Q2                   | [0.0, 0.6]   | −5.919     | −5.670       | 67.4%                  |
| Q3                   | [0.6, 1.6]   | −5.902     | −5.710       | 69.5%                  |
| Q4 (more in hexane)  | [1.6, 9.8]   | −6.138     | −5.900       | 56.3%                  |

### Permeability Breakdown (cutoff: PAMPA > −6)

| Group                              | Permeable | Total | Fraction |
|------------------------------------|-----------|-------|----------|
| High outliers (chameleon)          | 98        | 237   | 41.4%    |
| Low outliers (more HB in water)    | 30        | 73    | 41.1%    |
| Normal (within 2σ)                 | 3,229     | 4,850 | 66.6%    |
| All molecules                      | 3,357     | 5,160 | 65.1%    |

Both outlier groups are significantly **less permeable** than the population average. Q4 (most chameleon-like) also has the lowest permeable fraction. The chameleon effect measured by intra-HB diff does not predict higher permeability at the population level — these extreme HB-switchers tend to be less permeable, likely because they are dominated by large peptides (10-mer Lariats) that are inherently less permeable regardless of conformational flexibility.

## Outlier Definition

Outliers are defined as molecules where the intra-HB diff (hexane − water) exceeds 2 standard deviations from the mean:
- **Mean diff = 0.87, std = 1.50**
- **High threshold (chameleon, more intra-HB in hexane): > 3.88**
- **Low threshold (more intra-HB in water): < −2.14**

## High Outliers — More Intra-HB in Hexane (237 molecules)

These are potential chameleon peptides that form significantly more internal hydrogen bonds in hexane.

| ID   | Source          | UID  | Length | Shape  | PAMPA  | Hex mean | Hex std | Wat mean | Wat std | Diff |
|------|-----------------|------|--------|--------|--------|----------|---------|----------|---------|------|
| 6423 | 2021_Kelly      | 6423 | 10     | Lariat | −7.21  | 28.4     | 1.91    | 18.7     | 2.22    | +9.8 |
| 6854 | 2021_Kelly      | 6854 | 10     | Lariat | −6.33  | 28.8     | 1.85    | 20.0     | 1.77    | +8.8 |
| 6495 | 2021_Kelly      | 6495 | 10     | Lariat | −5.13  | 24.5     | 1.67    | 16.0     | 1.46    | +8.5 |
| 6341 | 2021_Kelly      | 6341 | 10     | Lariat | −5.93  | 24.5     | 1.41    | 16.5     | 1.09    | +8.1 |
| 6039 | 2021_Kelly      | 6039 | 10     | Lariat | −6.59  | 24.2     | 1.42    | 16.2     | 1.64    | +8.0 |
| 1069 | 2015_Wang       | 1069 | 6      | Circle | −6.55  | 22.6     | 1.33    | 14.6     | 1.40    | +7.9 |
| 3816 | 2020_Townsend   | 3816 | 7      | Circle | −6.37  | 20.8     | 1.17    | 13.2     | 1.27    | +7.6 |
| 5766 | 2021_Kelly      | 5766 | 10     | Lariat | −7.68  | 22.3     | 1.20    | 14.7     | 1.16    | +7.5 |
| 2840 | 2020_Townsend   | 2840 | 6      | Circle | −6.39  | 21.4     | 1.35    | 14.1     | 1.45    | +7.3 |
| 6549 | 2021_Kelly      | 6549 | 10     | Lariat | −5.37  | 19.7     | 1.53    | 12.5     | 1.28    | +7.2 |
| 6054 | 2021_Kelly      | 6054 | 10     | Lariat | −6.67  | 25.6     | 1.83    | 18.5     | 1.75    | +7.1 |
| 6135 | 2021_Kelly      | 6135 | 10     | Lariat | −6.44  | 26.8     | 1.63    | 19.8     | 2.33    | +7.0 |
| 6912 | 2021_Kelly      | 6912 | 10     | Lariat | −5.41  | 27.9     | 1.54    | 20.9     | 1.31    | +7.0 |
| 6322 | 2021_Kelly      | 6322 | 10     | Lariat | −7.10  | 25.9     | 1.58    | 19.1     | 2.62    | +6.8 |
| 6107 | 2021_Kelly      | 6107 | 10     | Lariat | −6.96  | 28.1     | 1.63    | 21.4     | 1.71    | +6.7 |
| 5397 | 2020_Townsend   | 5397 | 7      | Circle | −5.57  | 18.9     | 1.53    | 12.2     | 1.46    | +6.6 |
| 2932 | 2020_Townsend   | 2932 | 6      | Circle | −6.22  | 19.9     | 1.66    | 13.3     | 1.67    | +6.6 |
| 6485 | 2021_Kelly      | 6485 | 10     | Lariat | −6.45  | 23.3     | 1.42    | 16.7     | 1.48    | +6.6 |
| 6482 | 2021_Kelly      | 6482 | 10     | Lariat | −7.26  | 24.9     | 1.32    | 18.4     | 1.14    | +6.6 |
| 3669 | 2020_Townsend   | 3669 | 7      | Circle | −6.34  | 16.8     | 1.41    | 10.2     | 1.10    | +6.5 |
| 6258 | 2021_Kelly      | 6258 | 10     | Lariat | −6.70  | 27.1     | 2.03    | 20.6     | 1.57    | +6.5 |
| 3661 | 2020_Townsend   | 3661 | 7      | Circle | −6.06  | 16.9     | 1.51    | 10.4     | 0.87    | +6.4 |
| 3827 | 2020_Townsend   | 3827 | 7      | Circle | −5.89  | 17.3     | 1.30    | 11.0     | 0.89    | +6.3 |
| 6415 | 2021_Kelly      | 6415 | 10     | Lariat | −6.97  | 25.8     | 2.13    | 19.4     | 2.28    | +6.3 |
| 3766 | 2020_Townsend   | 3766 | 7      | Circle | −6.69  | 15.3     | 1.01    | 9.0      | 1.17    | +6.3 |
| 6110 | 2021_Kelly      | 6110 | 10     | Lariat | −7.11  | 21.9     | 2.64    | 15.7     | 1.73    | +6.2 |
| 6141 | 2021_Kelly      | 6141 | 10     | Lariat | −5.67  | 23.7     | 1.58    | 17.4     | 1.94    | +6.2 |
| 5878 | 2021_Kelly      | 5878 | 10     | Lariat | −5.78  | 19.3     | 1.68    | 13.2     | 1.01    | +6.2 |
| 3578 | 2020_Townsend   | 3578 | 7      | Circle | −6.26  | 17.9     | 1.14    | 11.8     | 2.51    | +6.1 |
| 6282 | 2021_Kelly      | 6282 | 10     | Lariat | −5.67  | 17.9     | 1.06    | 11.8     | 1.52    | +6.1 |
| 6262 | 2021_Kelly      | 6262 | 10     | Lariat | −5.24  | 21.8     | 2.25    | 15.8     | 1.52    | +6.0 |
| 6875 | 2021_Kelly      | 6875 | 10     | Lariat | −5.96  | 20.6     | 1.16    | 14.6     | 1.41    | +6.0 |
| 6756 | 2021_Kelly      | 6756 | 10     | Lariat | −6.38  | 21.3     | 1.25    | 15.3     | 1.56    | +6.0 |
| 6398 | 2021_Kelly      | 6398 | 10     | Lariat | −7.01  | 23.4     | 2.39    | 17.3     | 1.49    | +6.0 |
| 5467 | 2020_Townsend   | 5467 | 7      | Circle | −6.40  | 16.0     | 1.39    | 10.1     | 0.94    | +6.0 |
| 5195 | 2020_Townsend   | 5195 | 7      | Circle | −5.33  | 14.9     | 1.28    | 9.0      | 0.97    | +5.9 |
| 3826 | 2020_Townsend   | 3826 | 7      | Circle | −6.54  | 17.0     | 1.38    | 11.2     | 0.95    | +5.9 |
| 3668 | 2020_Townsend   | 3668 | 7      | Circle | −6.28  | 16.5     | 1.40    | 10.8     | 1.47    | +5.8 |
| 5037 | 2020_Townsend   | 5037 | 7      | Circle | −6.07  | 16.7     | 1.72    | 10.9     | 0.87    | +5.7 |
| 3413 | 2020_Townsend   | 3413 | 6      | Circle | −10.00 | 16.1     | 1.12    | 10.3     | 1.26    | +5.7 |
| 4477 | 2020_Townsend   | 4477 | 7      | Circle | −6.69  | 19.8     | 1.33    | 14.1     | 1.68    | +5.7 |
| 1080 | 2015_Wang       | 1080 | 6      | Circle | −7.70  | 22.8     | 1.56    | 17.1     | 2.03    | +5.7 |
| 3906 | 2020_Townsend   | 3906 | 7      | Circle | −4.00  | 16.6     | 1.17    | 10.9     | 1.39    | +5.7 |
| 4484 | 2020_Townsend   | 4484 | 7      | Circle | −6.28  | 17.8     | 1.37    | 12.1     | 1.33    | +5.7 |
| 6316 | 2021_Kelly      | 6316 | 10     | Lariat | −6.09  | 20.4     | 2.37    | 14.7     | 1.49    | +5.7 |
| 6906 | 2021_Kelly      | 6906 | 10     | Lariat | −5.07  | 25.2     | 1.75    | 19.6     | 1.47    | +5.6 |
| 5014 | 2020_Townsend   | 5014 | 7      | Circle | −5.95  | 14.1     | 1.17    | 8.4      | 1.15    | +5.6 |
| 1079 | 2015_Wang       | 1079 | 6      | Circle | −7.15  | 20.5     | 1.21    | 14.9     | 1.88    | +5.6 |
| 6899 | 2021_Kelly      | 6899 | 10     | Lariat | −6.65  | 32.2     | 1.93    | 26.6     | 2.02    | +5.6 |

(Full list: 237 molecules. Showing top 50 by diff. Remaining molecules have diff between +3.9 and +5.6.)

## Low Outliers — More Intra-HB in Water (73 molecules)

These peptides form more internal hydrogen bonds in water than hexane — the opposite of the typical trend.

| ID   | Source          | UID  | Length | Shape  | PAMPA  | Hex mean | Hex std | Wat mean | Wat std | Diff |
|------|-----------------|------|--------|--------|--------|----------|---------|----------|---------|------|
| 6057 | 2021_Kelly      | 6057 | 10     | Lariat | −6.16  | 16.9     | 1.25    | 22.1     | 1.67    | −5.2 |
| 6544 | 2021_Kelly      | 6544 | 10     | Lariat | −6.57  | 21.2     | 1.29    | 25.4     | 2.12    | −4.2 |
| 3132 | 2020_Townsend   | 3132 | 6      | Circle | −5.93  | 13.1     | 0.83    | 17.2     | 1.22    | −4.1 |
| 4565 | 2020_Townsend   | 4565 | 7      | Circle | −6.26  | 12.1     | 0.80    | 15.9     | 1.25    | −3.8 |
| 6505 | 2021_Kelly      | 6505 | 10     | Lariat | −5.93  | 17.3     | 1.36    | 21.0     | 1.52    | −3.7 |
| 6313 | 2021_Kelly      | 6313 | 10     | Lariat | −6.04  | 15.6     | 1.45    | 19.3     | 1.56    | −3.7 |
| 4528 | 2020_Townsend   | 4528 | 7      | Circle | −6.32  | 8.4      | 0.80    | 12.0     | 0.78    | −3.6 |
| 2563 | 2020_Townsend   | 2563 | 6      | Circle | −5.63  | 7.7      | 1.24    | 11.2     | 0.97    | −3.5 |
| 5670 | 2021_Kelly      | 5670 | 10     | Lariat | −6.82  | 15.7     | 1.19    | 19.1     | 1.71    | −3.5 |
| 4959 | 2020_Townsend   | 4959 | 7      | Circle | −6.30  | 8.7      | 0.74    | 12.0     | 1.09    | −3.3 |
| 5537 | 2020_Townsend   | 5537 | 7      | Circle | −10.00 | 11.3     | 0.93    | 14.6     | 0.94    | −3.3 |
| 6698 | 2021_Kelly      | 6698 | 10     | Lariat | −6.89  | 20.3     | 1.70    | 23.5     | 1.75    | −3.2 |
| 4997 | 2020_Townsend   | 4997 | 7      | Circle | −5.85  | 14.4     | 1.23    | 17.6     | 1.08    | −3.1 |
| 5161 | 2020_Townsend   | 5161 | 7      | Circle | −5.87  | 7.7      | 0.74    | 10.8     | 1.35    | −3.1 |
| 3942 | 2020_Townsend   | 3942 | 7      | Circle | −5.50  | 5.8      | 0.77    | 8.9      | 1.08    | −3.1 |
| 6477 | 2021_Kelly      | 6477 | 10     | Lariat | −5.90  | 17.8     | 1.38    | 20.9     | 1.53    | −3.1 |
| 4563 | 2020_Townsend   | 4563 | 7      | Circle | −10.00 | 16.0     | 1.29    | 19.1     | 1.49    | −3.1 |
| 5426 | 2020_Townsend   | 5426 | 7      | Circle | −10.00 | 4.2      | 0.52    | 7.1      | 0.49    | −3.0 |
| 5819 | 2021_Kelly      | 5819 | 10     | Lariat | −6.54  | 10.0     | 0.57    | 13.0     | 1.26    | −3.0 |
| 5879 | 2021_Kelly      | 5879 | 10     | Lariat | −6.12  | 16.5     | 1.66    | 19.4     | 1.39    | −3.0 |
| 2601 | 2020_Townsend   | 2601 | 6      | Circle | −5.26  | 10.9     | 1.03    | 13.8     | 1.02    | −2.9 |
| 6257 | 2021_Kelly      | 6257 | 10     | Lariat | −5.76  | 9.5      | 0.98    | 12.4     | 0.97    | −2.9 |
| 5041 | 2020_Townsend   | 5041 | 7      | Circle | −6.27  | 10.6     | 0.92    | 13.5     | 1.12    | −2.9 |
| 3036 | 2020_Townsend   | 3036 | 6      | Circle | −10.00 | 13.6     | 1.00    | 16.4     | 1.72    | −2.9 |
| 4159 | 2020_Townsend   | 4159 | 7      | Circle | −5.79  | 8.9      | 0.92    | 11.7     | 0.85    | −2.8 |
| 6635 | 2021_Kelly      | 6635 | 10     | Lariat | −5.70  | 9.5      | 0.89    | 12.3     | 0.98    | −2.8 |
| 5433 | 2020_Townsend   | 5433 | 7      | Circle | −7.26  | 16.4     | 1.17    | 19.2     | 1.25    | −2.8 |
| 2745 | 2020_Townsend   | 2745 | 6      | Circle | −6.09  | 12.9     | 1.09    | 15.6     | 1.81    | −2.7 |
| 6160 | 2021_Kelly      | 6160 | 10     | Lariat | −9.00  | 12.0     | 0.87    | 14.7     | 1.56    | −2.7 |
| 6718 | 2021_Kelly      | 6718 | 10     | Lariat | −6.09  | 16.6     | 1.72    | 19.3     | 1.40    | −2.7 |
| 6319 | 2021_Kelly      | 6319 | 10     | Lariat | −5.94  | 15.5     | 1.64    | 18.2     | 2.18    | −2.7 |
| 2681 | 2020_Townsend   | 2681 | 6      | Circle | −6.20  | 10.0     | 0.88    | 12.7     | 1.21    | −2.7 |
| 3760 | 2020_Townsend   | 3760 | 7      | Circle | −5.78  | 10.3     | 0.92    | 13.0     | 1.18    | −2.7 |
| 3072 | 2020_Townsend   | 3072 | 6      | Circle | −6.32  | 12.0     | 1.18    | 14.7     | 1.28    | −2.7 |
| 4176 | 2020_Townsend   | 4176 | 7      | Circle | −5.33  | 5.7      | 0.70    | 8.3      | 0.96    | −2.7 |
| 6064 | 2021_Kelly      | 6064 | 10     | Lariat | −6.47  | 18.4     | 1.37    | 21.1     | 3.26    | −2.7 |
| 6416 | 2021_Kelly      | 6416 | 10     | Lariat | −5.93  | 18.4     | 1.18    | 21.0     | 1.38    | −2.6 |
| 6918 | 2021_Kelly      | 6918 | 10     | Lariat | −5.42  | 17.9     | 1.11    | 20.5     | 2.18    | −2.6 |
| 3164 | 2020_Townsend   | 3164 | 6      | Circle | −5.89  | 13.3     | 0.71    | 15.9     | 1.11    | −2.6 |
| 3088 | 2020_Townsend   | 3088 | 6      | Circle | −6.10  | 7.9      | 1.17    | 10.5     | 0.73    | −2.6 |
| 5673 | 2021_Kelly      | 5673 | 10     | Lariat | −5.52  | 16.3     | 1.33    | 18.9     | 1.09    | −2.6 |
| 3557 | 2020_Townsend   | 3557 | 6      | Circle | −6.17  | 12.5     | 0.97    | 15.1     | 1.17    | −2.6 |
| 2637 | 2020_Townsend   | 2637 | 6      | Circle | −5.83  | 10.7     | 1.30    | 13.2     | 1.27    | −2.5 |
| 6045 | 2021_Kelly      | 6045 | 10     | Lariat | −6.98  | 17.2     | 1.90    | 19.8     | 1.41    | −2.5 |
| 3496 | 2020_Townsend   | 3496 | 6      | Circle | −6.12  | 13.7     | 0.93    | 16.2     | 1.46    | −2.5 |
| 6993 | 2021_Kelly      | 6993 | 10     | Lariat | −6.75  | 15.1     | 1.01    | 17.6     | 1.06    | −2.5 |
| 6642 | 2021_Kelly      | 6642 | 10     | Lariat | −6.80  | 13.5     | 0.76    | 15.9     | 1.55    | −2.5 |
| 3163 | 2020_Townsend   | 3163 | 6      | Circle | −6.75  | 13.6     | 1.50    | 16.1     | 1.42    | −2.5 |
| 3782 | 2020_Townsend   | 3782 | 7      | Circle | −10.00 | 9.9      | 0.84    | 12.3     | 1.17    | −2.4 |
| 2688 | 2020_Townsend   | 2688 | 6      | Circle | −5.54  | 8.5      | 0.90    | 10.9     | 1.80    | −2.4 |
| 1603 | 2016_Furukawa    | 1603 | 6      | Circle | −5.24  | 9.4      | 0.92    | 11.8     | 1.31    | −2.4 |
| 6690 | 2021_Kelly      | 6690 | 10     | Lariat | −5.08  | 10.2     | 0.92    | 12.6     | 1.02    | −2.4 |
| 6508 | 2021_Kelly      | 6508 | 10     | Lariat | −5.22  | 9.5      | 0.85    | 11.9     | 0.68    | −2.4 |
| 5702 | 2021_Kelly      | 5702 | 10     | Lariat | −6.77  | 22.2     | 1.47    | 24.6     | 1.64    | −2.4 |
| 6574 | 2021_Kelly      | 6574 | 10     | Lariat | −5.23  | 9.9      | 1.49    | 12.3     | 0.87    | −2.4 |
| 1090 | 2015_Wang       | 1090 | 6      | Circle | −10.00 | 5.6      | 0.74    | 7.9      | 0.83    | −2.4 |
| 5215 | 2020_Townsend   | 5215 | 7      | Circle | −10.00 | 11.7     | 1.00    | 14.1     | 1.24    | −2.4 |
| 4361 | 2020_Townsend   | 4361 | 7      | Circle | −6.44  | 9.6      | 1.17    | 11.9     | 0.85    | −2.3 |
| 4826 | 2020_Townsend   | 4826 | 7      | Circle | −6.30  | 9.2      | 0.87    | 11.6     | 1.16    | −2.3 |
| 5672 | 2021_Kelly      | 5672 | 10     | Lariat | −6.69  | 22.6     | 1.70    | 24.9     | 1.70    | −2.3 |
| 3459 | 2020_Townsend   | 3459 | 6      | Circle | −5.95  | 12.5     | 1.18    | 14.8     | 0.87    | −2.3 |
| 3810 | 2020_Townsend   | 3810 | 7      | Circle | −5.04  | 8.2      | 0.79    | 10.5     | 1.21    | −2.3 |
| 3099 | 2020_Townsend   | 3099 | 6      | Circle | −6.27  | 12.9     | 0.81    | 15.2     | 1.27    | −2.2 |
| 4297 | 2020_Townsend   | 4297 | 7      | Circle | −5.92  | 11.1     | 0.87    | 13.3     | 0.96    | −2.2 |
| 4755 | 2020_Townsend   | 4755 | 7      | Circle | −6.44  | 10.1     | 0.91    | 12.4     | 1.21    | −2.2 |
| 4836 | 2020_Townsend   | 4836 | 7      | Circle | −6.01  | 5.8      | 0.82    | 8.1      | 0.54    | −2.2 |
| 2583 | 2020_Townsend   | 2583 | 6      | Circle | −5.37  | 10.5     | 0.83    | 12.7     | 0.95    | −2.2 |
| 4538 | 2020_Townsend   | 4538 | 7      | Circle | −10.00 | 13.5     | 0.95    | 15.8     | 0.89    | −2.2 |
| 3053 | 2020_Townsend   | 3053 | 6      | Circle | −5.62  | 11.6     | 0.98    | 13.8     | 1.12    | −2.2 |
| 3035 | 2020_Townsend   | 3035 | 6      | Circle | −10.00 | 12.5     | 1.18    | 14.7     | 1.42    | −2.2 |
| 4712 | 2020_Townsend   | 4712 | 7      | Circle | −6.17  | 8.1      | 0.80    | 10.3     | 0.78    | −2.2 |
| 6889 | 2021_Kelly      | 6889 | 10     | Lariat | −6.68  | 25.9     | 1.53    | 28.0     | 2.03    | −2.2 |
| 4541 | 2020_Townsend   | 4541 | 7      | Circle | −5.89  | 12.2     | 1.01    | 14.4     | 0.98    | −2.2 |

## Notable Patterns

- **High outliers are dominated by Kelly 10-mer Lariats** — large peptides with flexible tails that can rearrange extensively in hexane
- **Low outliers are mixed** — both Kelly Lariats and Townsend 6/7-mer Circles appear
- **Both outlier groups are less permeable** (41% permeable vs 65% baseline at PAMPA > −6 cutoff), contradicting the simple chameleon hypothesis at the population level
- The size confound is likely the driver: large peptides have more HBs to rearrange (producing extreme diffs) but are inherently less permeable
- The chameleon effect's relationship to permeability likely depends on additional structural factors not captured by HB count alone
