# Cross-Backbone 10-Split Cross-Validation Benchmark Tables

Evaluation across four GNN architectures on the 7-source CycPeptMPDB benchmark (5,426 cyclic peptides, 10-fold SUI-stratified cross-validation). Values are reported as **Mean ± Standard Deviation** across the 10 cross-validation folds. $p$-values are computed via two-tailed paired $t$-tests across paired splits.

---

## 1. Mean Absolute Error (MAE on $\Delta\log P_{\text{app}}$)

### Regime $R2$ (Lead Optimization)

| Backbone              |       Single        |        Pair         | $p$-value |
| :-------------------- | :-----------------: | :-----------------: | :-------: |
| **Chemprop (D-MPNN)** |   0.1109 ± 0.0044   |   0.1115 ± 0.0044   |  0.6087   |
| **GIN-VN**            |   0.1209 ± 0.0070   | **0.1178 ± 0.0071** |  0.0557   |
| **GraphGPS**          |   0.1172 ± 0.0060   | **0.1091 ± 0.0061** | < 0.0001  |
| **AttentiveFP**       | **0.1316 ± 0.0064** |   0.1431 ± 0.0066   |  0.0001   |

### Regime $R3$ (De Novo Virtual Library Ranking)

| Backbone              |       Single        |        Pair         | $p$-value |
| :-------------------- | :-----------------: | :-----------------: | :-------: |
| **Chemprop (D-MPNN)** |   0.1580 ± 0.0064   | **0.1543 ± 0.0061** |  0.0771   |
| **GIN-VN**            |   0.1724 ± 0.0090   | **0.1668 ± 0.0099** |  0.0051   |
| **GraphGPS**          |   0.1672 ± 0.0088   | **0.1566 ± 0.0084** |  0.0001   |
| **AttentiveFP**       | **0.1841 ± 0.0081** |   0.1879 ± 0.0104   |  0.1347   |

---

## 2. Spearman Rank Correlation ($\rho$)

### Regime $R2$ (Lead Optimization)

| Backbone              |       Single        |        Pair         | $p$-value |
| :-------------------- | :-----------------: | :-----------------: | :-------: |
| **Chemprop (D-MPNN)** | **0.9001 ± 0.0065** |   0.8971 ± 0.0077   |  0.1459   |
| **GIN-VN**            |   0.8836 ± 0.0112   | **0.8865 ± 0.0111** |  0.1909   |
| **GraphGPS**          |   0.8904 ± 0.0093   | **0.9009 ± 0.0099** |  0.0002   |
| **AttentiveFP**       | **0.8666 ± 0.0063** |   0.8347 ± 0.0111   | < 0.0001  |

### Regime $R3$ (De Novo Virtual Library Ranking)

| Backbone              |       Single        |        Pair         | $p$-value |
| :-------------------- | :-----------------: | :-----------------: | :-------: |
| **Chemprop (D-MPNN)** |   0.7970 ± 0.0203   | **0.8007 ± 0.0232** |  0.3021   |
| **GIN-VN**            |   0.7628 ± 0.0250   | **0.7715 ± 0.0229** |  0.0730   |
| **GraphGPS**          |   0.7789 ± 0.0237   | **0.7981 ± 0.0272** |  0.0009   |
| **AttentiveFP**       | **0.7317 ± 0.0218** |   0.7177 ± 0.0303   |  0.0482   |

---

## 3. Within-Series Lead Optimization Ranking ($R_2$, Parent $N \ge 10$ Analogs)

### A. Per-Lead Within-Series Spearman Correlation ($\bar{\rho}_{\text{series}}$)

| Backbone              |       Single        |        Pair         | Difference ($\Delta$) | $p$-value (fold-paired) | $p$-value (pooled series $N=10,150$) |
| :-------------------- | :-----------------: | :-----------------: | :-------------------: | :---------------------: | :----------------------------------: |
| **Chemprop (D-MPNN)** |   0.8590 ± 0.0189   | **0.8983 ± 0.0104** |        +0.0393        |         0.0001          |        $2.88 \times 10^{-275}$        |
| **GIN-VN**            |   0.8629 ± 0.0340   | **0.8957 ± 0.0154** |        +0.0328        |         0.0035          |        $2.01 \times 10^{-234}$        |
| **GraphGPS**          |   0.8829 ± 0.0210   | **0.9061 ± 0.0112** |        +0.0232        |         0.0009          |        $5.10 \times 10^{-180}$        |
| **AttentiveFP**       |   0.7968 ± 0.0265   | **0.8348 ± 0.0179** |        +0.0379        |         0.0066          |        $3.26 \times 10^{-161}$        |

### B. Top-3 Winner Retrieval Overlap ($\%$)

| Backbone              |       Single        |        Pair         | Advantage ($\Delta$) | $p$-value |
| :-------------------- | :-----------------: | :-----------------: | :------------------: | :-------: |
| **Chemprop (D-MPNN)** |   64.30% ± 4.47%    | **73.39% ± 2.06%**  |       +9.10 pp       |  0.0001   |
| **GIN-VN**            |   67.41% ± 5.01%    | **76.64% ± 3.79%**  |       +9.23 pp       |  0.0001   |
| **GraphGPS**          |   73.47% ± 5.64%    | **80.53% ± 2.95%**  |       +7.06 pp       |  0.0009   |
| **AttentiveFP**       |   58.88% ± 5.02%    | **63.93% ± 4.40%**  |       +5.05 pp       |  0.0108   |

