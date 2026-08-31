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
