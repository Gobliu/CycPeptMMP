# DMPNN Baseline Results

## Model

Directed Message Passing Neural Network (D-MPNN) via DeepChem 2.7.1.
2D baseline — input is SMILES (molecular graph), no 3D coordinates.
Pre-trained on Delaney, 2000 epochs, patience 200, CPU only (PyTorch 2.0.1).

## Data

Predictions from `experiments/dmpnn/DMPNN_seed{1..9}.csv`.
Each seed was trained on the corresponding split (seed N on splitN).
Target: `Normalized_PAMPA`. All splits have 516 test molecules.

## Test Metrics by Split

| Split | MAE | RMSE | Pearson r | R² |
|-------|-----|------|-----------|----|
| 1 | 0.1739 | 0.2592 | 0.7503 | 0.5508 |
| 2 | 0.1746 | 0.2581 | 0.7604 | 0.5753 |
| 3 | 0.1756 | 0.2694 | 0.7374 | 0.5371 |
| 4 | 0.1693 | 0.2591 | 0.7239 | 0.5190 |
| 5 | 0.1751 | 0.2616 | 0.7573 | 0.5724 |
| 6 | 0.1706 | 0.2610 | 0.7476 | 0.5537 |
| 7 | 0.1697 | 0.2578 | 0.7320 | 0.5254 |
| 8 | 0.1783 | 0.2648 | 0.7459 | 0.5478 |
| 9 | 0.1873 | 0.2791 | 0.7210 | 0.5149 |
| **Mean** | **0.1749** | **0.2633** | **0.7417** | **0.5440** |
| **Std** | 0.0052 | 0.0066 | 0.0132 | 0.0205 |
