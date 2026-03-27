# RMSD Script (`scripts/compute_rmsd.py`)

Computes mass-weighted Kabsch RMSD, converts Å → nm to match GROMACS CSV values.

## Element encoding
- `node_feat` cols 0–10 are one-hot for element: [B(5), C(6), N(7), O(8), F(9), P(15), S(16), Cl(17), Br(35), I(53), other]

## Validation (50 molecules)
- After mass-weighting + nm conversion: mean abs diff = 0.013 nm vs CSV, correlation 0.93
- Remaining ~0.01 nm gap likely from GROMACS including H atoms in mass-weighting
