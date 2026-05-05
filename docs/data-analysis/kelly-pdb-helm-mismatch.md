# Kelly PDB ↔ HELM mismatch (9 peptides excluded from the chemprop72d cache)

## Summary

For 9 of 1396 Kelly peptides in `kelly_data_split.csv`, the source PDB
structures (`Hexane/Structures/2021_Kelly_<id>_Hexane_Str.pdb` and the
matching `Hexane/Trajectories/...` files) do not match the HELM `Sequence`
or `SMILES` columns at peptide positions 6 and/or 7. The HELM and SMILES
agree with the published Kelly 2021 SI; the PDB is the broken artifact.

These 9 IDs are excluded from `data/kelly_data_split_hexane+water_noH_chemprop72d.pt`
by `scripts/preprocess_trajectories.py` (see `KNOWN_BAD_KELLY_IDS`). The
PaiNN-side MMP-3D loader (`src/matched_molecular_pair_graph_3d_loader.py`)
drops pair-graph edges incident to these 9 via the existing
"missing-from-cache" path.

The 25-d cache (`data/CycPeptMPDB-4D_hexane+water_noH.pt`) is unaffected:
it uses PDB-only features and therefore does not detect the discrepancy.

## The 9 IDs

```
6009, 6012, 6511, 6512, 6513, 6514, 6579, 6580, 7051
```

## Root cause

The PDB methylation pattern at peptide positions 6 and 7 follows a
**per-sublib template**, not the per-peptide design encoded in
`Original_Name_in_Source_Literature`:

| sublib | PDB at (pos 6, pos 7) for every member |
|:------:|:--------------------------------------:|
|   5    | (Leu, MeAla)                           |
|   6    | (Leu, MeAla)                           |
|  13    | (MeLeu, MeAla)                         |

The 9 failures are exactly the peptides whose v3 / v4 design at positions 6,7
disagrees with the per-sublib template above. Likely a build-pipeline bug in
the upstream CycPeptMPDB-4D structure regeneration that didn't propagate the
v3/v4 variable-position methylation choices into the PDB.

## Per-peptide verdict (cross-checked vs Kelly 2021 SI004 / SI002)

For each row, the **SI's structured `Concatenated` 12-char key** matches the
HELM-derived key character-for-character; the PDB does not.

| pid | Original_Name | SI residue at pos 4, 5, 6, 7 | HELM residue at pos 4, 5, 6, 7 | PDB residue at pos 6, 7 | PDB error |
|---|---|---|---|---|---|
| 6009 | L1_13.2.4.1.1.2 | D-Leu, D-MeLeu, **L-Leu, L-Ala**     | D-Leu, D-MeLeu, **L-Leu, L-Ala**     | **MLE, MAL** | +2 N-methyls (added at 6 and 7) |
| 6012 | L1_13.2.4.3.1.2 | D-Leu, D-MeLeu, L-MeLeu, **L-Ala**   | D-Leu, D-MeLeu, L-MeLeu, **L-Ala**   | MLE, **MAL** | +1 N-methyl at pos 7 |
| 6511 | L1_5.2.4.3.1.1  | D-Leu, D-MeLeu, **L-MeLeu, L-Ala**   | D-Leu, D-MeLeu, **L-MeLeu, L-Ala**   | **LEU, MAL** | swap: lost methyl at 6, added at 7 |
| 6512 | L1_5.2.4.3.3.1  | D-Leu, D-MeLeu, **L-MeLeu**, L-MeAla | D-Leu, D-MeLeu, **L-MeLeu**, L-MeAla | **LEU**, MAL | -1 N-methyl at pos 6 |
| 6513 | L1_5.2.4.4.1.1  | D-Leu, D-MeLeu, **D-MeLeu, L-Ala**   | D-Leu, D-MeLeu, **D-MeLeu, L-Ala**   | **LEU, MAL** | swap: lost methyl at 6, added at 7 |
| 6514 | L1_5.2.4.4.2.1  | D-Leu, D-MeLeu, **D-MeLeu, D-Ala**   | D-Leu, D-MeLeu, **D-MeLeu, D-Ala**   | **LEU, MAL** | swap: lost methyl at 6, added at 7 |
| 6579 | L1_6.2.4.3.1.1  | D-Leu, D-MeLeu, **L-MeLeu, L-Ala**   | D-Leu, D-MeLeu, **L-MeLeu, L-Ala**   | **LEU, MAL** | swap: lost methyl at 6, added at 7 |
| 6580 | L1_6.2.4.3.4.1  | D-Leu, D-MeLeu, **L-MeLeu**, D-MeAla | D-Leu, D-MeLeu, **L-MeLeu**, D-MeAla | **LEU**, MAL | -1 N-methyl at pos 6 |
| 7051 | L4_3.4.4.4.1    | L-MeLeu, D-MeLeu, D-MeLeu, **D-MeAla** | L-MeLeu, D-MeLeu, D-MeLeu, **D-MeAla** | MLE, **ALA** | -1 N-methyl at pos 7 |

PDB residue codes: `LEU`/`MLE` = Leu / N-methyl-Leu; `ALA`/`MAL` = Ala / N-methyl-Ala.

## Verification methodology

1. Parse `Original_Name_in_Source_Literature` (`L1_<sublib>.<v1>.<v2>.<v3>.<v4>.<tail>`,
   `L4_<v1>.<v2>.<v3>.<v4>.<tail>`) per `kelly-name-decoding.md`.
2. Derive the design-implied `Concatenated` 12-char key (stereo + methyl
   pattern) and the 4-char `Methylation pattern`.
3. Look up the matching row in Kelly 2021 SI004 (L1, by `Sub-Library` +
   `Concatenated`) or SI002 (L4, by `Library` + structured stereo+methyl
   columns). All 9 found.
4. SI's structured `methyl4..methyl7` columns agree with the HELM-derived
   pattern; both disagree with the PDB residue list at positions 6 and/or 7.

The SI's `SMILES` column is NOT directly comparable — it represents a
"ThrCleaved" dehydroamino-acid form (open-ring `C/C=C(/...)`) used during
MS deconvolution, not the synthesized lariat. The structured stereo+methyl
columns are the reliable signal.

## Files

- Source data: `/home/liuw/GitHub/Data/CycPeptMPDB_4D/{Hexane,Water}/{Structures,Trajectories}/`
- Kelly SI: `papers/Kelly_2021_si_001.pdf` (text), `papers/Kelly_2021_si_002.xlsx` (L1.6+L2-L4), `papers/Kelly_2021_si_004.xlsx` (all L1 sublibs).
- Cache builder: `scripts/preprocess_trajectories.py` (`KNOWN_BAD_KELLY_IDS`).
- Train-time loader: `src/matched_molecular_pair_graph_3d_loader.py` (drops incident edges).
