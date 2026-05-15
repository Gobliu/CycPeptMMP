# Furukawa monomer side-chain SMILES lookup

Per-residue side-chain SMILES for every Furukawa monomer token used in the
matched-molecular-pair graph. Generated from the water-environment PDB
trajectories so the 10 opaque CycPeptMPDB SI codes (`Mono1`, `Mono34..45`)
get real chemistry instead of being treated as nameless placeholders.

The lookup is what enables similarity-aware refinement of the `side_chain`
distance axis (e.g., Tanimoto on Morgan fingerprints) without an external
monomer SMILES database.

Output JSON: `experiments/furukawa_token_sidechain_smiles.json`
Generator script: `scripts/data_analysis/extract_furukawa_monomer_smiles.py`

## Method

1. **Token -> PDB resname mapping.** For each Furukawa peptide, read its
   `Sequence` column from `CycPeptMPDB-4D_postWuXi.csv` and the residue
   list from its water PDB at
   `/home/liuw/GitHub/Data/CycPeptMPDB_4D/Water/Structures/2016_Furukawa_<id>_H2O_Str.pdb`.
   Align position-by-position; record token <-> resname pairs. Vote across
   all 670 Furukawa peptides; every token has 100% intra-token agreement,
   so the mapping is unambiguous. PDB resnames preserve neither L/D nor
   N-methylation (e.g., `dF` -> `PHE`, `meL` -> `MLE`).

2. **Geometry-based bond perception.** PDBs from the upstream MD pipeline
   have no `CONECT` records, so RDKit's default PDB reader leaves all bonds
   single -- aromatic rings in non-canonical residues come out flat. Load
   with `proximityBonding=True, sanitize=False`, then run
   `rdkit.Chem.rdDetermineBonds.DetermineBondOrders` to assign bond orders
   from interatomic distances and atom valence, followed by
   `Chem.SanitizeMol` to perceive aromaticity. After this step rings in
   `A13` (`Bn_Gly`), `A06` (4-Cl-benzyl), `NAL`, etc. correctly aromatize.

3. **Side-chain extraction.** For the target residue: keep all atoms whose
   PDB atom name is NOT in the backbone set
   `{N, CA, C, O, OXT, H, HA, HA2, HA3, HN, H1, H2, H3, HT1, HT2, HT3}`.
   Remove the rest, take the largest connected fragment of what's left,
   strip explicit hydrogens, return the SMILES.

   Notes on edge cases:
   - **Proline**'s side chain wraps to backbone N. After backbone removal
     the remaining fragment is the open-chain `n-propyl` part (`CCC`) --
     this is intentional; we want side-chain *atoms*, not the cyclic
     ring closure to N.
   - **N-methylation** is on backbone N (not side chain), so `meL` and
     `Me_dL` correctly give the same side-chain SMILES as `L`/`dL`.

## Lookup table

`token` is the string used in the CycPeptMPDB-4D `Sequence` column and the
`from_token` / `to_token` fields of `furukawa_pair_graph.pkl` events.
`resname` is the corresponding 3-letter PDB residue name.

| token              | resname | side-chain SMILES         | chemistry name                        |
| ------------------ | ------- | ------------------------- | ------------------------------------- |
| **alpha-amino acids** |     |                           |                                       |
| A, dA              | ALA     | `C`                       | methyl                                |
| L, dL              | LEU     | `CC(C)C`                  | isobutyl                              |
| meL, Me_dL         | MLE     | `CC(C)C`                  | isobutyl (N-methylation is backbone-only) |
| F, dF              | PHE     | `Cc1ccccc1`               | benzyl                                |
| Nal                | NAL     | `Cc1cccc2ccccc12`         | naphth-1-ylmethyl                     |
| Nle                | NLE     | `CCCC`                    | n-butyl                               |
| P, dP              | PRO     | `CCC`                     | n-propyl (Pro ring's open form)       |
| **named peptoids** |         |                           |                                       |
| Bn_Gly             | A13     | `Cc1ccccc1`               | benzyl                                |
| Bn(4-Cl)_Gly       | A06     | `Cc1ccc(Cl)cc1`           | 4-chlorobenzyl                        |
| Et_Gly             | A01     | `CC`                      | ethyl                                 |
| iBu_Gly            | A03     | `CC(C)C`                  | isobutyl                              |
| Pr_Gly             | A02     | `CCC`                     | n-propyl                              |
| pentyl_Gly         | A12     | `CCCCC`                   | n-pentyl                              |
| cHexCH2_Gly        | A14     | `CC1CCCCC1`               | cyclohexylmethyl                      |
| PhPr_Gly           | A17     | `CCCc1ccccc1`             | 3-phenylpropyl                        |
| MeOEt_Gly          | A11     | `CCOC`                    | 2-methoxyethyl                        |
| 3-pyridylethyl_Gly | A16     | `CCc1cccnc1`              | 2-(pyridin-3-yl)ethyl                 |
| **opaque CycPeptMPDB SI peptoids** | | |                                       |
| Mono1              | A08     | `Cc1ccc2c(c1)OCO2`        | 3,4-methylenedioxybenzyl (piperonyl)  |
| Mono34             | A04     | `CCCOC(C)C`               | (propan-2-yloxy)propyl                |
| Mono38             | A15     | `CC1CCOCC1`               | (tetrahydro-2H-pyran-4-yl)methyl      |
| Mono39             | A18     | `CCOc1ccccc1`             | 2-phenoxyethyl                        |
| Mono40             | A19     | `CCCc1cnn(C)c1`           | 3-(1-methyl-1H-pyrazol-4-yl)propyl    |
| Mono41             | A20     | `CCCN1CCCC1=O`            | 3-(2-oxopyrrolidin-1-yl)propyl        |
| Mono42             | A05     | `CCN1CCOCC1`              | 2-(morpholin-4-yl)ethyl               |
| Mono43             | A07     | `CCCCc1ccccc1`            | 4-phenylbutyl                         |
| Mono44             | A09     | `Cc1cc(CC(C)C)on1`        | (5-isobutylisoxazol-3-yl)methyl       |
| Mono45             | A10     | `Cc1ccccc1Cn1cccn1`       | 2-(1H-pyrazol-1-ylmethyl)benzyl       |

## Sanity checks (cross-token consistency)

- `Bn_Gly` and `F` -- both `Cc1ccccc1` (benzyl). Confirms the family-swap
  dist=1 rule (alpha-AA -> peptoid with conserved side chain).
- `iBu_Gly` and `L` -- both `CC(C)C` (isobutyl). Same.
- `meL` and `L` -- both `CC(C)C`. N-methyl modification is on backbone,
  not side chain; the side-chain SMILES are identical (the methyl axis
  is captured separately in the distance rule).

## Morgan-Tanimoto vs |Delta PAMPA|: null result

The motivation for building this lookup was to refine the `side_chain`
dist=1 axis with a continuous similarity score (Tanimoto on Morgan
fingerprints, radius=2, includeChirality=True). The hypothesis: more
chemically similar side-chain swaps should produce smaller |Delta PAMPA|.

Result: **the trend is in the right direction but is NOT statistically
significant on this dataset, and Morgan-Tanimoto is a poor proxy for the
chemistry that drives PAMPA shifts.**

### Correlation, two views

The 4,875 Furukawa side_chain dist=1 edges contain only 97 unique token
pairs -- e.g., the swap "Mono38 ↔ cHexCH2_Gly" appears 130 times across
different anchor peptides. All 130 of those edges have the *same*
Tanimoto value (it's a property of the swap, not the surrounding
residues), but different |Delta PAMPA| (driven by which other 4-5
residues happen to surround the changed position). So per-edge
correlation tests treat 130 replicate Tanimoto observations as
independent, inflating the apparent sample size by ~50x and producing
artificially small p-values.

The honest test is the per-unique-swap view (n=97), one point per
distinct swap as `(Tanimoto, mean |Delta PAMPA| for that swap)`:

| view              | n     | Pearson r           | Spearman rho        | p-value status  |
| ----------------- | ----- | ------------------- | ------------------- | --------------- |
| per-edge          | 4,875 | -0.048 (p=7e-4)     | -0.083 (p=7e-9)     | inflated (clustered observations) |
| **per-swap**      | 97    | **-0.138 (p=0.18)** | **-0.143 (p=0.16)** | **correct**     |

### Why Morgan-Tanimoto fails for PAMPA-relevant similarity

Concrete examples from the 97 swap types:

| swap                                     | Tanimoto | mean |Delta| | what's happening |
| ---------------------------------------- | -------: | -------: | ---------------- |
| F ↔ L (benzyl ↔ isobutyl)                | 0.07     | 0.19     | both nonpolar moderate-size, real PAMPA shift is small; Tanimoto says different because small fragments share few Morgan bits |
| Et_Gly ↔ Mono34 (ethyl ↔ alkyl-ether)    | 0.07     | 0.20     | similar logP, different shape; Tanimoto can't see logP |
| Mono38 ↔ cHexCH2_Gly (THP-Me ↔ cHex-Me)  | 0.41     | 0.63     | Tanimoto highest (both 6-ring-CH2), but THP has an oxygen -> big polarity change -> big PAMPA shift |
| Mono40 ↔ PhPr_Gly (pyrazolyl-Pr ↔ Ph-Pr) | 0.36     | 0.63     | topologically similar, polarity very different |

Morgan fingerprints capture **topology**, not **polarity / H-bonding
capacity**, but PAMPA permeability depends mostly on the latter. Side
chains that look topologically similar can have very different logP /
HBA / HBD; topologically different side chains can have similar logP.
Morgan-Tanimoto on small ~10-atom fragments is the wrong scoring
function for this problem.

### Distribution

- 0% of edges have Tanimoto > 0.5
- 86% have Tanimoto < 0.2

Limited dynamic range to discriminate. Most swaps look "very different"
to Morgan because the per-swap fragment is only 5-10 atoms.

### Implication

Refining the `side_chain` axis with Morgan-Tanimoto is unlikely to help
the model. Better alternatives if a continuous similarity score is
needed:

1. **Polarity-aware similarity**: Euclidean (or L1) distance over a
   physicochemical feature vector of each side-chain SMILES, e.g.
   [logP, MW, HBA, HBD, TPSA]. Should correlate with |Delta PAMPA|
   much more strongly than Morgan-Tanimoto.
2. **Empirical per-swap-type table**: skip similarity entirely; learn
   `(from_token, to_token) -> mean Delta` from training data and use
   it as an edge feature.
3. **Drop the refinement idea**: keep `side_chain` as a single
   categorical axis. The downstream GNN has access to the full
   molecular graph and can learn whatever side-chain chemistry signal
   exists -- adding a similarity score may be redundant.

The lookup table built here remains useful for any of these, since each
needs a known SMILES per monomer.

## Limitations / caveats

- **Mono* SMILES are derived, not authoritative.** They reflect what
  RDKit perceives from the MD-derived PDB geometry. Cross-checking
  against the published CycPeptMPDB SI tables is recommended before
  using these in any external publication.
- **Aromaticity perception depends on bond geometry.** If a PDB has
  poorly relaxed coordinates, `DetermineBondOrders` could misperceive
  bond orders. Spot-checks of the canonical residues (PHE, NAL) confirm
  aromaticity is recovered correctly here.
- **Proline's `CCC`** is not a "side chain" in the literal chemistry
  sense (Pro's side chain rejoins the backbone N). For Tanimoto
  comparisons against another Pro this gives the right answer; for
  comparisons against a true n-propyl side chain (e.g., `Pr_Gly`'s
  `CCC`) it returns Tanimoto = 1.0 even though the chemistries are
  different in 3D. Treat Pro carefully.

## Reproducing

```
conda activate ensemformer  # any env with rdkit + pandas
python scripts/data_analysis/extract_furukawa_monomer_smiles.py
```

Idempotent: writes `experiments/furukawa_token_sidechain_smiles.json`
with `TOKEN_TO_RESNAME` and `TOKEN_TO_SIDECHAIN_SMILES` keys. Re-runs
overwrite. The script reads only `CycPeptMPDB-4D_postWuXi.csv` and the
Water PDB directory; no MD/trajectory access required beyond the static
PDB structure files.
