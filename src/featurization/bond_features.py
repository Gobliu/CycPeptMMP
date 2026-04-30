"""Per-bond featurization matching chemprop 2.x ``MultiHotBondFeaturizer``.

Output: 14-dim multi-hot per directed bond. Layout:

    | dim(s) | feature                                                  |
    | ------ | -------------------------------------------------------- |
    | 0      | null flag (1 if no bond at this (i, j))                  |
    | 1–4    | bond type one-hot: SINGLE / DOUBLE / TRIPLE / AROMATIC   |
    | 5      | conjugated (bool)                                        |
    | 6      | in-ring (bool)                                           |
    | 7–13   | stereo one-hot: NONE / ANY / Z / E / CIS / TRANS + unknown |

This module is consumed by ``graph_builder.mol_to_graph`` at preprocessing
time, when the PDB-derived mol still carries the cache's atom ordering.

Reference: ``chemprop.featurizers.bond.MultiHotBondFeaturizer`` with default
``bond_types = [SINGLE, DOUBLE, TRIPLE, AROMATIC]`` and ``stereos = range(6)``.
"""

import numpy as np
from rdkit.Chem.rdchem import BondType


BOND_FEATURE_DIM = 14

_BOND_TYPES = [
    BondType.SINGLE,
    BondType.DOUBLE,
    BondType.TRIPLE,
    BondType.AROMATIC,
]
_STEREO_VALUES = [0, 1, 2, 3, 4, 5]   # NONE, ANY, Z, E, CIS, TRANS — RDKit BondStereo ints


def featurize_bonds_from_mol(mol) -> np.ndarray:
    """Build the ``(N, N, 14)`` bond-feature tensor for an RDKit ``Mol``.

    The mol's atom ordering is used as-is (no re-canonicalization). Caller
    is responsible for passing the same mol whose atom indices match the
    rest of the cache (``node_feat``, ``adj``, ``bond_types``).

    Returns
    -------
    np.ndarray of shape ``(mol.GetNumAtoms(), mol.GetNumAtoms(), 14)``,
    dtype ``uint8``. Symmetric: ``out[i, j, :] == out[j, i, :]``.
    """
    n = mol.GetNumAtoms()
    out = np.zeros((n, n, BOND_FEATURE_DIM), dtype=np.uint8)
    out[..., 0] = 1   # default: null

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        feat = featurize_bond_object(bond)
        out[i, j, :] = feat
        out[j, i, :] = feat
    return out


def featurize_bond_object(bond) -> np.ndarray:
    """Multi-hot 14-dim feature vector for a single RDKit ``Bond``."""
    x = np.zeros(BOND_FEATURE_DIM, dtype=np.uint8)
    # x[0] stays 0 — this is a real bond, not null.

    bt = bond.GetBondType()
    if bt in _BOND_TYPES:
        x[1 + _BOND_TYPES.index(bt)] = 1
    # Else: bond type bits all zero. Cyclic peptides only use the 4 known
    # types in practice; leaving zero matches chemprop's behavior under the
    # default `bond_types` list.

    x[5] = int(bond.GetIsConjugated())
    x[6] = int(bond.IsInRing())

    stereo_int = int(bond.GetStereo())
    if stereo_int in _STEREO_VALUES:
        x[7 + _STEREO_VALUES.index(stereo_int)] = 1
    else:
        x[13] = 1   # unknown stereo slot

    return x
