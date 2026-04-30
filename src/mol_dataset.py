"""Multi-conformer dataset for EnsemFormer.

Provides:
- ``MolItem``: holds topology arrays once + N (dist, coords) conformer tuples + label
- ``MolList``: PyTorch Dataset wrapping the above
- ``conformer_collate_fn``: pads atoms and conformers and builds batch dicts

DataModule (``MolLoader``) lives in ``src.mol_loader``.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

class MolItem:
    """A single molecule represented as an ensemble of conformers.

    Topology arrays (node_feat, adj, bond_types) are stored once at molecule
    level since they are identical across all conformer frames. Per-frame data
    is stored as a list of (dist, coords) 2-tuples.

    Parameters
    ----------
    node_feat : np.ndarray (N_atoms, F)
        Node features — topology-invariant.
    adj : np.ndarray (N_atoms, N_atoms)
        Adjacency matrix — topology-invariant.
    bond_types : np.ndarray (N_atoms, N_atoms)
        Bond type matrix — topology-invariant.
    conformers : list of (dist, coords) tuples
        Per-conformer data: dist (N_atoms, N_atoms), coords (N_atoms, 3).
    label : float
        Regression target (scaled to [-1, 1]).
    label_cls : float
        Soft-binary classification target in [0, 1]. See
        ``MolLoader._transform_label_cls`` for the piecewise definition.
    CycPeptMPDB_ID : str
        Unique molecule identifier from CycPeptMPDB.
    SMILES : str or None
    Structurally_Unique_ID : str or None
    rep_frame_idxs : dict[str, int] or None
        Per-env representative frame indices, e.g. {"water": 42, "hexane": 17}.
    aux_targets : np.ndarray (N_conformers, N_aux_features) or None
        Per-conformer auxiliary regression targets (z-scored at load time).
    source : str or None
        Source label (e.g. "Townsend"). Used by MMP training for the
        same-source pair mask in `L_pair` and per-source aggregation in val.
    loss_weight : float
        Per-peptide weight for the prevalence-weighted `L_pep_mse` term, set by
        `MMPLoader` at loader init. Defaults to 1.0 (uniform) for non-MMP
        consumers.
    bond_features : np.ndarray (N_atoms, N_atoms, 14) or None
        Multi-hot bond features matching chemprop 2.x's
        ``MultiHotBondFeaturizer``. Computed from SMILES at ``MMPLoader``
        init for the homemade DMPNN backbone (closes the bond-feature gap
        to chemprop). ``None`` for non-MMP consumers, who keep using the
        legacy 5-d one-hot from ``bond_types``.
    """

    def __init__(
        self,
        node_feat: np.ndarray,
        adj: np.ndarray,
        bond_types: np.ndarray,
        conformers: list,
        label: float,
        label_cls: float,
        CycPeptMPDB_ID: str,
        SMILES: str | None = None,
        Structurally_Unique_ID: str | None = None,
        rep_frame_idxs: dict | None = None,
        aux_targets: np.ndarray | None = None,
        source: str | None = None,
        loss_weight: float = 1.0,
        bond_features: np.ndarray | None = None,
    ):
        self.node_feat = node_feat
        self.adj = adj
        self.bond_types = bond_types
        self.conformers = conformers
        self.y = float(label)
        self.y_cls = float(label_cls)
        self.CycPeptMPDB_ID = CycPeptMPDB_ID
        self.SMILES = SMILES
        self.Structurally_Unique_ID = Structurally_Unique_ID
        self.rep_frame_idxs = rep_frame_idxs
        self.aux_targets = aux_targets
        self.source = source
        self.loss_weight = float(loss_weight)
        self.bond_features = bond_features

    @property
    def n_conformers(self) -> int:
        return len(self.conformers)


class MolList(Dataset):
    """PyTorch Dataset of MolItem objects."""

    def __init__(self, data_list: list[MolItem]):
        self.data_list = data_list

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return MolList(self.data_list[key])
        return self.data_list[key]


# ---------------------------------------------------------------------------
# Collate function
# ---------------------------------------------------------------------------

def conformer_collate_fn(
    batch: list[MolItem],
) -> dict[str, torch.Tensor]:
    """Collate a list of molecules into a padded batch dict.

    Each molecule has a variable number of conformers; each conformer has a
    variable number of atoms. Both dimensions are padded to the batch maximum.

    Returns
    -------
    dict with keys:
        'node_feat'      : FloatTensor (B, N_conf_max, N_atoms_max, F)
        'adj'            : FloatTensor (B, N_conf_max, N_atoms_max, N_atoms_max)
        'dist'           : FloatTensor (B, N_conf_max, N_atoms_max, N_atoms_max)
        'coords'         : FloatTensor (B, N_conf_max, N_atoms_max, 3)
        'atom_mask'      : BoolTensor  (B, N_atoms_max) — True for real atoms
        'target'         : FloatTensor (B, 1) — scaled regression target
        'target_cls'     : FloatTensor (B, 1) — soft-binary classification target in [0, 1]
        'bond_type'      : LongTensor  (B, N_conf_max, N_atoms_max, N_atoms_max)  — if available
        'CycPeptMPDB_ID' : list[str]   (B,) — molecule identifiers
        'source'         : list[str|None] (B,) — per-peptide source label (None if unset)
        'loss_weight'    : FloatTensor (B,) — per-peptide weight for L_pep_mse (1.0 if unset)
        'bond_features'  : FloatTensor (B, N_atoms_max, N_atoms_max, 14) — chemprop-style
                           multi-hot bond features. Only present when every batch
                           member has ``bond_features`` set (MMPLoader path).
        'aux_target'     : FloatTensor (B, N_conf_max, N_aux) — if aux_targets present
    """
    B = len(batch)
    N_conf_max = max(mol.n_conformers for mol in batch)
    N_atoms_max = max(mol.node_feat.shape[0] for mol in batch)
    F = batch[0].node_feat.shape[1]

    # Topology arrays: (B, N_atoms_max, ...) — broadcast to conformer dim after filling
    node_feat_2d = np.zeros((B, N_atoms_max, F), dtype=np.float32)
    adj_2d       = np.zeros((B, N_atoms_max, N_atoms_max), dtype=np.float32)
    bond_type_2d = np.zeros((B, N_atoms_max, N_atoms_max), dtype=np.int64)

    # Per-conformer arrays
    dist          = np.full((B, N_conf_max, N_atoms_max, N_atoms_max), 1e6, dtype=np.float32)
    coords        = np.zeros((B, N_conf_max, N_atoms_max, 3), dtype=np.float32)
    atom_mask     = np.zeros((B, N_atoms_max), dtype=bool)
    targets       = np.zeros((B, 1), dtype=np.float32)
    targets_cls   = np.zeros((B, 1), dtype=np.float32)

    n_conf_expected = batch[0].n_conformers
    for i, mol in enumerate(batch):
        assert mol.node_feat.shape[0] > 0, f"Molecule {i} has zero atoms."
        assert mol.n_conformers == n_conf_expected, (
            f"Molecule {i} ({mol.CycPeptMPDB_ID}) has {mol.n_conformers} conformers, "
            f"expected {n_conf_expected}. Check n_conformers / env config."
        )
        targets[i, 0] = mol.y
        targets_cls[i, 0] = mol.y_cls
        n_a = mol.node_feat.shape[0]
        atom_mask[i, :n_a] = True

        # Topology — stored once per molecule
        node_feat_2d[i, :n_a, :]    = mol.node_feat
        adj_2d[i, :n_a, :n_a]       = mol.adj
        bond_type_2d[i, :n_a, :n_a] = mol.bond_types

        # Per-conformer (dist, coords)
        for j, (d, pos) in enumerate(mol.conformers):
            dist[i, j, :n_a, :n_a] = d
            coords[i, j, :n_a, :]  = pos

    # Broadcast topology to conformer dimension.
    # .contiguous() is required: expand() returns a stride-0 view that breaks
    # view()/reshape() inside the CPMP encoder.
    node_feat_t = torch.from_numpy(node_feat_2d).unsqueeze(1).expand(-1, N_conf_max, -1, -1).contiguous()
    adj_t       = torch.from_numpy(adj_2d).unsqueeze(1).expand(-1, N_conf_max, -1, -1).contiguous()
    bond_type_t = torch.from_numpy(bond_type_2d).unsqueeze(1).expand(-1, N_conf_max, -1, -1).contiguous()

    result = {
        "node_feat":      node_feat_t,
        "adj":            adj_t,
        "dist":           torch.from_numpy(dist),
        "coords":         torch.from_numpy(coords),
        "atom_mask":      torch.from_numpy(atom_mask),
        "target":         torch.from_numpy(targets),
        "target_cls":     torch.from_numpy(targets_cls),
        "bond_type":      bond_type_t,
        "CycPeptMPDB_ID": [mol.CycPeptMPDB_ID for mol in batch],
        "source":         [mol.source for mol in batch],
        "loss_weight":    torch.tensor(
                              [mol.loss_weight for mol in batch], dtype=torch.float32,
                          ),
    }

    # Auxiliary per-conformer targets (if present)
    if batch[0].aux_targets is not None:
        N_aux = batch[0].aux_targets.shape[1]
        aux = np.zeros((B, N_conf_max, N_aux), dtype=np.float32)
        for i, mol in enumerate(batch):
            aux[i, :mol.aux_targets.shape[0], :] = mol.aux_targets
        result["aux_target"] = torch.from_numpy(aux)

    # Bond features (MMPLoader path; chemprop-style 14-dim multi-hot)
    if all(mol.bond_features is not None for mol in batch):
        d_bond = batch[0].bond_features.shape[-1]
        bf = np.zeros((B, N_atoms_max, N_atoms_max, d_bond), dtype=np.float32)
        for i, mol in enumerate(batch):
            n_a = mol.node_feat.shape[0]
            bf[i, :n_a, :n_a, :] = mol.bond_features
        result["bond_features"] = torch.from_numpy(bf)

    return result

