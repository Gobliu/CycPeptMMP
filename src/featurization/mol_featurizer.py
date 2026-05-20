"""Molecule-level trajectory featurizer.

Hierarchy: CSV (all molecules) -> single molecule -> per env -> per traj -> per frame.

Two featurization paths are provided:
  - ``featurize_single_molecule``           : 25-d hand-coded atom features
                                              (used by the CycloFormer cache).
  - ``featurize_single_molecule_chemprop72d``: 72-d chemprop MultiHotAtomFeaturizer.v2
                                              (used by the PaiNN-side Pair-3D cache).
                                              Requires the ``SMILES`` column on the row.
"""

import logging
import pathlib

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from src.featurization.pdb_loader import load_frames_from_traj_pdb


_ENV_MAP = {
    "water":  ("Water",  "H2O_Traj",    "Water_RepFrame"),
    "hexane": ("Hexane", "Hexane_Traj", "Hexane_RepFrame"),
}


def featurize_single_molecule(
    row,
    target_col: str,
    envs: list[str],
    traj_dir: pathlib.Path,
    remove_h: bool = True,
) -> dict | None:
    """Featurize one molecule across all environments.

    For each env, loads the trajectory PDB and extracts all frames.
    Cross-env topology consistency (node_feat, adj, bond_types) is verified inline.

    Parameters
    ----------
    row : pandas namedtuple
        A single CSV row from ``df.itertuples()``.
    target_col : str
        Name of the target column (e.g. ``"PAMPA"``).
    envs : list[str]
        Environments to process (e.g. ``["water", "hexane"]``).
    traj_dir : Path
        Root directory containing per-env trajectory subdirectories.
    remove_h : bool
        If True, strip hydrogen atoms before featurization.

    Returns
    -------
    dict or None
        Merged molecule dict with keys ``node_feat``, ``adj``, ``bond_types``,
        ``envs`` (dict mapping env name to list of (dist, coords) tuples),
        ``rep_frame_idxs``, ``label``, ``CycPeptMPDB_ID``, and optionally
        ``SMILES`` and ``Structurally_Unique_ID``.  Returns None if no
        environment produced valid frames.
    """
    cpmp_id = str(row.CycPeptMPDB_ID)

    ref_node_feat = None
    ref_adj = None
    ref_bond_types = None
    ref_env = None
    env_frames: dict[str, list] = {}
    rep_frame_idxs: dict[str, int] = {}

    for env in envs:
        subdir, suffix, rep_col = _ENV_MAP[env.lower()]
        traj_base = traj_dir / subdir / "Trajectories"
        pdb_path = str(traj_base / f"{row.Source}_{cpmp_id}_{suffix}.pdb")

        node_feat, adj, bond_types, frames, _ref_mol = load_frames_from_traj_pdb(
            pdb_path, remove_h=remove_h,
        )
        if not frames:
            raise ValueError(
                f"No valid frames for env '{env}', molecule {cpmp_id} "
                f"in {pdb_path}."
            )

        # Cross-env topology check
        if ref_node_feat is None:
            ref_node_feat, ref_adj, ref_bond_types, ref_env = node_feat, adj, bond_types, env
        else:
            for arr, ref, name in [
                (node_feat, ref_node_feat, "node feature"),
                (adj, ref_adj, "adjacency"),
                (bond_types, ref_bond_types, "bond type"),
            ]:
                if not np.array_equal(arr, ref):
                    msg = (
                        f"Cross-env {name} matrix mismatch for {cpmp_id} "
                        f"between {ref_env} and {env}."
                    )
                    raise ValueError(msg)

        env_frames[env] = frames

        if not hasattr(row, rep_col):
            raise AttributeError(
                f"CSV is missing column '{rep_col}' needed for env '{env}'. "
                f"Expected columns: {[c for _, _, c in _ENV_MAP.values()]}."
            )
        rep_idx = getattr(row, rep_col)
        rep_frame_idxs[env] = int(rep_idx)

    if not env_frames:
        raise ValueError(
            f"Molecule {cpmp_id} has no valid frames in any env ({envs})."
        )

    mol_dict: dict = {
        "node_feat":      ref_node_feat,
        "adj":            ref_adj,
        "bond_types":     ref_bond_types,
        "envs":           env_frames,
        "rep_frame_idxs": rep_frame_idxs,
        "label":          float(getattr(row, target_col)),
        "CycPeptMPDB_ID": cpmp_id,
    }
    if hasattr(row, "SMILES"):
        mol_dict["SMILES"] = str(row.SMILES)
    if hasattr(row, "Structurally_Unique_ID"):
        mol_dict["Structurally_Unique_ID"] = str(row.Structurally_Unique_ID)

    return mol_dict


def featurize_single_molecule_chemprop72d(
    row,
    target_col: str,
    envs: list[str],
    traj_dir: pathlib.Path,
) -> dict:
    """Featurize one molecule with chemprop 72-d atom features (heavy atoms only).

    Same output shape as ``featurize_single_molecule`` except ``node_feat`` is
    ``(N_atoms, 72)`` from ``chemprop.featurizers.atom.MultiHotAtomFeaturizer.v2``
    instead of the project's 25-d hand-coded set.

    Bond orders and CIP chirality are recovered by template alignment against the
    SMILES column of the row, then ``AssignStereochemistryFrom3D`` on the first
    env's frame-1 Mol. Hydrogens are stripped on both sides (chemprop atom
    featurization is heavy-atom only).

    Fail-fast on any of: missing ``SMILES`` attribute, RDKit SMILES parse failure,
    SMILES↔PDB heavy-atom-count mismatch, ``AssignBondOrdersFromTemplate`` failure,
    or chemprop dim != 72.

    Parameters
    ----------
    row : pandas namedtuple
        A single CSV row from ``df.itertuples()``. Must have ``SMILES``.
    target_col, envs, traj_dir : same as ``featurize_single_molecule``.

    Returns
    -------
    dict with keys ``node_feat`` (N, 72), ``adj``, ``bond_types``, ``envs``,
    ``rep_frame_idxs``, ``label``, ``CycPeptMPDB_ID``, ``SMILES``, and
    optionally ``Structurally_Unique_ID``.
    """
    # Local import: chemprop is only required at preprocess time.
    from chemprop.featurizers.atom import MultiHotAtomFeaturizer

    cpmp_id = str(row.CycPeptMPDB_ID)
    if not hasattr(row, "SMILES"):
        raise AttributeError(f"row for {cpmp_id} missing 'SMILES' column")
    smiles = str(row.SMILES)

    smiles_mol = Chem.MolFromSmiles(smiles)
    if smiles_mol is None:
        raise ValueError(f"RDKit failed to parse SMILES for {cpmp_id}: {smiles!r}")
    smiles_mol = Chem.RemoveHs(smiles_mol)

    ref_adj = None
    ref_bond_types = None
    ref_mol = None
    env_frames: dict[str, list] = {}
    rep_frame_idxs: dict[str, int] = {}

    for env in envs:
        subdir, suffix, rep_col = _ENV_MAP[env.lower()]
        traj_base = traj_dir / subdir / "Trajectories"
        pdb_path = str(traj_base / f"{row.Source}_{cpmp_id}_{suffix}.pdb")

        # Topology arrays' 25-d node_feat is computed but discarded; we
        # recompute 72-d below from the SMILES-template-aligned frame-1 Mol.
        _node_feat_25d, adj, bond_types, frames, mol_from_first_frame = (
            load_frames_from_traj_pdb(pdb_path, remove_h=True)
        )
        if not frames:
            raise ValueError(
                f"No valid frames for env '{env}', molecule {cpmp_id} in {pdb_path}."
            )

        if ref_adj is None:
            ref_adj = adj
            ref_bond_types = bond_types
            ref_mol = mol_from_first_frame  # use first env's frame-1 Mol
        else:
            for arr, ref, name in [
                (adj, ref_adj, "adjacency"),
                (bond_types, ref_bond_types, "bond type"),
            ]:
                if not np.array_equal(arr, ref):
                    raise ValueError(
                        f"Cross-env {name} matrix mismatch for {cpmp_id}."
                    )

        env_frames[env] = frames

        if not hasattr(row, rep_col):
            raise AttributeError(
                f"CSV is missing column '{rep_col}' needed for env '{env}'."
            )
        rep_frame_idxs[env] = int(getattr(row, rep_col))

    # SMILES-template alignment on the frame-1 Mol of the first env.
    if ref_mol.GetNumAtoms() != smiles_mol.GetNumAtoms():
        raise ValueError(
            f"atom count mismatch for {cpmp_id}: "
            f"trajectory PDB has {ref_mol.GetNumAtoms()} heavy atoms, "
            f"SMILES has {smiles_mol.GetNumAtoms()}"
        )
    ref_mol = AllChem.AssignBondOrdersFromTemplate(smiles_mol, ref_mol)
    Chem.AssignStereochemistryFrom3D(ref_mol)

    atom_fz = MultiHotAtomFeaturizer.v2()
    node_feat_72d = np.stack([atom_fz(a) for a in ref_mol.GetAtoms()]).astype(np.float32)
    if node_feat_72d.shape[1] != 72:
        raise ValueError(
            f"chemprop returned dim {node_feat_72d.shape[1]} for {cpmp_id}, expected 72"
        )

    mol_dict: dict = {
        "node_feat":      node_feat_72d,
        "adj":            ref_adj,
        "bond_types":     ref_bond_types,
        "envs":           env_frames,
        "rep_frame_idxs": rep_frame_idxs,
        "label":          float(getattr(row, target_col)),
        "CycPeptMPDB_ID": cpmp_id,
        "SMILES":         smiles,
    }
    if hasattr(row, "Structurally_Unique_ID"):
        mol_dict["Structurally_Unique_ID"] = str(row.Structurally_Unique_ID)

    return mol_dict
