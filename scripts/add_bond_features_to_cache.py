"""Add 14-dim ``bond_features`` to an existing preprocessed cache.

Patches each molecule's dict in a ``preprocess_trajectories.py``-built ``.pt``
cache with a chemprop-style multi-hot bond-feature tensor (see
``src/featurization/bond_features.py`` for layout). Avoids the full
preprocessing rebuild — only re-parses one PDB frame per molecule to
recover the RDKit ``Mol`` whose atom indexing matches the cache.

Usage
-----
::

    python scripts/add_bond_features_to_cache.py \\
        --cache data/CycPeptMPDB-4D_hexane+water_noH_9aux.pt \\
        --csv   data/CycPeptMPDB-4D.csv \\
        --traj-dir /home/liuw/GitHub/Data/CycPeptMPDB_4D \\
        --out   data/CycPeptMPDB-4D_hexane+water_noH_9aux_bondfeat.pt

The ``--out`` path is required and **must differ from --cache** so the
input is never overwritten in-place; we only swap caches after every
peptide passes verification.

Why this script can patch the cache safely
------------------------------------------
The cache's atom indexing was set by ``pdb_loader.load_frames_from_traj_pdb``
when it parsed each PDB frame with ``Chem.MolFromPDBBlock`` and stripped
hydrogens via ``Chem.RemoveHs`` (with the ``_pdb_num_hs`` prop tracking
trick). If we apply the **identical** path to the **same** PDB file at the
same first MODEL, RDKit produces an identical atom indexing — by
construction. The four checks below verify that identity per peptide:

1. **Atom count match.** ``mol.GetNumAtoms()`` from the re-parsed PDB must
   equal ``cache_mol['node_feat'].shape[0]``. Catches RDKit version drift
   and any unexpected change in ``RemoveHs`` semantics.

2. **3D position match (the heavy hitter).** Per-atom 3D coordinates from
   the re-parsed first MODEL must match ``cache_mol['envs']['water'][0][1]``
   (the first water-env conformer's coords) within ``atol=1e-4`` Å.
   Positions are physically unique per atom, so this rules out **any atom
   permutation** that would produce a wrong-but-superficially-consistent
   bond_features tensor.

3. **Adjacency match.** ``bond_features[..., 0] == 0`` (real-bond mask)
   must match ``cache_mol['adj']`` off the diagonal. Catches subtle bond
   perception drift between RDKit calls (e.g., a bond being added or
   dropped during sanitization).

4. **Bond type match.** Per (i, j), ``bond_features[..., k] == 1`` for
   slot ``k ∈ {1, 2, 3, 4}`` must equal ``cache_mol['bond_types'] == k``
   for the corresponding integer code (1=SINGLE, 2=DOUBLE, 3=TRIPLE,
   4=AROMATIC). Catches single-vs-aromatic flips during re-perception.

If any peptide fails any check, the script raises **before** writing any
output file — the input cache is never modified, so re-running after
investigation is safe.

The remaining 9 dims of ``bond_features`` (conjugated, in-ring, stereo)
inherit alignment from checks 1–4: same atom indices, same RDKit
``Mol``, so they encode the same physical bonds.
"""

import argparse
import logging
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdmolops

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.featurization.bond_features import featurize_bonds_from_mol


_ENV_TO_TRAJ = {
    "water":  ("Water",  "H2O_Traj"),
    "hexane": ("Hexane", "Hexane_Traj"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache",    type=pathlib.Path, required=True,
                   help="Input cache .pt to patch (read-only).")
    p.add_argument("--csv",      type=pathlib.Path, required=True,
                   help="CycPeptMPDB-4D CSV (used to look up Source per CycPeptMPDB_ID).")
    p.add_argument("--traj-dir", type=pathlib.Path, required=True,
                   help="Trajectory root (e.g. /.../CycPeptMPDB_4D).")
    p.add_argument("--out",      type=pathlib.Path, required=True,
                   help="Output cache .pt (must differ from --cache).")
    return p.parse_args()


def parse_first_pdb_frame_mol(pdb_path: pathlib.Path, remove_h: bool):
    """Re-parse the first MODEL block of a trajectory PDB into an RDKit Mol.

    Mirrors ``pdb_loader.load_frames_from_traj_pdb``'s per-frame logic:
    ``Chem.MolFromPDBBlock(removeHs=False, sanitize=True)`` on the block,
    then the same ``_pdb_num_hs`` track-and-restore RemoveHs procedure
    when ``remove_h=True``.
    """
    text = pdb_path.read_text()

    # Slice out the first MODEL ... ENDMDL block.
    in_block = False
    block_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.startswith("MODEL"):
            in_block = True
            block_lines = [line]
            continue
        if in_block:
            block_lines.append(line)
            if line.startswith("ENDMDL"):
                break
    if not block_lines:
        raise ValueError(f"No MODEL block found in {pdb_path}")
    block = "".join(block_lines)

    mol = Chem.MolFromPDBBlock(block, removeHs=False, sanitize=True)
    if mol is None:
        raise ValueError(f"RDKit failed to parse first MODEL of {pdb_path}")
    if len(rdmolops.GetMolFrags(mol)) != 1:
        raise RuntimeError(f"First MODEL of {pdb_path} has disconnected fragments")

    if remove_h:
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 1:
                n_hs = sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 1)
                atom.SetUnsignedProp("_pdb_num_hs", n_hs)
        mol = Chem.RemoveHs(mol)
        for atom in mol.GetAtoms():
            if atom.HasProp("_pdb_num_hs"):
                atom.SetNumExplicitHs(atom.GetUnsignedProp("_pdb_num_hs"))
                atom.SetNoImplicit(True)
    return mol


def coords_from_mol(mol) -> np.ndarray:
    """Extract per-atom 3D coordinates as ``(N, 3)`` float32, atom-index ordered."""
    conf = mol.GetConformer()
    return np.array(
        [[conf.GetAtomPosition(k).x,
          conf.GetAtomPosition(k).y,
          conf.GetAtomPosition(k).z]
         for k in range(mol.GetNumAtoms())],
        dtype=np.float32,
    )


def verify_alignment(cpmp_id: str, mol, cache_mol: dict) -> None:
    """Run the four alignment checks. Raise on any mismatch."""
    # 1. Atom count
    n_cache = int(cache_mol["node_feat"].shape[0])
    n_mol = mol.GetNumAtoms()
    if n_mol != n_cache:
        raise ValueError(
            f"[{cpmp_id}] atom count mismatch: re-parsed mol has {n_mol}, "
            f"cache has {n_cache}."
        )

    # 2. 3D positions (water env, frame 0)
    cache_coords = cache_mol["envs"]["water"][0][1]   # (N, 3) float32
    new_coords = coords_from_mol(mol)
    if not np.allclose(cache_coords, new_coords, atol=1e-4):
        max_diff = float(np.abs(cache_coords - new_coords).max())
        raise ValueError(
            f"[{cpmp_id}] 3D position mismatch (max abs diff {max_diff:.2e} > 1e-4). "
            "Atom permutation likely; do not save."
        )


def verify_bond_features(cpmp_id: str, bf: np.ndarray, cache_mol: dict) -> None:
    """Checks 3 and 4: bond_features's null/type bits vs cache adj and bond_types."""
    n = bf.shape[0]
    off_diag = ~np.eye(n, dtype=bool)

    # 3. Adjacency match
    bf_has_bond  = (bf[..., 0] == 0)
    adj_has_bond = cache_mol["adj"].astype(bool)
    if not np.array_equal(bf_has_bond[off_diag], adj_has_bond[off_diag]):
        raise ValueError(
            f"[{cpmp_id}] adjacency mismatch between bond_features null-flag and cache adj."
        )

    # 4. Bond-type match (codes: 1=single, 2=double, 3=triple, 4=aromatic)
    bt = cache_mol["bond_types"]
    for code, slot in [(1, 1), (2, 2), (3, 3), (4, 4)]:
        if not np.array_equal(bf[..., slot] == 1, bt == code):
            raise ValueError(
                f"[{cpmp_id}] bond-type slot {slot} disagrees with cache bond_types == {code}."
            )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.out.resolve() == args.cache.resolve():
        raise ValueError("--out must differ from --cache (don't overwrite the input).")

    if not args.cache.exists():
        raise FileNotFoundError(f"Cache not found: {args.cache}")
    if not args.csv.exists():
        raise FileNotFoundError(f"CSV not found: {args.csv}")
    if not args.traj_dir.exists():
        raise FileNotFoundError(f"Traj dir not found: {args.traj_dir}")

    # Determine H-treatment from cache filename (matches MMPLoader's logic).
    cache_name_lc = args.cache.name.lower()
    if "noh" in cache_name_lc:
        remove_h = True
    elif "withh" in cache_name_lc:
        remove_h = False
    else:
        raise ValueError(
            f"Cannot infer H-treatment from cache filename '{args.cache.name}'; "
            "expected 'noH' or 'withH' substring."
        )
    logging.info(f"Cache H-handling: remove_h={remove_h}")

    # CSV: map CycPeptMPDB_ID -> Source (e.g. "2020_Townsend").
    df = pd.read_csv(args.csv)
    id_to_source = dict(zip(df["CycPeptMPDB_ID"].astype(str), df["Source"]))

    logging.info(f"Loading cache: {args.cache}")
    t0 = time.time()
    data = torch.load(args.cache, weights_only=False)
    logging.info(f"  loaded {len(data['molecules'])} molecules in {time.time()-t0:.1f} s")

    n = len(data["molecules"])
    failures: list[tuple[str, str]] = []

    t1 = time.time()
    for idx, cache_mol in enumerate(data["molecules"]):
        cpmp_id = str(cache_mol["CycPeptMPDB_ID"])
        if cpmp_id not in id_to_source:
            raise KeyError(f"[{cpmp_id}] not in CSV.")
        source = id_to_source[cpmp_id]

        # Build PDB path (we use the water env's first frame for verification).
        subdir, suffix = _ENV_TO_TRAJ["water"]
        pdb_path = args.traj_dir / subdir / "Trajectories" / f"{source}_{cpmp_id}_{suffix}.pdb"
        if not pdb_path.exists():
            raise FileNotFoundError(f"[{cpmp_id}] PDB not found at {pdb_path}")

        try:
            mol = parse_first_pdb_frame_mol(pdb_path, remove_h=remove_h)
            verify_alignment(cpmp_id, mol, cache_mol)
            bf = featurize_bonds_from_mol(mol)
            verify_bond_features(cpmp_id, bf, cache_mol)
        except Exception as exc:
            failures.append((cpmp_id, str(exc)))
            raise   # fail-fast: stop and inspect.

        cache_mol["bond_features"] = bf

        if (idx + 1) % 500 == 0:
            elapsed = time.time() - t1
            rate = (idx + 1) / elapsed
            eta = (n - idx - 1) / rate
            logging.info(
                f"  [{idx + 1}/{n}] {rate:.1f} peptides/s, ETA {eta:.0f} s"
            )

    logging.info(
        f"All {n} peptides patched and verified in {time.time()-t1:.1f} s "
        f"({n / max(time.time()-t1, 1e-9):.1f} peptides/s)."
    )

    logging.info(f"Saving cache to {args.out} ...")
    t2 = time.time()
    torch.save(data, args.out, _use_new_zipfile_serialization=False)
    logging.info(f"  saved in {time.time()-t2:.1f} s")
    logging.info("Done.")


if __name__ == "__main__":
    main()
