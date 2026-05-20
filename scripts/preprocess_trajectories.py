"""Preprocess CycPeptMPDB trajectory PDB files into the 72-d chemprop cache.

Builds the cache consumed by ```Loader3D` (PaiNN-side 3D featurization, from src.three_d_loader; Pair-3D
training): one ``.pt`` file with chemprop ``MultiHotAtomFeaturizer.v2`` 72-d
atom features, all trajectory frames per env, and per-env rep-frame indices.

Hydrogens are stripped (chemprop atom featurization is heavy-atom only). One
cache file per env combination is written (no withH variant).

Per-molecule data is featurized once and saved to a temp file individually,
then concatenated, to keep peak memory bounded by one molecule's frames.

Run under the ``chemprop`` env:
    source ~/miniforge3/etc/profile.d/conda.sh && conda activate chemprop
    python scripts/preprocess_trajectories.py --config config/default.yaml --env hexane water

Excludes 9 Kelly peptides whose source PDB structures contradict the SMILES
on the methylation pattern at variable positions 6 and 7. See
``docs/data-analysis/kelly-pdb-helm-mismatch.md`` for the smoking-gun analysis
against Kelly 2021 SI004.
"""

import argparse
import gc
import logging
import pathlib
import shutil
import sys
import tempfile

import pandas as pd
import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

# Kelly peptides whose Hexane/Water trajectory PDBs are built from the wrong
# combinatorial member at positions 6 and/or 7 (verified against Kelly 2021
# SI004 — see docs/data-analysis/kelly-pdb-helm-mismatch.md).
KNOWN_BAD_KELLY_IDS = frozenset(
    {6009, 6012, 6511, 6512, 6513, 6514, 6579, 6580, 7051}
)


def get_args():
    parser = argparse.ArgumentParser(description="Build the 72-d chemprop cache from trajectory PDBs")
    parser.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config" / "default.yaml"),
    )
    parser.add_argument("--env", nargs="+", type=str, help="Environments: water hexane (overrides config)")
    return parser.parse_args()


def featurize_to_temp(df, target_col, traj_dir, envs, temp_dir):
    """Featurize all molecules one at a time, saving each to a temp .pt file.

    Fail-fast: any per-molecule featurization error stops the script. Bad
    Kelly IDs (see ``KNOWN_BAD_KELLY_IDS``) are filtered out before
    featurization with an explicit log line.

    Returns
    -------
    (saved_files, d_atom)
        saved_files: list of Path to per-molecule .pt files (in order)
        d_atom: int, feature dimension from the first molecule (= 72)
    """
    from src.featurization import featurize_single_molecule_chemprop72d

    logging.info(f"Featurizing {len(df)} molecules (envs={envs}) ...")

    saved_files = []
    d_atom = None
    n_skipped_bad = 0

    for row in df.itertuples():
        cpmp_id = str(row.CycPeptMPDB_ID)
        if int(row.CycPeptMPDB_ID) in KNOWN_BAD_KELLY_IDS:
            n_skipped_bad += 1
            continue

        mol_dict = featurize_single_molecule_chemprop72d(
            row, target_col, envs, pathlib.Path(traj_dir),
        )

        if d_atom is None:
            d_atom = mol_dict["node_feat"].shape[1]

        out_path = temp_dir / f"{cpmp_id}.pt"
        torch.save(mol_dict, out_path)
        saved_files.append(out_path)

    logging.info(
        f"Featurized {len(saved_files)} molecules; "
        f"skipped {n_skipped_bad} known-bad Kelly IDs. d_atom={d_atom}"
    )
    return saved_files, d_atom


def combine_temp_files(saved_files, d_atom, envs, output_path):
    """Load per-molecule temp files and save as a single combined cache.

    Uses legacy torch.save format (no zipfile) to avoid buffering the
    entire serialized output in memory. The legacy Pickler streams
    directly to the file.
    """
    molecules = []
    for f in saved_files:
        molecules.append(torch.load(f, weights_only=False))

    cache = {"molecules": molecules, "d_atom": d_atom, "envs": sorted(envs)}
    torch.save(cache, output_path, _use_new_zipfile_serialization=False)
    del cache, molecules
    gc.collect()

    logging.info(f"Saved d_atom={d_atom}, envs={sorted(envs)} -> {output_path}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    args = get_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    paths = config["paths"]
    data = config["data"]

    if args.env:
        envs = args.env
    else:
        cfg_env = data["env"]
        envs = cfg_env if isinstance(cfg_env, list) else [cfg_env]

    out_dir = _REPO_ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = _REPO_ROOT / paths["csv_path"]
    csv_stem = csv_path.stem
    env_str = "+".join(sorted(envs))

    df = pd.read_csv(csv_path)
    if data["target_col"] not in df.columns:
        raise ValueError(
            f"Target column '{data['target_col']}' not found in CSV. "
            f"Columns: {list(df.columns)}"
        )

    temp_dir = pathlib.Path(tempfile.mkdtemp(prefix="preprocess_chemprop72d_"))
    logging.info(f"Temp directory: {temp_dir}")

    try:
        saved_files, d_atom = featurize_to_temp(
            df, data["target_col"], paths["traj_dir"], envs, temp_dir,
        )
        if not saved_files:
            raise RuntimeError("No molecules were featurized.")

        output = out_dir / f"{csv_stem}_{env_str}_noH_chemprop72d.pt"
        combine_temp_files(saved_files, d_atom, envs, output)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        logging.info("Cleaned up temp directory.")


if __name__ == "__main__":
    main()
