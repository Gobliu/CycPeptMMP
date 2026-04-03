"""Preprocess CycPeptMPDB trajectory PDB files and save to cache files.

Run this once before training to avoid repeating slow PDB/trajectory parsing
on every run. Produces TWO cache files per env combination: one with hydrogens
removed (noH) and one with hydrogens kept (withH).

ALL trajectory frames are stored per molecule. n_conformers and
rep_frame_only are deferred to training time.

Each molecule is featurized and saved to a temp file individually to avoid
holding the full dataset in memory during torch.save (which doubles memory
due to pickling).

Usage:
    # Single env (default from config)
    python scripts/preprocess_trajectories.py

    # Multiple envs
    python scripts/preprocess_trajectories.py --env water hexane

    # Custom config file
    python scripts/preprocess_trajectories.py --config config/custom.yaml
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


def get_args():
    parser = argparse.ArgumentParser(description="Preprocess trajectory data and save cache")
    parser.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config" / "default.yaml"),
    )
    parser.add_argument("--env", nargs="+", type=str, help="Environments: water hexane (overrides config)")
    return parser.parse_args()


def featurize_to_temp(df, target_col, traj_dir, envs, remove_h, tag, temp_dir):
    """Featurize all molecules one at a time, saving each to a temp .pt file.

    Returns
    -------
    (saved_files, d_atom, failures)
        saved_files: list of Path to per-molecule .pt files (in order)
        d_atom: int, feature dimension from the first molecule
        failures: list of dicts with CycPeptMPDB_ID and error
    """
    from src.featurization import featurize_single_molecule

    h_tag = "noH" if remove_h else "withH"
    logging.info(f"Featurizing {len(df)} molecules ({h_tag}, envs={envs}) ...")

    saved_files = []
    failures = []
    d_atom = None

    for row in df.itertuples():
        cpmp_id = str(row.CycPeptMPDB_ID)
        try:
            mol_dict = featurize_single_molecule(
                row, target_col, envs, pathlib.Path(traj_dir), remove_h,
            )
        except Exception as exc:
            logging.warning(f"Skipping molecule {cpmp_id} ({tag}): {exc}")
            failures.append({"CycPeptMPDB_ID": cpmp_id, "error": str(exc)})
            continue

        if d_atom is None:
            d_atom = mol_dict["node_feat"].shape[1]

        out_path = temp_dir / f"{cpmp_id}_{tag}.pt"
        torch.save(mol_dict, out_path)
        saved_files.append(out_path)

    logging.info(
        f"Featurized {len(saved_files)} molecules, {len(failures)} skipped ({tag}). "
        f"d_atom={d_atom}"
    )
    return saved_files, d_atom, failures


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

    # Resolve env list from CLI or config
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

    temp_dir = pathlib.Path(tempfile.mkdtemp(prefix="preprocess_"))
    logging.info(f"Temp directory: {temp_dir}")

    try:
        for remove_h, tag in [(True, "noH"), (False, "withH")]:
            variant_temp = temp_dir / tag
            variant_temp.mkdir()

            saved_files, d_atom, failures = featurize_to_temp(
                df, data["target_col"], paths["traj_dir"], envs,
                remove_h, tag, variant_temp,
            )

            if not saved_files:
                raise RuntimeError(f"No molecules were successfully featurized ({tag}).")

            if failures:
                log_path = csv_path.parent / "preprocess_failures.log"
                with open(log_path, "a") as fh:
                    fh.write(f"\n--- {tag}, envs={envs} ---\n")
                    for entry in failures:
                        fh.write(f"  {entry['CycPeptMPDB_ID']}: {entry['error']}\n")
                logging.warning(
                    f"{len(failures)} molecule(s) failed ({tag}). "
                    f"Details appended to {log_path}"
                )

            output = out_dir / f"{csv_stem}_{env_str}_{tag}.pt"
            combine_temp_files(saved_files, d_atom, envs, output)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        logging.info("Cleaned up temp directory.")


if __name__ == "__main__":
    main()
