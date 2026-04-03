"""Build per_frame_descriptors.pt from raw SASA/HB/MMPBSA per-frame files.

Scans the six descriptor folders ({env}_{desc}_iframe) under the data directory,
extracts per-frame features for each molecule, and saves a single .pt cache.

Only molecules with complete data across all 6 folders (2 envs × 3 descriptors)
are included. Incomplete molecules are logged and skipped.

Usage:
    python scripts/build_descriptor_cache.py \
        --data_dir /home/liuw/GitHub/Data/CycPeptMPDB_4D \
        --output data/per_frame_descriptors.pt
"""

import argparse
import logging
import pathlib
import re
import sys

import numpy as np
import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

EXPECTED_FRAMES = 100

ENVS = ["hexane", "water"]

DESCRIPTOR_FOLDERS = {
    "sasa": "{env}_sasa_iframe",
    "hb": "{env}_hb_iframe",
    "mmpbsa": "{env}_mmpbsa_iframe",
}

FILE_SUFFIXES = {
    "sasa": "_sasa.dat",
    "hb": "_hb.dat",
    "mmpbsa": "_mmpbsa.dat",
}

METADATA = {
    "npsa": "Non-Polar Surface Area (nm²)",
    "psa": "Polar Surface Area (nm²)",
    "hb": "Intramolecular hydrogen bond count",
    "da_pairs": "Intramolecular donor-acceptor pairs within distance cutoff",
    "epb": "Poisson-Boltzmann electrostatic solvation energy (kcal/mol)",
    "vdwaals": "Intramolecular van der Waals energy (kcal/mol)",
    "g_solv": "Solvation free energy: EPB + ENPOLAR + EDISPER (kcal/mol)",
}


def build_descriptor_cache(data_dir, output_path):
    """Build per-frame descriptor cache from raw files."""
    file_index = discover_molecule_files(data_dir)
    complete_ids = sorted(file_index.keys())
    logging.info(f"Complete molecules: {len(complete_ids)}")

    cache = {"metadata": METADATA}
    failures = []

    for mol_id in complete_ids:
        mol_data = {}
        ok = True
        for env in ENVS:
            paths = file_index[mol_id][env]
            try:
                sasa = parse_sasa(paths["sasa"])
                hb = parse_hb(paths["hb"])
                mmpbsa = parse_mmpbsa(paths["mmpbsa"])
            except Exception as exc:
                logging.warning(f"Skipping {mol_id} {env}: {exc}")
                failures.append({"id": mol_id, "env": env, "error": str(exc)})
                ok = False
                break
            mol_data[env] = {**sasa, **hb, **mmpbsa}
        if ok:
            cache[mol_id] = mol_data

    n_cached = len(cache) - 1  # exclude metadata key
    logging.info(f"Cached: {n_cached} molecules, failed: {len(failures)}")
    if failures:
        for f in failures:
            logging.info(f"  FAIL {f['id']} ({f['env']}): {f['error']}")

    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output_path)
    size_mb = output_path.stat().st_size / 1024 / 1024
    logging.info(f"Saved to {output_path} ({size_mb:.1f} MB)")


def discover_molecule_files(data_dir):
    """Scan descriptor folders and return file paths for complete molecules.

    Returns dict: {mol_id: {env: {"sasa": Path, "hb": Path, "mmpbsa": Path}}}
    Only molecules present in all 6 folders are included.
    """
    data_dir = pathlib.Path(data_dir)

    # Collect per-folder: {mol_id: filepath}
    per_folder = {}
    for env in ENVS:
        for desc, folder_template in DESCRIPTOR_FOLDERS.items():
            folder = data_dir / folder_template.format(env=env)
            if not folder.exists():
                raise FileNotFoundError(f"Missing folder: {folder}")
            suffix = FILE_SUFFIXES[desc]
            key = (env, desc)
            per_folder[key] = {}
            for f in folder.iterdir():
                if not f.name.endswith(suffix):
                    continue
                mol_id = extract_molecule_id(f.name)
                if mol_id is None:
                    continue
                per_folder[key][mol_id] = f

    # Intersect: molecules present in all 6 combinations
    id_sets = [set(v.keys()) for v in per_folder.values()]
    complete_ids = id_sets[0]
    for s in id_sets[1:]:
        complete_ids &= s

    total_union = id_sets[0]
    for s in id_sets[1:]:
        total_union |= s
    incomplete = total_union - complete_ids

    logging.info(f"Total unique IDs across all folders: {len(total_union)}")
    logging.info(f"Complete (all 6 folders): {len(complete_ids)}")
    if incomplete:
        logging.info(f"Incomplete (missing from some folders): {len(incomplete)}")
        for mol_id in sorted(incomplete):
            missing = []
            for (env, desc), ids in per_folder.items():
                if mol_id not in ids:
                    missing.append(f"{env}_{desc}")
            logging.info(f"  {mol_id}: missing {missing}")

    # Build nested dict
    file_index = {}
    for mol_id in complete_ids:
        file_index[mol_id] = {}
        for env in ENVS:
            file_index[mol_id][env] = {}
            for desc in DESCRIPTOR_FOLDERS:
                file_index[mol_id][env][desc] = per_folder[(env, desc)][mol_id]

    return file_index


def parse_sasa(path):
    """Parse SASA file, sort by numeric frame index.

    Returns {"npsa": ndarray(100,), "psa": ndarray(100,)}.
    """
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                raise ValueError(f"SASA line too short ({len(parts)} cols): {path}")
            label = parts[0]
            m = re.match(r"frame_(\d+)", label)
            if m is None:
                raise ValueError(f"Unexpected SASA frame label '{label}': {path}")
            frame_num = int(m.group(1))
            npsa = float(parts[2])
            psa = float(parts[3])
            rows.append((frame_num, npsa, psa))

    if len(rows) != EXPECTED_FRAMES:
        raise ValueError(f"Expected {EXPECTED_FRAMES} frames, got {len(rows)}: {path}")

    rows.sort(key=lambda r: r[0])
    npsa = np.array([r[1] for r in rows], dtype=np.float32)
    psa = np.array([r[2] for r in rows], dtype=np.float32)
    return {"npsa": npsa, "psa": psa}


def parse_hb(path):
    """Parse HB file (GROMACS gmx hbond output).

    Returns {"hb": ndarray(100,), "da_pairs": ndarray(100,)}.
    """
    hb_vals = []
    da_vals = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                raise ValueError(f"HB line too short ({len(parts)} cols): {path}")
            hb_vals.append(float(parts[1]))
            da_vals.append(float(parts[2]))

    if len(hb_vals) != EXPECTED_FRAMES:
        raise ValueError(f"Expected {EXPECTED_FRAMES} frames, got {len(hb_vals)}: {path}")

    return {
        "hb": np.array(hb_vals, dtype=np.float32),
        "da_pairs": np.array(da_vals, dtype=np.float32),
    }


def parse_mmpbsa(path):
    """Parse MMPBSA per-frame file (CSV with 2 header lines + 100 data rows).

    Extracts VDWAALS, EPB columns and computes G_solv = EPB + ENPOLAR + EDISPER.

    Returns {"epb": ndarray(100,), "vdwaals": ndarray(100,), "g_solv": ndarray(100,)}.
    """
    epb_vals = []
    vdw_vals = []
    gsolv_vals = []
    with open(path) as f:
        header1 = f.readline()  # "POISSON BOLTZMANN:"
        header2 = f.readline()  # Column names
        if "Frame #" not in header2:
            raise ValueError(f"Unexpected MMPBSA header: {path}")

        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 16:
                raise ValueError(
                    f"MMPBSA line too short ({len(parts)} cols): {path}"
                )
            # Columns: Frame#,BOND,ANGLE,DIHED,UB,IMP,CMAP,VDWAALS,EEL,1-4VDW,1-4EEL,EPB,ENPOLAR,EDISPER,Ggas,Gsolv,TOTAL
            #          0      1    2     3     4  5   6    7       8   9      10     11  12      13      14   15    16
            vdw_vals.append(float(parts[7]))
            epb_vals.append(float(parts[11]))
            enpolar = float(parts[12])
            edisper = float(parts[13])
            gsolv_vals.append(float(parts[11]) + enpolar + edisper)

    if len(epb_vals) != EXPECTED_FRAMES:
        raise ValueError(
            f"Expected {EXPECTED_FRAMES} frames, got {len(epb_vals)}: {path}"
        )

    return {
        "epb": np.array(epb_vals, dtype=np.float32),
        "vdwaals": np.array(vdw_vals, dtype=np.float32),
        "g_solv": np.array(gsolv_vals, dtype=np.float32),
    }


def extract_molecule_id(filename):
    """Extract CycPeptMPDB_ID from descriptor filename.

    Pattern: {year}_{author}_{ID}_{descriptor}.dat
    e.g. "2016_Furukawa_1294_mmpbsa.dat" -> "1294"
    """
    parts = filename.split("_", 2)
    if len(parts) < 3:
        return None
    m = re.match(r"(\d+)", parts[2])
    return m.group(1) if m else None


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    parser = argparse.ArgumentParser(description="Build per-frame descriptor cache")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Root directory containing {env}_{desc}_iframe folders")
    parser.add_argument("--output", type=str, required=True,
                        help="Output .pt file path")
    args = parser.parse_args()

    build_descriptor_cache(args.data_dir, args.output)


if __name__ == "__main__":
    main()
