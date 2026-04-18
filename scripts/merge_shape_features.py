"""Merge precomputed per-conformer shape features (R_g, asphericity) into the
existing 7-feature aux cache, producing a new 9-feature cache.

Inputs:
    data/CycPeptMPDB-4D_hexane+water_noH_aux.pt     (base, 7 aux features)
    data/CycPeptMPDB-4D_shape_features.pt           (from compute_shape_features.py)
Output:
    data/CycPeptMPDB-4D_hexane+water_noH_9aux.pt    (aux_feature_names grows 7 → 9)

Unit conversion:
    Shape features were computed in coordinate units (Å, Å²). The existing aux
    features follow a nm/nm² convention (e.g., PSA ≈ 1.3 nm² = 130 Å²).
    To keep units consistent inside the cache:
        R_g:          Å   -> nm    (divide by 10)
        asphericity:  Å²  -> nm²   (divide by 100)
"""

from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_CACHE_PATH = REPO_ROOT / "data" / "CycPeptMPDB-4D_hexane+water_noH_aux.pt"
SHAPE_PATH = REPO_ROOT / "data" / "CycPeptMPDB-4D_shape_features.pt"
OUT_PATH = REPO_ROOT / "data" / "CycPeptMPDB-4D_hexane+water_noH_9aux.pt"

NEW_FEATURE_NAMES = ["r_g", "asphericity"]
NEW_FEATURE_METADATA = {
    "r_g": "Radius of gyration (nm); all heavy atoms, equal weighting",
    "asphericity": "Asphericity (nm²); gyration-tensor λ3 - (λ1+λ2)/2",
}
RG_SCALE = 0.1      # Å → nm
ASPH_SCALE = 0.01   # Å² → nm²


def main() -> None:
    if not BASE_CACHE_PATH.is_file():
        raise FileNotFoundError(f"Base cache missing: {BASE_CACHE_PATH}")
    if not SHAPE_PATH.is_file():
        raise FileNotFoundError(f"Shape features missing: {SHAPE_PATH}")

    print(f"Loading base cache: {BASE_CACHE_PATH}")
    cache = torch.load(BASE_CACHE_PATH, weights_only=False, map_location="cpu")
    print(f"Loading shape features: {SHAPE_PATH}")
    shape = torch.load(SHAPE_PATH, weights_only=False, map_location="cpu")

    validate(cache, shape)

    envs = list(cache["envs"])
    shape_features = shape["shape_features"]
    base_names: list[str] = cache["aux_feature_names"]

    # -- per-molecule concatenation -----------------------------------------
    print(f"\nMerging shape features into {len(cache['molecules'])} molecules, "
          f"envs={envs}...")
    for mol in cache["molecules"]:
        mid = mol["CycPeptMPDB_ID"]
        shape_per_env = shape_features[mid]
        for env in envs:
            base_aux = torch.as_tensor(mol["aux_targets"][env], dtype=torch.float32)  # (N_conf, 7)
            shape_aux_raw = shape_per_env[env].to(torch.float32)                      # (N_conf, 2), [r_g_Å, asph_Å²]
            if shape_aux_raw.shape[0] != base_aux.shape[0]:
                raise ValueError(
                    f"Conformer count mismatch for mol {mid} env {env}: "
                    f"base={base_aux.shape[0]} shape={shape_aux_raw.shape[0]}"
                )
            shape_aux_nm = torch.stack(
                [shape_aux_raw[:, 0] * RG_SCALE, shape_aux_raw[:, 1] * ASPH_SCALE],
                dim=-1,
            )
            mol["aux_targets"][env] = torch.cat([base_aux, shape_aux_nm], dim=-1)

    # -- update top-level metadata ------------------------------------------
    cache["aux_feature_names"] = base_names + NEW_FEATURE_NAMES
    cache["aux_metadata"] = {**cache["aux_metadata"], **NEW_FEATURE_METADATA}
    cache["aux_norm_stats"] = {
        **cache["aux_norm_stats"],
        **compute_norm_stats(cache["molecules"], envs, base_names, NEW_FEATURE_NAMES),
    }

    # -- sanity: final tensor widths agree with names ------------------------
    expected_width = len(cache["aux_feature_names"])
    for mol in cache["molecules"]:
        for env in envs:
            w = mol["aux_targets"][env].shape[-1]
            if w != expected_width:
                raise ValueError(
                    f"Mol {mol['CycPeptMPDB_ID']} env {env}: got width {w}, "
                    f"expected {expected_width}"
                )

    torch.save(cache, OUT_PATH)
    print(f"\nSaved → {OUT_PATH}")
    print(f"  aux_feature_names ({len(cache['aux_feature_names'])}): "
          f"{cache['aux_feature_names']}")
    for name in NEW_FEATURE_NAMES:
        stats = cache["aux_norm_stats"][name]
        print(f"  norm_stats[{name}] = mean={stats['mean']:.4f} std={stats['std']:.4f}")


def validate(cache: dict, shape: dict) -> None:
    if list(cache["envs"]) != list(shape["envs"]):
        raise ValueError(
            f"envs disagree: cache={cache['envs']} shape={shape['envs']}"
        )
    if shape["feature_names"] != ["r_g", "asphericity"]:
        raise ValueError(f"unexpected shape feature_names: {shape['feature_names']}")
    cache_ids = {m["CycPeptMPDB_ID"] for m in cache["molecules"]}
    shape_ids = set(shape["shape_features"].keys())
    missing_in_shape = cache_ids - shape_ids
    missing_in_cache = shape_ids - cache_ids
    if missing_in_shape:
        raise ValueError(
            f"{len(missing_in_shape)} molecules in cache but not in shape file "
            f"(first few: {list(missing_in_shape)[:5]})"
        )
    if missing_in_cache:
        raise ValueError(
            f"{len(missing_in_cache)} molecules in shape file but not in cache "
            f"(first few: {list(missing_in_cache)[:5]})"
        )
    for name in NEW_FEATURE_NAMES:
        if name in cache["aux_feature_names"]:
            raise ValueError(f"'{name}' already present in base cache aux_feature_names")


def compute_norm_stats(
    molecules: list[dict],
    envs: list[str],
    base_names: list[str],
    new_names: list[str],
) -> dict[str, dict[str, float]]:
    """Per-feature mean/std across all (mol, env, conformer) rows in nm units."""
    base_n = len(base_names)
    per_feat: dict[str, list[torch.Tensor]] = {n: [] for n in new_names}
    for mol in molecules:
        for env in envs:
            aux = mol["aux_targets"][env]  # (N_conf, 9) after merge
            for i, name in enumerate(new_names):
                per_feat[name].append(aux[:, base_n + i])
    out: dict[str, dict[str, float]] = {}
    for name, chunks in per_feat.items():
        vals = torch.cat(chunks, dim=0)
        out[name] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return out


if __name__ == "__main__":
    main()
