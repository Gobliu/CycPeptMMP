"""Compute per-conformer shape descriptors (R_g, asphericity) for the
CycPeptMPDB-4D cache and save to a separate .pt file for later merging.

Per-conformer, all heavy atoms equally weighted (matches the cache's noH input).
Definitions:
    centered = r_i - r_cm
    S = (1/N) * centered^T @ centered          (gyration tensor, 3x3)
    λ_1 ≤ λ_2 ≤ λ_3 = eigenvalues of S
    R_g (Å)         = sqrt(λ_1 + λ_2 + λ_3)
    asphericity (Å²) = λ_3 - (λ_1 + λ_2) / 2

Output schema:
    {
        "feature_names": ["r_g", "asphericity"],
        "envs": ["hexane", "water"],
        "shape_features": {
            CycPeptMPDB_ID (str): {
                "hexane": FloatTensor of shape (N_conf, 2),
                "water":  FloatTensor of shape (N_conf, 2),
            },
            ...
        },
    }
"""

from pathlib import Path
import time

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_PATH = REPO_ROOT / "data" / "CycPeptMPDB-4D_hexane+water_noH_aux.pt"
OUT_PATH = REPO_ROOT / "data" / "CycPeptMPDB-4D_shape_features.pt"


def main() -> None:
    if not CACHE_PATH.is_file():
        raise FileNotFoundError(f"Cache not found: {CACHE_PATH}")

    print(f"Loading cache: {CACHE_PATH}")
    cache = torch.load(CACHE_PATH, weights_only=False, map_location="cpu")
    molecules = cache["molecules"]
    envs = list(cache["envs"])
    n_mols = len(molecules)
    print(f"  molecules: {n_mols}, envs: {envs}")

    shape_features: dict[str, dict[str, torch.Tensor]] = {}
    t0 = time.time()
    total_conformers = 0

    for i, mol in enumerate(molecules):
        mid = mol["CycPeptMPDB_ID"]
        per_env: dict[str, torch.Tensor] = {}
        for env in envs:
            frames = mol["envs"][env]
            coords = torch.stack(
                [torch.as_tensor(frame[1], dtype=torch.float32) for frame in frames],
                dim=0,
            )
            per_env[env] = compute_rg_asphericity(coords)
            total_conformers += coords.shape[0]
        shape_features[mid] = per_env

        if (i + 1) % 500 == 0 or (i + 1) == n_mols:
            dt = time.time() - t0
            rate = total_conformers / dt if dt > 0 else 0.0
            print(f"  [{i + 1}/{n_mols}] {total_conformers} conformers, "
                  f"{rate:.0f} conf/s, elapsed {dt:.1f}s")

    out = {
        "feature_names": ["r_g", "asphericity"],
        "envs": envs,
        "shape_features": shape_features,
    }
    torch.save(out, OUT_PATH)
    print(f"\nSaved → {OUT_PATH}")
    print(f"  {len(shape_features)} molecules × {len(envs)} envs × ~N_conf × 2 features")

    summary(shape_features, envs)


def compute_rg_asphericity(coords: torch.Tensor) -> torch.Tensor:
    """Vectorized over a conformer batch.

    coords : (B, N, 3) float tensor, heavy atoms only, equal weighting.
    returns: (B, 2) float tensor with columns [r_g, asphericity].
    """
    if coords.dim() != 3 or coords.shape[-1] != 3:
        raise ValueError(f"Expected coords shape (B, N, 3), got {tuple(coords.shape)}")
    centered = coords - coords.mean(dim=1, keepdim=True)          # (B, N, 3)
    gyration = centered.transpose(-2, -1) @ centered              # (B, 3, 3)
    gyration = gyration / centered.shape[1]
    eig = torch.linalg.eigvalsh(gyration)                         # (B, 3), sorted asc
    r_g = torch.sqrt(eig.sum(dim=-1).clamp_min(0.0))
    asphericity = eig[:, 2] - 0.5 * (eig[:, 0] + eig[:, 1])
    return torch.stack([r_g, asphericity], dim=-1).to(torch.float32)


def summary(
    shape_features: dict[str, dict[str, torch.Tensor]],
    envs: list[str],
) -> None:
    print("\n=== Summary (global) ===")
    for env in envs:
        all_vals = torch.cat([v[env] for v in shape_features.values()], dim=0)
        rg = all_vals[:, 0]
        asph = all_vals[:, 1]
        print(f"  {env:>7} | r_g: mean={rg.mean():.3f} std={rg.std():.3f} "
              f"min={rg.min():.3f} max={rg.max():.3f}  |  "
              f"asphericity: mean={asph.mean():.3f} std={asph.std():.3f} "
              f"min={asph.min():.3f} max={asph.max():.3f}")


if __name__ == "__main__":
    main()
