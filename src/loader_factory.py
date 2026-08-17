"""Build the peptide loader that matches a config's ``backbone.kind``.

The five backbone kinds share three data modalities. What actually differs
between them is the loader class and its featurization, not the backbone:

    chemprop2d           -> ChempropLoader  (chemprop BatchMolGraph)
    attentivefp, gin_vn  -> PyGLoader       (OGB-featurized PyG Batch)
    graphgps             -> PyGLoader       + RWSE positional encoding
    painn3d              -> Loader3D        (3D dict + per-epoch frame sampling)

Pair and Single build the same three classes with different arguments, so
they get one factory each. Pair passes ``data.sources``, which makes the
loader populate ``edge_pools`` as well; Single passes the regression target
column plus the ``allowed_pids`` filter that keeps the Single peptide pool
aligned with the pair graphs.

Everything else that used to be per-backbone — moving a batch to the GPU,
switching frame-sampling modes — is a method on the loader itself
(``loader.to_device`` / ``loader.set_train_mode`` / ``loader.set_eval_mode``),
so callers never branch on ``backbone.kind`` at all.

Loader modules are imported inside each branch on purpose: the ``chemprop``
and ``mmp-unified`` conda envs each lack the other's dependencies, so a
top-level import of all three would break both.
"""

from __future__ import annotations

from pathlib import Path

MODALITY_BY_BACKBONE = {
    "chemprop2d":  "chemprop",
    "attentivefp": "pyg",
    "gin_vn":      "pyg",
    "graphgps":    "pyg",
    "painn3d":     "painn3d",
}


def build_pair_loader(cfg: dict, repo_root: Path):
    """Loader for Pair training/inference: featurization + ``edge_pools``."""
    modality = _modality(cfg)
    split_csv = _resolve_split_csv(cfg, repo_root)
    sources = _resolve_sources(cfg, repo_root)
    clamp_min_absdiff = cfg["data"].get("clamp_min_absdiff")

    if modality == "chemprop":
        from src.chemprop_loader import ChempropLoader
        return ChempropLoader(
            split_csv=split_csv,
            split_k=cfg["data"]["split_k"],
            sources=sources,
            clamp_min_absdiff=clamp_min_absdiff,
        )
    if modality == "pyg":
        from src.pyg_loader import PyGLoader
        return PyGLoader(
            split_csv=split_csv,
            split_k=cfg["data"]["split_k"],
            rwse_walk_length=_rwse_walk_length(cfg),
            sources=sources,
            clamp_min_absdiff=clamp_min_absdiff,
        )
    from src.three_d_loader import Loader3D
    return Loader3D(
        split_csv=split_csv,
        split_k=cfg["data"]["split_k"],
        cache_pt=_resolve_cache_pt(cfg, repo_root),
        frame_envs=cfg["data"]["frame_envs"],
        cutoff=cfg["data"]["cutoff"],
        frame_seed=cfg["training"]["seed"],
        sources=sources,
        clamp_min_absdiff=clamp_min_absdiff,
    )


def build_single_loader(cfg: dict, allowed_pids: set[int], repo_root: Path):
    """Loader for Single training/inference: featurization + ``PAMPA_norm`` targets.

    ``allowed_pids`` restricts the peptide pool to those appearing in at least
    one pair-graph edge, so Single and Pair train on the same peptide universe.
    """
    modality = _modality(cfg)
    split_csv = _resolve_split_csv(cfg, repo_root)

    if modality == "chemprop":
        from src.chemprop_loader import ChempropLoader
        return ChempropLoader(
            split_csv=split_csv,
            split_k=cfg["data"]["split_k"],
            target_col="PAMPA_norm",
            allowed_pids=allowed_pids,
        )
    if modality == "pyg":
        from src.pyg_loader import PyGLoader
        return PyGLoader(
            split_csv=split_csv,
            split_k=cfg["data"]["split_k"],
            target_col="PAMPA_norm",
            rwse_walk_length=_rwse_walk_length(cfg),
            allowed_pids=allowed_pids,
        )
    from src.three_d_loader import Loader3D
    return Loader3D(
        split_csv=split_csv,
        split_k=cfg["data"]["split_k"],
        cache_pt=_resolve_cache_pt(cfg, repo_root),
        frame_envs=cfg["data"]["frame_envs"],
        cutoff=cfg["data"]["cutoff"],
        frame_seed=cfg["training"]["seed"],
        target_col="PAMPA_norm",
        allowed_pids=allowed_pids,
    )


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------
def _modality(cfg: dict) -> str:
    kind = cfg["backbone"]["kind"]
    if kind not in MODALITY_BY_BACKBONE:
        raise KeyError(
            f"unknown backbone.kind {kind!r}; "
            f"expected one of {sorted(MODALITY_BY_BACKBONE)}"
        )
    return MODALITY_BY_BACKBONE[kind]


def _rwse_walk_length(cfg: dict) -> int | None:
    """RWSE walk length for graphgps; None for the other PyG backbones."""
    if cfg["backbone"]["kind"] != "graphgps":
        return None
    return int(cfg["backbone"]["graphgps"]["rwse_walk_length"])


def _resolve_split_csv(cfg: dict, repo_root: Path) -> Path:
    return _anchor(cfg["paths"]["split_csv"], repo_root)


def _resolve_cache_pt(cfg: dict, repo_root: Path) -> Path:
    return _anchor(cfg["paths"]["cache_pt"], repo_root)


def _resolve_sources(cfg: dict, repo_root: Path) -> dict[str, dict]:
    """Anchor each source's ``graph_pkl`` so the YAML can use relative paths."""
    return {
        name: {
            "graph_pkl": _anchor(src["graph_pkl"], repo_root),
            "pair_dist_cutoff": src["pair_dist_cutoff"],
        }
        for name, src in cfg["data"]["sources"].items()
    }


def _anchor(path: str, repo_root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else repo_root / p
