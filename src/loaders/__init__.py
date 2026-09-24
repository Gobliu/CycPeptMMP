"""Data loaders, molecular featurizers, and training datasets."""

# Core components that require only torch and pandas
from src.loaders.peptide_table import PeptideTable
from src.loaders.base_loader import PeptideLoader
from src.loaders.pair_dataset import (
    BUCKETS,
    EdgeUniformPairDataset,
    PairEdgeDataset,
    REGIMES,
    build_edge_uniform_dataloader,
    build_pair_dataloader,
    clipped_endpoint_mask,
    collate_edges,
    edge_bucket,
    load_edge_pools,
    load_pair_graph_pids,
)
from src.loaders.all_pairs_dataset import AllPairsDataset, build_all_pairs_dataloader
from src.loaders.single_dataset import SinglePeptideDataset, build_single_dataloader
from src.loaders.loader_factory import build_pair_loader, build_single_loader

# Lazy export for modality-specific featurizers that require optional dependencies:
# - chemprop_loader requires chemprop
# - pyg_loader requires torch_geometric & ogb
_LAZY_EXPORTS = {
    "ChempropLoader": ("src.loaders.chemprop_loader", "ChempropLoader"),
    "featurize_smiles_to_bmg": ("src.loaders.chemprop_loader", "featurize_smiles_to_bmg"),
    "PyGLoader": ("src.loaders.pyg_loader", "PyGLoader"),
    "smiles_to_pyg_data": ("src.loaders.pyg_loader", "smiles_to_pyg_data"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_path, attr_name = _LAZY_EXPORTS[name]
        import importlib
        mod = importlib.import_module(module_path)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# The four lazy names are deliberately absent from ``__all__``: listing them
# would make ``from src.loaders import *`` resolve every one of them, importing
# chemprop and torch_geometric together, which no single env has (see
# loader_factory's module docstring). Import them by name instead --
# ``from src.loaders import ChempropLoader`` works via ``__getattr__`` above.
__all__ = [
    "PeptideTable",
    "PeptideLoader",
    "BUCKETS",
    "EdgeUniformPairDataset",
    "PairEdgeDataset",
    "REGIMES",
    "build_edge_uniform_dataloader",
    "build_pair_dataloader",
    "clipped_endpoint_mask",
    "collate_edges",
    "edge_bucket",
    "load_edge_pools",
    "load_pair_graph_pids",
    "AllPairsDataset",
    "build_all_pairs_dataloader",
    "SinglePeptideDataset",
    "build_single_dataloader",
    "build_pair_loader",
    "build_single_loader",
]
