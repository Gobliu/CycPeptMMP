"""Score the wide-cutoff (d <= 6) pair graph with the d <= 3 checkpoints.

The benchmark models were trained on edges with pair distance at most 3.
``CycPeptMPDB_4D_dist6`` holds the same seven graphs rebuilt with the cutoff
at 6, so the extra edges are pairs the models have never been trained on at
any distance. Running the existing checkpoints over them answers how far the
pair head generalizes before its prediction is no better than the
single-molecule model's, without retraining anything.

Only ``R2_test`` is scored: those are the edges joining a training peptide to
an unseen one, which is the regime both figures use. Predictions go to
``experiments/dist6_inference/<backbone>_r2_test.pkl``; nothing under the
training run directories is touched.
"""

import pathlib
import sys

import pandas as pd
import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.loaders import build_pair_loader          # noqa: E402
from src.pair_inference import predict_edges        # noqa: E402
from src.pair_model import PairModel                # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402

BACKBONES = {
    "chemprop":    "pair_chemprop2d_7sources_h1024_cos1000",
    "gin_vn":      "pair_gin_vn_7sources_h1024_cos1000",
    "graphgps":    "pair_graphgps_lr3e4_7sources_h1024_cos1000",
    "attentivefp": "pair_attentivefp_7sources_h1024_cos1000",
}
REGIME = "R2_test"


def score_all_backbones(graph_dir: pathlib.Path, cutoff: int, splits: range,
                        out_dir: pathlib.Path, batch_size: int) -> None:
    """Score every backbone and split, one output file per backbone."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name, run_name in BACKBONES.items():
        frames = [
            score_one_split(_REPO_ROOT / "experiments" / run_name / f"split{k}" / "run_0",
                            graph_dir, cutoff, device, batch_size).assign(split=k)
            for k in splits
        ]
        out_path = out_dir / f"{name}_r2_test.pkl"
        pd.concat(frames, ignore_index=True).to_pickle(out_path)
        print(f"{name}: wrote {out_path}", flush=True)


def score_one_split(run_dir: pathlib.Path, graph_dir: pathlib.Path, cutoff: int,
                    device: torch.device, batch_size: int) -> pd.DataFrame:
    """Load one checkpoint and score its R2_test edges on the wide graph."""
    cfg = widened_config(run_dir / "config.yaml", graph_dir, cutoff)
    loader = build_pair_loader(cfg, _REPO_ROOT)
    edges = loader.edge_pools[REGIME]

    model = PairModel(backbone_cfg=cfg["backbone"], head_cfg=cfg["head"]).to(device)
    model.load_state_dict(load_checkpoint(run_dir / "best_epoch_ckpt.pth", device=device)["model_state_dict"])

    print(f"  {run_dir.parent.name}: {len(edges)} {REGIME} edges", flush=True)
    return pd.DataFrame({
        "source":       edges["source"].to_numpy(),
        "dis":          edges["dis"].astype(int).to_numpy(),
        "id_i":         edges["id_i"].astype(int).to_numpy(),
        "id_j":         edges["id_j"].astype(int).to_numpy(),
        "delta_y_pred": predict_edges(model, edges, loader, device, batch_size=batch_size),
        "delta_y_true": edges["pampa_diff"].to_numpy(),
    })


def widened_config(cfg_path: pathlib.Path, graph_dir: pathlib.Path, cutoff: int) -> dict:
    """The run's saved config with its graphs and distance cutoff replaced."""
    cfg = yaml.safe_load(cfg_path.read_text())
    for source, entry in cfg["data"]["sources"].items():
        entry["graph_pkl"] = str(graph_dir / f"{source}_pair_graph.pkl")
        entry["pair_dist_cutoff"] = cutoff
    return cfg


if __name__ == "__main__":
    GRAPH_DIR = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D_dist6")
    CUTOFF = 6
    SPLITS = range(10)
    OUT_DIR = _REPO_ROOT / "experiments" / "dist6_inference"
    BATCH_SIZE = 512

    score_all_backbones(GRAPH_DIR, CUTOFF, SPLITS, OUT_DIR, BATCH_SIZE)
