"""Out-of-distribution test on the Taechalertpaisarn source (never in training).

Tae (50 peptides, 885 within-Tae pairs) is a held-out source: its peptide IDs
are absent from the 5-source training CSV, so every 5-source noclip model has
never seen a Tae peptide. Real labels (only 1/50 clipped), so this is the
meaningful robustness test (unlike the censored tail).

For each of the 10 split-models per backbone:
  * Single: predict y for the 50 Tae peptides directly (y-level OOD).
  * Pair:   predict Delta_y for the 885 within-Tae pairs (native).
  * Single-Delta: reconstruct Delta_y on those same pairs by subtraction
    (y_pred[i] - y_pred[j]) -- the R3 / both-unseen case, no anchors exist OOD.
Compare single-Delta vs pair-Delta on identical pairs (the matched-pair OOD
question), paired over the 10 split-models. Also report single y-level OOD.

chemprop2d -> run in `chemprop`; the other backbones -> `mmp-unified`.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import ttest_rel

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.single_model import SingleModel                    # noqa: E402
from src.pair_model import PairModel                        # noqa: E402
from src.performance_metrics import compute_mae, compute_spearman  # noqa: E402
from scripts.main_train_single import _SINGLE_BACKEND       # noqa: E402
from scripts.main_train_pair import _BACKEND                # noqa: E402
from scripts.main_infer_pair import _predict_edges          # noqa: E402

_D = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
TAE_SRC_CSV = _D / "taechalertpaisarn_only.csv"
TAE_GRAPH   = _D / "taechalertpaisarn_pair_graph.pkl"
TAE_ALLTEST = _REPO_ROOT / "experiments" / "_ood_tae" / "taechalertpaisarn_alltest.csv"

# (kind, single_run, pair_run)
BACKBONES = [
    ("chemprop2d", "single_chemprop_noclip_ep3000", "mmp_chemprop_noclip_ep3000"),
]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _make_alltest_csv()
    tae = pd.read_csv(TAE_SRC_CSV)
    pampa_true = dict(zip(tae["CycPeptMPDB_ID"].astype(int), tae["PAMPA_norm"].astype(float)))
    tae_pids = set(pampa_true)

    for kind, single_run, pair_run in BACKBONES:
        print(f"\n{'='*72}\nOOD = Taechalertpaisarn | backbone = {kind}\n{'='*72}")
        rows = {"sgl_y_mae": [], "sgl_y_sp": [], "sgl_d_mae": [], "sgl_d_sp": [],
                "pr_d_mae": [], "pr_d_sp": []}
        for k in range(10):
            y_pred = _single_y(kind, single_run, k, tae_pids, device)      # {pid: y}
            edges, dpred = _pair_delta(kind, pair_run, k, device)          # df, np
            true_d = edges["pampa_diff"].to_numpy(float)
            ii = edges["id_i"].astype(int).to_numpy()
            jj = edges["id_j"].astype(int).to_numpy()
            sgl_d = np.array([y_pred[i] - y_pred[j] for i, j in zip(ii, jj)])
            yk = np.array([y_pred[p] for p in tae["CycPeptMPDB_ID"].astype(int)])
            yt = tae["PAMPA_norm"].to_numpy(float)
            rows["sgl_y_mae"].append(compute_mae(yk, yt))
            rows["sgl_y_sp"].append(compute_spearman(yk, yt))
            rows["sgl_d_mae"].append(compute_mae(sgl_d, true_d))
            rows["sgl_d_sp"].append(compute_spearman(sgl_d, true_d))
            rows["pr_d_mae"].append(compute_mae(dpred, true_d))
            rows["pr_d_sp"].append(compute_spearman(dpred, true_d))
        _report(rows, n_pep=len(tae_pids), n_pair=len(edges))


def _report(r: dict, n_pep: int, n_pair: int) -> None:
    m = {k: (np.mean(v), np.std(v, ddof=1)) for k, v in r.items()}
    print(f"\nSingle y-level OOD (n={n_pep} peptides):  "
          f"MAE {m['sgl_y_mae'][0]:.4f}±{m['sgl_y_mae'][1]:.4f}   "
          f"Spearman {m['sgl_y_sp'][0]:.4f}±{m['sgl_y_sp'][1]:.4f}")
    print(f"\nDelta-level OOD (n={n_pair} within-Tae pairs, mean±std over 10 split-models):")
    print(f"  {'method':<14}{'MAE':>18}{'Spearman':>18}")
    print(f"  {'single (sub)':<14}{m['sgl_d_mae'][0]:>9.4f}±{m['sgl_d_mae'][1]:.4f}"
          f"{m['sgl_d_sp'][0]:>9.4f}±{m['sgl_d_sp'][1]:.4f}")
    print(f"  {'pair (native)':<14}{m['pr_d_mae'][0]:>9.4f}±{m['pr_d_mae'][1]:.4f}"
          f"{m['pr_d_sp'][0]:>9.4f}±{m['pr_d_sp'][1]:.4f}")
    # paired pair - single on the 10 split-models
    for met, a, b in [("MAE", r["pr_d_mae"], r["sgl_d_mae"]),
                      ("Spearman", r["pr_d_sp"], r["sgl_d_sp"])]:
        d = np.array(a) - np.array(b)
        t, p = ttest_rel(a, b)
        print(f"  paired Δ({met}) pair-single = {d.mean():+.4f}  (t={t:.2f}, p={p:.3g})")


def _single_y(kind, run, k, allowed_pids, device) -> dict[int, float]:
    run_dir = _REPO_ROOT / "experiments" / run / f"split{k}" / "run_0"
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg["paths"]["split_csv"] = str(TAE_ALLTEST)
    cfg["data"]["split_k"] = k
    hooks = _SINGLE_BACKEND[kind]
    loader = hooks["build_loader"](cfg, allowed_pids)
    model = SingleModel(cfg["backbone"], cfg["head"]).to(device)
    state = torch.load(run_dir / "best_ckpt.pth", weights_only=False, map_location=device)
    model.load_state_dict(state["model"])
    model.eval(); hooks["set_eval_mode"](loader)
    preds = []
    with torch.no_grad():
        for batch_in, _ in loader.iter_peptide_batches(loader.all_pids, batch_size=256, shuffle=False, seed=0):
            preds.append(model(hooks["to_device"](batch_in, device)).cpu().numpy())
    meta = pd.DataFrame(loader.meta)
    return dict(zip(meta["CycPeptMPDB_ID"].astype(int), np.concatenate(preds)))


def _pair_delta(kind, run, k, device):
    run_dir = _REPO_ROOT / "experiments" / run / f"split{k}" / "run_0"
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg["data"]["sources"] = {"taechalertpaisarn": {"graph_pkl": str(TAE_GRAPH), "pair_dist_cutoff": 3}}
    cfg["paths"]["split_csv"] = str(TAE_ALLTEST)
    cfg["data"]["split_k"] = k
    backend = _BACKEND[kind]
    loader = backend["build_loader"](cfg, _REPO_ROOT)
    backend["set_eval_mode"](loader)
    model = PairModel(backbone_cfg=cfg["backbone"], head_cfg=cfg["head"]).to(device)
    state = torch.load(run_dir / "best_epoch_ckpt.pth", weights_only=False, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    edges = loader.edge_pools["R3_test"]   # all Tae endpoints are test -> all pairs here
    dpred, _ = _predict_edges(model, edges, loader, backend, device)
    return edges.reset_index(drop=True), dpred


def _make_alltest_csv() -> None:
    TAE_ALLTEST.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TAE_SRC_CSV)
    for k in range(10):
        df[f"strat_split_{k}"] = "test"
    df.to_csv(TAE_ALLTEST, index=False)


if __name__ == "__main__":
    main()
