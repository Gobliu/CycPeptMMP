"""Pair (mmp) analogue of analyze_single_clipped_holdout.py.

How does the Pair model predict the y of HELD-OUT clipped peptides, so it can
be compared to the Single result on the same peptides?

The Pair model predicts Delta_y, not y. To get a per-peptide y for a clipped
test peptide we use the same anchor reconstruction as main_perf
(``delta_y_to_y``): for each R2_test edge (clipped_test_peptide, train_anchor),
the model's Delta_y plus the anchor's true PAMPA_norm gives one y estimate;
average over the peptide's train neighbours.

Wrinkle: the noclip pair graphs drop every clipped-endpoint edge, so a clipped
peptide has NO neighbours there. We therefore build the loader on the CLIP
pair graphs (which keep those edges) and run the *noclip-trained* checkpoint
over them — i.e. the held-out / unseen setting for the noclip model (it never
trained on any clipped-endpoint pair). Only one pair model exists (noclip);
the train script forbids a clip pair model.

chemprop2d -> run in the `chemprop` env. Edit constants below for others.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.pair_model import PairModel                        # noqa: E402
from src.performance_metrics import delta_y_to_y            # noqa: E402
from scripts.main_train_pair import _BACKEND                # noqa: E402
from scripts.main_infer_pair import _predict_edges          # noqa: E402

CSV = pathlib.Path(
    "/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D_postWuXi.csv"
)
PAIR_NOCLIP_RUN = "mmp_chemprop_noclip_ep3000"   # only noclip pair models exist
RUN_VERSION = 0


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pep = pd.read_csv(CSV)
    pampa_true = dict(
        zip(pep["CycPeptMPDB_ID"].astype(int), pep["PAMPA_norm"].astype(float))
    )
    clipped_pids = set(
        pep.loc[pep["PAMPA_norm"].abs() == 1.0, "CycPeptMPDB_ID"].astype(int)
    )
    print(f"clipped peptides: {len(clipped_pids)} | pair run: {PAIR_NOCLIP_RUN}")

    out = []
    for k in range(10):
        run_dir = _REPO_ROOT / "experiments" / PAIR_NOCLIP_RUN / f"split{k}" / f"run_{RUN_VERSION}"
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        # noclip -> clip graphs so clipped-endpoint edges are present
        for s in cfg["data"]["sources"].values():
            s["graph_pkl"] = s["graph_pkl"].replace("_noclip_pair_graph.pkl", "_pair_graph.pkl")
        backend = _BACKEND[cfg["backbone"]["kind"]]
        loader = backend["build_loader"](cfg, _REPO_ROOT)
        backend["set_eval_mode"](loader)

        model = PairModel(backbone_cfg=cfg["backbone"], head_cfg=cfg["head"]).to(device)
        state = torch.load(run_dir / "best_epoch_ckpt.pth", weights_only=False, map_location=device)
        model.load_state_dict(state["model_state_dict"])

        role_col = f"strat_split_{k}"
        roles = dict(zip(pep["CycPeptMPDB_ID"].astype(int), pep[role_col]))
        train_pids = {p for p, r in roles.items() if r == "train"}
        clipped_test = {p for p in clipped_pids if roles.get(p) == "test"}

        # R2_test edges touching a clipped test peptide => (clipped_test, train_anchor)
        edges = loader.edge_pools["R2_test"]
        m = edges["id_i"].astype(int).isin(clipped_test) | edges["id_j"].astype(int).isin(clipped_test)
        sub = edges[m]
        if len(sub) == 0:
            continue
        delta_pred, _ = _predict_edges(model, sub, loader, backend, device)
        preds = pd.DataFrame({
            "id_i": sub["id_i"].astype(int).to_numpy(),
            "id_j": sub["id_j"].astype(int).to_numpy(),
            "delta_y_pred": delta_pred,
        })
        recon = delta_y_to_y(preds, pampa_true, train_pids, clipped_test)
        recon = recon[recon["n_neighbors"] > 0].copy()
        recon["true"] = recon["pid"].map(pampa_true)
        recon["split"] = k
        out.append(recon)

    allp = pd.concat(out, ignore_index=True)
    print(f"\nreconstructed y for {len(allp)} (clipped test peptide, split) instances "
          f"| mean train-neighbours used = {allp['n_neighbors'].mean():.1f}")
    _report(allp)


def _report(allp: pd.DataFrame) -> None:
    for sign, label in [(-1.0, "LOWER-CLIPPED (true = -1)"),
                        (+1.0, "UPPER-CLIPPED (true = +1)")]:
        s = allp[allp["true"] == sign]
        if len(s) == 0:
            continue
        p = s["y_pred"].to_numpy()
        exact = np.abs(p - sign).mean()
        cens_mae = (np.maximum(0.0, p - sign).mean() if sign < 0
                    else np.maximum(0.0, sign - p).mean())
        cens_ok = (p <= sign).mean() if sign < 0 else (p >= sign).mean()
        print(f"\n{label}   n = {len(p)}")
        print(f"  {'model':<14}{'mean_pred':>11}{'exact_MAE':>11}"
              f"{'cens_MAE':>10}{'cens_ok%':>10}")
        print(f"  {'pair (mmp)':<14}{p.mean():>11.4f}{exact:>11.4f}"
              f"{cens_mae:>10.4f}{cens_ok * 100:>9.1f}%")


if __name__ == "__main__":
    main()
