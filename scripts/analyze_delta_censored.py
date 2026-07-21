"""Censored Delta_y eval including clipped pairs (5-source pool). R2 or R3.

Three regimes from the clipping doc:
  neither clipped : exact error  |pred - Delta_obs|
  one clipped     : one-sided hinge. Clipping truncates |Delta| toward 0, so the
                    true Delta is MORE extreme than observed; only penalize a
                    prediction LESS extreme than the bound.
                      upper bound (true <= Delta_obs): err = max(0, pred - Delta_obs)
                        when i is lower-clipped OR j is upper-clipped
                      lower bound (true >= Delta_obs): err = max(0, Delta_obs - pred)
                        when j is lower-clipped OR i is upper-clipped
  both clipped    : DROP (Delta undetermined).

REGIME = R3_test -> single-Delta = y_i_pred - y_j_pred (both endpoints unseen).
REGIME = R2_test -> single-Delta = anchor-truth: the train endpoint contributes
  its measured PAMPA_norm, the test endpoint the model's y_pred (matches
  performance_metrics.y_to_delta_y). pair-Delta is native in both.

chemprop2d -> chemprop env; graphgps/gin_vn/attentivefp -> mmp-unified.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import ttest_rel

_REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src.single_model import SingleModel                    # noqa: E402
from src.pair_model import PairModel                        # noqa: E402
from src.pair_edge_sampler import load_pair_graph_pids      # noqa: E402
from scripts.main_train_single import _SINGLE_BACKEND       # noqa: E402
from scripts.main_train_pair import _BACKEND                # noqa: E402
from scripts.main_infer_pair import _predict_edges          # noqa: E402

REGIME = "R2_test"
# (label, single_run, pair_run)
BACKBONES = [
    ("chemprop", "single_chemprop_noclip_ep3000", "mmp_chemprop_noclip_ep3000"),
]


def _clip_cfg(run: str, k: int) -> dict:
    p = _REPO / "experiments" / run / f"split{k}" / "run_0" / "config.yaml"
    cfg = yaml.safe_load(p.read_text())
    for s in cfg["data"]["sources"].values():
        s["graph_pkl"] = s["graph_pkl"].replace("_noclip_pair_graph.pkl", "_pair_graph.pkl")
    return cfg


def _roles(cfg: dict, k: int) -> dict[int, str]:
    csv = pathlib.Path(cfg["paths"]["split_csv"])
    if not csv.is_absolute():
        csv = _REPO / csv
    df = pd.read_csv(csv)
    return dict(zip(df["CycPeptMPDB_ID"].astype(int), df[f"strat_split_{k}"]))


@torch.no_grad()
def _single_ypred(single_run: str, k: int, device):
    cfg = _clip_cfg(single_run, k)
    allowed = load_pair_graph_pids(cfg["data"]["sources"], _REPO)
    hooks = _SINGLE_BACKEND[cfg["backbone"]["kind"]]
    loader = hooks["build_loader"](cfg, allowed)
    model = SingleModel(cfg["backbone"], cfg["head"]).to(device)
    st = torch.load(_REPO / "experiments" / single_run / f"split{k}" / "run_0" / "best_ckpt.pth",
                    weights_only=False, map_location=device)
    model.load_state_dict(st["model"]); model.eval(); hooks["set_eval_mode"](loader)
    preds = []
    for b, _ in loader.iter_peptide_batches(loader.all_pids, batch_size=256, shuffle=False, seed=0):
        preds.append(model(hooks["to_device"](b, device)).cpu().numpy())
    meta = pd.DataFrame(loader.meta)
    return dict(zip(meta["CycPeptMPDB_ID"].astype(int), np.concatenate(preds)))


@torch.no_grad()
def _pair_delta(pair_run: str, k: int, device):
    cfg = _clip_cfg(pair_run, k)
    backend = _BACKEND[cfg["backbone"]["kind"]]
    loader = backend["build_loader"](cfg, _REPO); backend["set_eval_mode"](loader)
    model = PairModel(backbone_cfg=cfg["backbone"], head_cfg=cfg["head"]).to(device)
    st = torch.load(_REPO / "experiments" / pair_run / f"split{k}" / "run_0" / "best_epoch_ckpt.pth",
                    weights_only=False, map_location=device)
    model.load_state_dict(st["model_state_dict"])
    edges = loader.edge_pools[REGIME].reset_index(drop=True)
    dpred, _ = _predict_edges(model, edges, loader, backend, device)
    return edges, dpred


def _single_delta(i, j, pi, pj, yp, roles):
    if REGIME == "R3_test":
        return yp[i] - yp[j]
    # R2: anchor-truth — train endpoint contributes its measured PAMPA_norm
    if roles.get(i) == "train":
        return pi - yp[j]
    return yp[i] - pj          # j is the train anchor


def _hinge(pred, dobs, nclip, ci, cj, pi, pj):
    if nclip == 0:
        return abs(pred - dobs)
    upper = (ci and pi < 0) or (cj and pj > 0)   # true Delta <= dobs
    return max(0.0, pred - dobs) if upper else max(0.0, dobs - pred)


def _run_backbone(label: str, single_run: str, pair_run: str, device) -> None:
    rows = []
    for k in range(10):
        yp = _single_ypred(single_run, k, device)
        roles = _roles(_clip_cfg(single_run, k), k)
        edges, prd = _pair_delta(pair_run, k, device)
        ii = edges["id_i"].astype(int).to_numpy(); jj = edges["id_j"].astype(int).to_numpy()
        pi = edges["pampa_i"].astype(float).to_numpy(); pj = edges["pampa_j"].astype(float).to_numpy()
        dobs = edges["pampa_diff"].astype(float).to_numpy()
        ci = np.abs(pi) == 1.0; cj = np.abs(pj) == 1.0; nclip = ci.astype(int) + cj.astype(int)
        for x in range(len(edges)):
            if nclip[x] == 2:
                continue
            sg = _single_delta(ii[x], jj[x], pi[x], pj[x], yp, roles)
            rows.append(dict(
                split=k, nclip=int(nclip[x]),
                exact_sg=abs(sg - dobs[x]), exact_pr=abs(prd[x] - dobs[x]),
                cens_sg=_hinge(sg, dobs[x], nclip[x], ci[x], cj[x], pi[x], pj[x]),
                cens_pr=_hinge(prd[x], dobs[x], nclip[x], ci[x], cj[x], pi[x], pj[x]),
            ))
    df = pd.DataFrame(rows)
    per = []
    for k, g in df.groupby("split"):
        nei = g[g.nclip == 0]; one = g[g.nclip == 1]
        per.append(dict(
            sg_nei=nei.exact_sg.mean(), pr_nei=nei.exact_pr.mean(),
            sg_one=one.cens_sg.mean(), pr_one=one.cens_pr.mean(),
            sg_all=g.cens_sg.mean(), pr_all=g.cens_pr.mean(),
            n_nei=len(nei), n_one=len(one)))
    P = pd.DataFrame(per)
    print(f"\n===== {label}  {REGIME}  (avg pairs/split: neither={P.n_nei.mean():.0f} one-clip={P.n_one.mean():.0f}; both removed) =====")
    print(f"  {'subset':<28}{'single':>16}{'pair':>16}{'Δ(pair-sg)':>13}{'p':>9}")
    for name, sc, pc in [("neither-clipped (exact)", "sg_nei", "pr_nei"),
                        ("one-clipped (censored)", "sg_one", "pr_one"),
                        ("ALL kept (censored mix)", "sg_all", "pr_all")]:
        a = P[pc].to_numpy(); b = P[sc].to_numpy()
        t, p = ttest_rel(a, b)
        print(f"  {name:<28}{b.mean():>8.4f}±{b.std(ddof=1):.4f}{a.mean():>8.4f}±{a.std(ddof=1):.4f}"
              f"{(a - b).mean():>+13.4f}{p:>9.3g}")


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for label, single_run, pair_run in BACKBONES:
        _run_backbone(label, single_run, pair_run, dev)


if __name__ == "__main__":
    main()
