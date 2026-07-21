"""How do Single models predict HELD-OUT clipped peptides?

Clipped peptides (|PAMPA_norm| == 1, censored at the assay floor) are dropped
from the noclip Single training pool but kept (target +-1) in the clip pool.
They are also absent from the noclip *eval* universe, so the
single_noclip-vs-single_clip comparison never scored them. This script scores
them head-to-head: for each split, run the noclip and clip checkpoints on the
TEST-role clipped peptides (genuinely held out for both models) and compare.

Censoring caveat: the true raw PAMPA of a lower-clipped peptide is <= -8; the
label -1 is a lower bound, not the truth. So MAE-vs-(-1) rewards reproducing
the censoring. We therefore also report:
  cens_ok   = fraction predicting at/beyond the floor (pred <= -1 lower / >= +1
              upper) -- consistent with "true value is at or past the floor".
  overshoot = fraction predicting clearly toward the permeable side
              (pred > -0.5 lower / < +0.5 upper) -- a clear over-prediction.

Single mode only. chemprop2d -> run in the `chemprop` env; the other three
backbones -> `mmp-unified`. Edit RUN_PAIRS / constants below and rerun.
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

from src.config_validation import validate_config            # noqa: E402
from src.single_model import SingleModel                     # noqa: E402
from src.utils import seed_everything                        # noqa: E402
from scripts.main_train_single import _SINGLE_BACKEND        # noqa: E402

CSV = pathlib.Path(
    "/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D_postWuXi.csv"
)
# (noclip_run, clip_run) dir names under experiments/
RUN_PAIRS = [
    ("single_chemprop_noclip_ep3000", "sp_chemprop_clip_ep3000"),
]
RUN_VERSION = 0
BATCH = 256


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pep = pd.read_csv(CSV)
    clipped_pids = set(
        pep.loc[pep["PAMPA_norm"].abs() == 1.0, "CycPeptMPDB_ID"].astype(int)
    )
    print(f"clipped peptides fed through each checkpoint: {len(clipped_pids)}")

    for noclip_name, clip_name in RUN_PAIRS:
        rows = []
        for variant, run_name in (("noclip", noclip_name), ("clip", clip_name)):
            for k in range(10):
                run_dir = (
                    _REPO_ROOT / "experiments" / run_name / f"split{k}"
                    / f"run_{RUN_VERSION}"
                )
                df = _predict(run_dir, clipped_pids, device)
                df = df[df["role"] == "test"].copy()
                df["variant"] = variant
                df["split"] = k
                rows.append(df[["CycPeptMPDB_ID", "true", "pred", "variant", "split"]])
        allp = pd.concat(rows, ignore_index=True)
        print(f"\n{'='*72}\n{noclip_name}  vs  {clip_name}\n{'='*72}")
        _report(allp)


@torch.no_grad()
def _predict(run_dir: pathlib.Path, allowed_pids: set[int], device) -> pd.DataFrame:
    """Run the run's best_ckpt on exactly ``allowed_pids``; return meta+pred."""
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    validate_config(cfg)
    hooks = _SINGLE_BACKEND[cfg["backbone"]["kind"]]
    seed_everything(cfg["training"]["seed"])
    loader = hooks["build_loader"](cfg, allowed_pids)
    model = SingleModel(cfg["backbone"], cfg["head"]).to(device)
    state = torch.load(run_dir / "best_ckpt.pth", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    hooks["set_eval_mode"](loader)
    preds = []
    for batch_in, _ in loader.iter_peptide_batches(
        loader.all_pids, batch_size=BATCH, shuffle=False, seed=0,
    ):
        batch_in = hooks["to_device"](batch_in, device)
        preds.append(model(batch_in).cpu().numpy())
    df = pd.DataFrame(loader.meta).rename(columns={"y": "true"})
    df["pred"] = np.concatenate(preds, axis=0)
    return df


def _report(allp: pd.DataFrame) -> None:
    for sign, label in [(-1.0, "LOWER-CLIPPED (true = -1)"),
                        (+1.0, "UPPER-CLIPPED (true = +1)")]:
        sub = allp[allp["true"] == sign]
        if len(sub) == 0:
            continue
        n = len(sub[sub.variant == "noclip"])
        print(f"\n{label}   n(test-role, pooled over 10 splits) = {n}")
        print(f"  {'model':<8}{'mean_pred':>11}{'exact_MAE':>11}"
              f"{'cens_MAE':>10}{'cens_ok%':>10}")
        for v in ("clip", "noclip"):
            p = sub[sub.variant == v]["pred"].to_numpy()
            exact = np.abs(p - sign).mean()
            cens_mae = (np.maximum(0.0, p - sign).mean() if sign < 0
                        else np.maximum(0.0, sign - p).mean())
            cens_ok = (p <= sign).mean() if sign < 0 else (p >= sign).mean()
            print(f"  {v:<8}{p.mean():>11.4f}{exact:>11.4f}"
                  f"{cens_mae:>10.4f}{cens_ok * 100:>9.1f}%")


if __name__ == "__main__":
    main()
