#!/bin/bash
# Resume the multitask cls_weight sweep after overnight SIGHUP.
# Designed to run under nohup so SSH disconnects won't kill it.
# Already done: cw0p1 all splits, cw0p3 splits 0-6.
# Remaining: cw0p3 splits 7-9, cw1, cw3, cw10.
set -e
cd /home/liuw/GitHub/EnsemFormer
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ensemformer

echo "=== resume started $(date) ==="

# Remove partial cw0p3 split 7 dir (died mid epoch 69).
rm -rf experiments/dmpnn/run_dmpnn_multitask_cw0p3_split7

# Finish cw0p3: splits 7, 8, 9.
echo "=== cw0p3 resume (splits 7-9) ==="
python scripts/train_2d.py --config config/dmpnn_multitask_cw0p3_resume.yaml

# Remaining sweep values.
echo "=== cw1 (splits 0-9) ==="
python scripts/train_2d.py --config config/dmpnn_multitask_cw1.yaml

echo "=== cw3 (splits 0-9) ==="
python scripts/train_2d.py --config config/dmpnn_multitask_cw3.yaml

echo "=== cw10 (splits 0-9) ==="
python scripts/train_2d.py --config config/dmpnn_multitask_cw10.yaml

# Stitch cw0p3 complete summary: parse splits 0-6 from logs, merge with new 7-9 CSV.
echo "=== stitching cw0p3 10-split summary $(date) ==="
python - <<'PY'
import re
from pathlib import Path
import pandas as pd

root = Path("experiments/dmpnn")
pat = re.compile(
    r"TEST\[select_by=(\w+)\] \(best @ epoch (\d+)\).*?: "
    r"MAE=([\d.]+)\s+RMSE=([\d.]+)\s+R²=([\d.]+)\s+Pearson=([\d.]+)\s+"
    r"BCE=([\d.]+)\s+Acc=([\d.]+)\s+AUC=([\d.]+)"
)
rows = []
for s in range(7):
    log = root / f"run_dmpnn_multitask_cw0p3_split{s}" / "train.log"
    for line in log.read_text().splitlines():
        m = pat.search(line)
        if m:
            sel, ep, mae, rmse, r2, pear, bce, acc, auc = m.groups()
            rows.append(dict(split=s, select_by=sel,
                             mae=float(mae), rmse=float(rmse), r2=float(r2),
                             pearson=float(pear), best_epoch=int(ep),
                             cls_bce=float(bce), cls_acc=float(acc), cls_auc=float(auc)))
df_old = pd.DataFrame(rows)
df_new = pd.read_csv(root / "dmpnn_multitask_cw0p3_splits_summary.csv")
cols = df_new.columns.tolist()
full = pd.concat([df_old[cols], df_new], ignore_index=True).sort_values(["split", "select_by"])
full.to_csv(root / "dmpnn_multitask_cw0p3_splits_summary.csv", index=False)
print(f"Stitched cw0p3: {full['split'].nunique()} splits, {len(full)} rows")
PY

echo "=== resume finished $(date) ==="
