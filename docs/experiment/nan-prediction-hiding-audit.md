# Audit & Policy: Zero Silent Tolerance for NaN Predictions

**Core Rule & Rationale:**
> **A `NaN` prediction must jump out to your face immediately.** 
> A `NaN` is not a missing data point to be politely ignored; it is a fatal pipeline failure, an unhandled edge case, numerical instability, or a critical benchmark misalignment. Silently swallowing `NaN` predictions via `.get(..., np.nan)`, `valid_mask = ~np.isnan(...)`, or `.dropna()` masks bugs, produces survival bias, shrinks the evaluation universe, and corrupts scientific comparisons. The entire codebase must **fail fast, crash loudly, and raise explicit exceptions**.

---

## 1. Executive Summary & Why Hiding NaNs Is Dangerous

During our audit of the candidate evaluation pipeline in `MacroCycMMP`:
* **Single Mode produced `0` NaNs** across all 397,087 candidate evaluations (100% complete prediction coverage).
* **Pair Mode produced `4,351` NaNs** because inference was executed with a noise-clamp filter (`clamp_min_absdiff: 0.21`), whereas the evaluation harness loaded the unfiltered edge pool (`clamp_min_absdiff: None`).

Instead of failing loudly and alerting the team to this universe mismatch, the evaluation scripts silently masked the missing edges:
1. `delta = p_pred_map.get((i, j), np.nan)` turned missing keys into `np.nan`.
2. `valid_mask = (~np.isnan(s_preds)) & (~np.isnan(p_preds)) & (~np.isnan(y_cand_true))` erased those candidates from the series.
3. The benchmark finished with code `0`, reporting success.

### The Scientific Harms of Silent NaN Masking:
1. **Survival / Coverage Bias:** Pair Mode was never held accountable for failing to predict on 4,351 candidate edges.
2. **Collateral Penalty on Single Mode:** Single Mode successfully predicted all 4,351 molecules, but was forced to discard its valid predictions to satisfy the joint `valid_mask`.
3. **Artificial Pool Shrinking:** Deleting missing candidates reduces candidate pool size $N$, making Top-$K$ retrieval artificially easier.
4. **Masked Modeling Breakdown:** If a model diverges, experiences exploding gradients, or fails featurization, masking `NaN` allows a broken checkpoint to pass evaluation undetected.

---

## 2. Complete Inventory of NaN-Hiding Locations in MacroCycMMP

### Site 1: `scripts/analysis/build_4_backbones_metrics.py` (Lead-Opt Top-$K$ & Within-Series Spearman)

* **Line 130:** Missing pair edges silently default to `NaN`:
  ```python
  delta = p_pred_map.get((i, j), np.nan)
  ```
* **Lines 147, 150:** Candidate lookups silently default to `NaN`:
  ```python
  y_cand_true = np.array([pampa_true.get(cid, np.nan) for cid in cand_ids])
  s_preds = np.array([s_pred_map.get(cid, np.nan) for cid in cand_ids])
  ```
* **Line 155:** Silently purges unpredicted candidates from the series:
  ```python
  valid_mask = (~np.isnan(s_preds)) & (~np.isnan(p_preds)) & (~np.isnan(y_cand_true))
  y_true_v = y_cand_true[valid_mask]
  s_pred_v = s_preds[valid_mask]
  p_pred_v = p_preds[valid_mask]
  ```
* **Line 169:** Silently drops series where rank correlation fails:
  ```python
  if not np.isnan(rho_s) and not np.isnan(rho_p):
      s_split_rhos.append(rho_s)
  ```

---

### Site 2: `scripts/main_perf.py` (Master Benchmark Performance Scoring)

* **Lines 251–257:** When scoring Pair Mode, missing predictions are converted to `NaN` and dropped from the dataset:
  ```python
  delta_pred = np.array(
      [pred_map.get((int(i), int(j), regime), np.nan) for i, j in zip(edges["id_i"], edges["id_j"])],
      dtype=np.float64,
  )
  keep = ~np.isnan(delta_pred)
  edges = edges.loc[keep].reset_index(drop=True)
  delta_pred = delta_pred[keep]
  ```
  *Impact:* If Pair Mode fails on thousands of edges, this code discards them without warning and scores only on the surviving subset.
* **Line 331:** When reconstructing scalar properties ($y_{\text{test}}$) from pair predictions:
  ```python
  recon = pd.concat(pieces, ignore_index=True).dropna(subset=["y_pred"]).reset_index(drop=True)
  ```
  *Impact:* Any test peptide that Pair Mode failed to reconstruct (due to lack of connected training anchors) is quietly deleted from the test evaluation table.

---

### Site 3: `src/metrics/performance_metrics.py` (Core Metric Engine)

* **Line 190 (`compute_pr_auc`):** Silently catches `NaN` and returns `(nan, 0)`:
  ```python
  if len(pred) == 0 or np.isnan(pred).any() or np.isnan(true).any():
      return float("nan"), 0
  ```
* **Line 363 (`delta_y_to_y`):** Silently ignores edges with `NaN` predictions during reconstruction:
  ```python
  if np.isnan(delta):
      continue
  ```
* **Lines 130–161 (`compute_hit_at_k`):** Missing input validation. If `pred` or `true` contains `NaN`, it triggers a `RuntimeWarning: divide by zero` and returns `nan` instead of halting execution.

---

### Site 4: `scripts/figures/plot_fig5.py` (Publication Figure Generation)

* **Lines 188–189:** Lookups default to `NaN`, followed by `.dropna()`:
  ```python
  consensus["y_pred_single_j"] = [s_pred_map.get(int(j), np.nan) for j in consensus["id_j"]]
  consensus = consensus.dropna().reset_index(drop=True)
  ```
  *Impact:* If Single Mode predictions are missing for consensus peptides, they are quietly omitted from the figure rather than failing.

---

## 3. The Fail-Fast Enforcement Plan

To enforce the zero-tolerance rule, the following replacements must be implemented across all 4 sites:

### 1. In `src/metrics/performance_metrics.py`
Metric functions must raise explicit exceptions on corrupt inputs:
```python
def compute_hit_at_k(pred: np.ndarray, true: np.ndarray, k: int) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    
    if np.isnan(pred).any():
        raise ValueError(f"compute_hit_at_k: 'pred' contains {np.isnan(pred).sum()} NaN values! Model output corrupted.")
    if np.isnan(true).any():
        raise ValueError(f"compute_hit_at_k: 'true' contains {np.isnan(true).sum()} NaN values! Ground-truth target corrupted.")
    ...
```

```python
def compute_pr_auc(pred: np.ndarray, true: np.ndarray, *, cutoff: float, reorient: bool) -> tuple[float, int]:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if np.isnan(pred).any():
        raise ValueError(f"compute_pr_auc: 'pred' contains {np.isnan(pred).sum()} NaN values!")
    if np.isnan(true).any():
        raise ValueError(f"compute_pr_auc: 'true' contains {np.isnan(true).sum()} NaN values!")
    ...
```

```python
def delta_y_to_y(predictions: pd.DataFrame, ...) -> pd.DataFrame:
    if predictions["delta_y_pred"].isna().any():
        raise ValueError(f"delta_y_to_y: 'delta_y_pred' contains {predictions['delta_y_pred'].isna().sum()} NaN values!")
    ...
```

---

### 2. In `scripts/analysis/build_4_backbones_metrics.py`
Use strict dictionary indexing and hard assertions:
```python
# 1. Edge lookup: fail fast on missing predictions
if (i, j) not in p_pred_map:
    raise KeyError(f"Missing Pair Mode prediction for edge ({i}, {j}) in split {split_k}!")
delta = p_pred_map[(i, j)]

# 2. Peptide lookup: fail fast on missing peptides
if cid not in s_pred_map:
    raise KeyError(f"Missing Single Mode prediction for peptide {cid} in split {split_k}!")
if cid not in pampa_true:
    raise KeyError(f"Missing true PAMPA measurement for peptide {cid} in split {split_k}!")

# 3. Assert zero NaNs in predictions before scoring
assert not np.isnan(s_preds).any(), f"Single Mode produced NaN predictions in series for anchor {anchor_id}!"
assert not np.isnan(p_preds).any(), f"Pair Mode produced NaN predictions in series for anchor {anchor_id}!"
assert not np.isnan(y_cand_true).any(), f"Ground-truth contains NaN for series {anchor_id}!"

# Remove valid_mask completely
y_true_v = y_cand_true
s_pred_v = s_preds
p_pred_v = p_preds
```

---

### 3. In `scripts/main_perf.py`
Never drop missing edges or un-reconstructed peptides silently:
```python
# Check that all evaluation edges exist in Pair Mode
missing = [(i, j) for i, j in zip(edges["id_i"], edges["id_j"]) if (int(i), int(j), regime) not in pred_map]
if missing:
    raise KeyError(f"Regime {regime}: {len(missing)} edges missing from prediction cache! First missing: {missing[0]}")

delta_pred = np.array(
    [pred_map[(int(i), int(j), regime)] for i, j in zip(edges["id_i"], edges["id_j"])],
    dtype=np.float64,
)
assert not np.isnan(delta_pred).any(), f"Regime {regime} delta_pred contains NaN!"
```

```python
# In reconstruction, do not dropna() silently
if recon["y_pred"].isna().any():
    missing_count = recon["y_pred"].isna().sum()
    raise ValueError(f"Pair Mode reconstruction failed to predict {missing_count} query peptides in {group}!")
```

---

### 4. In `scripts/figures/plot_fig5.py`
Use strict indexing without `.dropna()`:
```python
consensus["y_pred_single_j"] = [s_pred_map[int(j)] for j in consensus["id_j"]]
assert not consensus["y_pred_single_j"].isna().any(), "Single mode predictions missing for consensus peptides!"
```
