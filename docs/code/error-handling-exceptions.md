# Error Handling Exceptions

Default policy: **fail-fast** — raise an error and stop.

This file records all approved cases where the code intentionally does NOT fail-fast.

| Location | Behavior | Reason |
|----------|----------|--------|
| `src/utils.py` `get_next_version` | Ignores non-numeric `run_*` directory names | Scanning for next version number; non-matching dirs are not errors. |
| `scripts/generate_splits.py` | Warns and skips existing split columns (unless `--overwrite`) | Idempotent behavior with explicit opt-in override. |
| `src/featurization/graph_builder.py` `get_atom_features` | Warns and maps unknown elements to "other" one-hot bucket | Standard atom featurization design; rare elements are not errors but should be visible in logs. |
| `src/featurization/mol_featurizer.py` `featurize_all_molecules` | Catches per-molecule exceptions, skips the molecule entirely (no partial data saved), appends failure details to `preprocess_failures.log` | Some trajectories are known-broken; skipping lets the rest of the dataset be processed. |
| `scripts/optuna_sweep.py` `trial_callback` | Logs `ERROR` and returns (does not raise) when `trial.value is None` (FAIL state) | One bad trial should not abort the entire sweep; the error is logged explicitly. |
| `scripts/main_train.py:41` | `warnings.simplefilter("ignore", FutureWarning)` | Suppresses noisy deprecation warnings from dependencies (torch, DGL) that are not actionable. |
| `scripts/main_train.py:42` | `warnings.simplefilter("ignore", UserWarning)` | DGL graphbolt C++ extension emits harmless "library not found" warnings on every import; suppressed to keep training logs clean. |
