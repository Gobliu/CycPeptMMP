# Known Bugs and Fixes

## Legacy CLI override bugs in `main_train.py`

**Resolved:** 2026-03-16

These bugs affected an older version of `scripts/main_train.py` that accepted
flat CLI overrides on top of a YAML config. The current script no longer
supports those overrides; it requires `--config` and treats the YAML file as the
single source of truth.

### 1. `action="store_true"` silently overwrote YAML booleans

**What happened:** Legacy flags such as `--rep_frame_only`,
`--use_bond_type`, and `--silent` used `action="store_true"`. When omitted,
argparse still produced `False`, so the CLI layer overwrote YAML `true` values
even when the user did not pass the flag.

**Impact:** Runs could silently ignore boolean values set in YAML, producing
misconfigured experiments.

### 2. `type=bool` misparsed string values

**What happened:** A follow-up fix changed those flags to `type=bool,
default=None`. That avoided the overwrite-on-omit bug, but `bool("False")` is
`True`, so values such as `--rep_frame_only False` were interpreted backwards.

**Impact:** Explicit CLI boolean values could silently flip to the opposite
meaning.

### Final resolution

The flat override layer was removed from `scripts/main_train.py`.

- Supported CLI: `python scripts/main_train.py --config config/default.yaml`
- Unsupported legacy args: `--learning_rate`, `--epochs`, `--gnn_type`,
  `--mode`, `--env`, `--rep_frame_only`, `--use_bond_type`, `--silent`, and
  similar per-key overrides
- To change training behavior, edit the YAML file and pass it with `--config`

## SASA descriptor frame ordering bug in `per_frame_descriptors.pt`

**Resolved:** 2026-04-02

### What happened

The per-frame SASA files (`hexane_sasa_iframe/`, `water_sasa_iframe/`) use `frame_N` labels in the first column. These labels were read in **lexicographic** file order (frame_1, frame_10, frame_100, frame_11, ...) instead of **numeric** order (frame_1, frame_2, frame_3, ...). The original descriptor cache (`per_frame_descriptors.pt`) stored SASA features (`npsa`, `psa`) in this wrong order.

HB and MMPBSA files were unaffected — HB uses sequential timestamps and MMPBSA uses a numeric `Frame #` column, both already in correct order.

### Impact

The merged aux cache (`CycPeptMPDB-4D_hexane+water_noH_aux.pt`) had misaligned SASA targets: conformer frame `i` was paired with the SASA value from a different frame. This affected all auxiliary training runs using `npsa` or `psa` targets prior to the fix. The model could still learn average SASA statistics per molecule (all values are from the same peptide), but per-frame correspondence was broken.

Affected runs: `run_egnn_ensemble_aux_split0`, `run_egnn_standalone_aux_split0`.

### Fix

Reordered `npsa` and `psa` arrays in `per_frame_descriptors.pt` by sorting on the numeric part of the `frame_N` label. Rebuilt the merged cache.

The backup of the buggy cache is at `data/per_frame_descriptors_lexbug.pt`.

---

### Tests

`tests/test_main_train.py` now covers:

- `--config` required
- `--help` advertising only the supported argument surface
- resolved-config logging from YAML
- rejection of legacy override flags, including old boolean forms
