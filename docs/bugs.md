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

### Tests

`tests/test_main_train.py` now covers:

- `--config` required
- `--help` advertising only the supported argument surface
- resolved-config logging from YAML
- rejection of legacy override flags, including old boolean forms
