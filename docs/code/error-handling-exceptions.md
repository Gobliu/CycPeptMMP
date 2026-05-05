# Error Handling Exceptions

Default policy: **fail-fast** — raise an error and stop.

This file records all approved cases where the code intentionally does NOT fail-fast.

| Location                                                        | Behavior                                                                                                                                   | Reason                                                                                                                           |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| `src/utils.py` `get_next_version`                               | Ignores non-numeric `run_*` directory names                                                                                                | Scanning for next version number; non-matching dirs are not errors.                                                              |
| `src/featurization/graph_builder.py` `get_atom_features`        | Warns and maps unknown elements to "other" one-hot bucket                                                                                  | Standard atom featurization design; rare elements are not errors but should be visible in logs.                                  |
