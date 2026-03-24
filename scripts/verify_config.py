"""Verify consistency between a run's saved config.yaml and its log file.

Usage:
    python scripts/verify_config.py experiments/egnn/run_1
    python scripts/verify_config.py experiments/egnn/run_1 experiments/egnn/run_2
"""

import pathlib
import re
import sys

import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def parse_config_from_log(log_text: str) -> dict | None:
    """Extract the YAML block logged after 'Resolved config:' in the log."""
    match = re.search(
        r"Resolved config:\n(.*?)(?=\n\d{4}-\d{2}-\d{2} |\Z)",
        log_text,
        re.DOTALL,
    )
    if match is None:
        return None
    return yaml.safe_load(match.group(1))


def find_log_file(run_dir: pathlib.Path) -> pathlib.Path | None:
    """Find the training log file in a run directory.

    Checks common locations: direct log files, logs/ subdirectory.
    """
    # Check for .log files directly in run_dir
    for log_path in sorted(run_dir.glob("*.log")):
        return log_path
    # Check logs/ subdirectory for csv metrics.csv (CSVLogger) — won't have config
    # Check for tensorboard — binary, skip
    # Fall back: any .log in subdirectories
    for log_path in sorted(run_dir.rglob("*.log")):
        return log_path
    return None


def diff_configs(saved: dict, logged: dict, key_prefix: str = "") -> list[str]:
    """Recursively compare two config dicts. Returns list of differences."""
    diffs = []
    all_keys = set(list(saved.keys()) + list(logged.keys()))
    for key in sorted(all_keys):
        full_key = f"{key_prefix}.{key}" if key_prefix else key
        if key not in saved:
            diffs.append(f"  {full_key}: missing in config.yaml, value in log: {logged[key]}")
        elif key not in logged:
            diffs.append(f"  {full_key}: missing in log, value in config.yaml: {saved[key]}")
        elif isinstance(saved[key], dict) and isinstance(logged[key], dict):
            diffs.extend(diff_configs(saved[key], logged[key], key_prefix=full_key))
        elif saved[key] != logged[key]:
            diffs.append(f"  {full_key}: config.yaml={saved[key]}, log={logged[key]}")
    return diffs


def verify_run(run_dir: pathlib.Path) -> bool:
    """Verify a single run directory. Returns True if consistent."""
    print(f"Checking {run_dir} ...")

    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        print(f"  FAIL: {config_path} not found")
        return False

    with open(config_path) as f:
        saved_config = yaml.safe_load(f)

    log_file = find_log_file(run_dir)
    if log_file is None:
        print(f"  SKIP: no log file found in {run_dir}")
        return True

    log_text = log_file.read_text()
    logged_config = parse_config_from_log(log_text)
    if logged_config is None:
        print(f"  SKIP: no 'Resolved config:' block found in {log_file.name}")
        return True

    diffs = diff_configs(saved_config, logged_config)
    if diffs:
        print(f"  FAIL: {len(diffs)} difference(s):")
        for d in diffs:
            print(d)
        return False

    print("  OK: config.yaml and log are consistent")
    return True


def main():
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <run_dir> [<run_dir> ...]")
        sys.exit(1)

    run_dirs = [pathlib.Path(p) for p in sys.argv[1:]]
    results = []
    for run_dir in run_dirs:
        if not run_dir.is_absolute():
            run_dir = _REPO_ROOT / run_dir
        results.append(verify_run(run_dir))

    n_checked = len(results)
    n_passed = sum(results)
    n_failed = n_checked - n_passed
    print(f"\n{n_passed}/{n_checked} passed, {n_failed} failed")
    sys.exit(1 if n_failed > 0 else 0)


if __name__ == "__main__":
    main()
