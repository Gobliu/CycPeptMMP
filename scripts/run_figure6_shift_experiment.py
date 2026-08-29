"""scripts/run_figure6_shift_experiment.py — Inter-Laboratory Assay Protocol Invariance Sweep.

Runs Single and Pair Chemprop 2D across 4 small/external subsets:
  1. Taechalertpaisarn (N = 50)
  2. Naylor (N = 54)
  3. Wang (N = 62)
  4. Faris (N = 234)

Across 9 delta points: [-1.00, -0.75, -0.50, -0.25, 0.00, +0.25, +0.50, +0.75, +1.00] log Papp.
Features:
  - Smart resume: skips runs where perf_metrics.csv already exists.
  - Logging to file to prevent terminal stdout blocking.
"""

import argparse
import copy
import logging
import os
import pathlib
import subprocess
import sys
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

SUBSETS = ['Taechalertpaisarn', 'Naylor', 'Wang', 'Faris']
DELTAS = [-1.00, -0.75, -0.50, -0.25, 0.00, 0.25, 0.50, 0.75, 1.00]

def delta_to_tag(d):
    if d == 0.0:
        return 'baseline'
    sign = 'p' if d > 0 else 'm'
    return f'{sign}{abs(d):.2f}'

def get_csv_path(subset, delta):
    if delta == 0.0:
        return '/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D_7sources.csv'
    tag = delta_to_tag(delta)
    return f'/home/liuw/GitHub/Data/CycPeptMPDB_4D/interlab_shifts/CycPeptMPDB-4D_shift_{subset}_{tag}.csv'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--splits', type=int, nargs='+', default=list(range(10)), help='Splits to train')
    parser.add_argument('--subsets', type=str, nargs='+', default=SUBSETS, help='Target subsets')
    parser.add_argument('--deltas', type=float, nargs='+', default=DELTAS, help='Delta perturbation values')
    parser.add_argument('--modes', type=str, nargs='+', default=['single', 'pair'], help='Modes to train')
    parser.add_argument('--force', action='store_true', help='Force re-run even if perf_metrics.csv exists')
    args = parser.parse_args()

    results_dir = _REPO_ROOT / 'experiments/fig6_shift_chemprop'
    results_dir.mkdir(parents=True, exist_ok=True)

    log_file = results_dir / 'fig6_sweep_master.log'
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_file, mode='a'),
            logging.StreamHandler(sys.stdout)
        ]
    )

    base_single_yaml = _REPO_ROOT / 'config/sweeps/single_2d_chemprop.yaml'
    base_pair_yaml = _REPO_ROOT / 'config/sweeps/pair_2d_chemprop.yaml'

    with open(base_single_yaml) as f: single_base_cfg = yaml.safe_load(f)
    with open(base_pair_yaml) as f: pair_base_cfg = yaml.safe_load(f)

    logging.info('=== Starting Figure 6 Sweep: %d subsets, %d deltas, modes=%s, splits=%s ===',
                 len(args.subsets), len(args.deltas), args.modes, args.splits)

    for subset in args.subsets:
        for delta in args.deltas:
            tag = delta_to_tag(delta)
            csv_path = get_csv_path(subset, delta)

            for mode in args.modes:
                run_tag = f'{mode}_chemprop_shift_{subset}_{tag}'
                exp_dir = results_dir / run_tag
                perf_csv = exp_dir / 'perf_metrics.csv'

                if perf_csv.exists() and not args.force:
                    logging.info('>>> Skipping %s (already completed with perf_metrics.csv)', run_tag)
                    continue

                base_cfg = copy.deepcopy(single_base_cfg if mode == 'single' else pair_base_cfg)
                base_cfg['run_name'] = run_tag
                base_cfg['experiments_dir'] = str(exp_dir.relative_to(_REPO_ROOT))
                base_cfg['splits'] = args.splits
                base_cfg['paths']['split_csv'] = csv_path

                # Ensure noclip graphs are used uniformly
                for src_name, src_entry in base_cfg['data']['sources'].items():
                    if 'noclip' not in src_entry['graph_pkl']:
                        src_entry['graph_pkl'] = f'/home/liuw/GitHub/Data/CycPeptMPDB_4D/{src_name}_noclip_pair_graph.pkl'

                tmp_yaml = results_dir / f'config_{run_tag}.yaml'
                with open(tmp_yaml, 'w') as f:
                    yaml.dump(base_cfg, f, default_flow_style=False)

                logging.info('>>> Launching %s (%s, delta=%.2f) on splits %s...', run_tag, subset, delta, args.splits)
                cmd = [
                    sys.executable,
                    str(_REPO_ROOT / 'scripts/run_sweep.py'),
                    '--config', str(tmp_yaml)
                ]
                res = subprocess.run(cmd, cwd=str(_REPO_ROOT))
                if res.returncode != 0:
                    logging.error('Sweep %s failed with code %d', run_tag, res.returncode)
                else:
                    logging.info('Sweep %s completed successfully!', run_tag)

if __name__ == '__main__':
    main()
