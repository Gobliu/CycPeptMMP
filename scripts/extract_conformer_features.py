"""Extract representative-frame feature vectors with permeability labels.

For each peptide, passes the representative-frame conformer through the
backbone (split0 checkpoint) and saves the resulting feature vector
alongside the permeability target.

Output .pt:
    {
        "features": tensor(N_peptides, d_model),
        "predictions": tensor(N_peptides,),
        "labels": tensor(N_peptides,),
        "peptide_ids": list[str],
    }

Usage:
    python scripts/extract_conformer_features.py \
        --config experiments/egnn/run_faea529c_split0/config.yaml \
        --run_dir experiments/egnn \
        --run_prefix run_faea529c \
        --output experiments/egnn/repframe_features_faea529c.pt
"""

import argparse
import logging
import pathlib
import sys

import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.mol_dataset import MolItem, conformer_collate_fn
from src.mol_loader import MolLoader
from src.networks.cycloformer_model import CycloFormerModule


def extract_repframe_features(molecules, module, device):
    """Extract backbone feature and prediction for the single (rep-frame) conformer per peptide.

    Returns:
        features: tensor(N, d_model)
        predictions: tensor(N,)
        labels: tensor(N,)
        peptide_ids: list[str]
    """
    core = getattr(module.model, "module", module.model)
    core.eval()
    feature_list = []
    prediction_list = []
    label_list = []
    peptide_ids = []

    with torch.no_grad():
        for mol in molecules:
            batch = conformer_collate_fn([mol])
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            # (1, 1, d_model) -> (d_model,)
            feat = core.extract_features(batch).squeeze(0).squeeze(0)
            # (1, 1) -> scalar
            pred = core(batch)["pred"].squeeze()
            feature_list.append(feat.cpu())
            prediction_list.append(pred.cpu().item())
            label_list.append(mol.y)
            peptide_ids.append(mol.CycPeptMPDB_ID)

    features = torch.stack(feature_list)       # (N, d_model)
    predictions = torch.tensor(prediction_list) # (N,)
    labels = torch.tensor(label_list)           # (N,)
    return features, predictions, labels, peptide_ids


def load_repframe_molecules(config):
    """Load all molecules from cache with rep-frame conformer only."""
    cache_path = _REPO_ROOT / config["paths"]["cache_file"]
    logging.info(f"Loading cache: {cache_path}")
    data = torch.load(str(cache_path), weights_only=False)
    raw_molecules = data["molecules"]
    d_atom = data["d_atom"]
    cache_envs = data["envs"]
    selected_envs = config["data"]["env"] if config["data"]["env"] else cache_envs

    loader_dummy = MolLoader.__new__(MolLoader)
    loader_dummy.LABEL_MIN = MolLoader.LABEL_MIN
    loader_dummy.LABEL_MAX = MolLoader.LABEL_MAX
    loader_dummy._rep_frame_only = True
    loader_dummy._n_conformers = None
    loader_dummy._envs = selected_envs

    molecules = []
    for m in raw_molecules:
        rep_frame_idxs = m.get("rep_frame_idxs")
        confs, _ = loader_dummy._select_env_conformers(m["envs"], selected_envs, rep_frame_idxs)
        label = loader_dummy._transform_label(m["label"])
        molecules.append(
            MolItem(
                node_feat=m["node_feat"],
                adj=m["adj"],
                bond_types=m["bond_types"],
                conformers=confs,
                label=label,
                CycPeptMPDB_ID=m["CycPeptMPDB_ID"],
            )
        )
    logging.info(f"Loaded {len(molecules)} peptides (rep-frame only)")
    return molecules, d_atom


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Extract rep-frame features")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--run_prefix", type=str, required=True,
                        help="Directory prefix before _split{i}, e.g. 'run_faea529c' or 'run_cpmp_best'")
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    molecules, d_atom = load_repframe_molecules(config)

    ckpt_path = pathlib.Path(args.run_dir) / f"{args.run_prefix}_split0" / "best_epoch_ckpt.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    logging.info(f"Loading checkpoint: {ckpt_path}")
    module = CycloFormerModule.from_config(config, d_atom, device, 0)
    ckpt = torch.load(ckpt_path, map_location=device)
    module.model.load_state_dict(ckpt["state_dict"])
    module.model.to(device)

    logging.info("Extracting rep-frame features ...")
    features, predictions, labels, peptide_ids = extract_repframe_features(molecules, module, device)

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "features": features,
        "predictions": predictions,
        "labels": labels,
        "peptide_ids": peptide_ids,
    }, out_path)

    print(f"\n{'='*60}")
    print(f"Saved to {out_path}")
    print(f"  features:    {tuple(features.shape)}  (N_peptides, d_model)")
    print(f"  predictions: {tuple(predictions.shape)}  (N_peptides,)")
    print(f"  labels:      {tuple(labels.shape)}  (N_peptides,)")
    print(f"  peptide_ids: {len(peptide_ids)} entries")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
