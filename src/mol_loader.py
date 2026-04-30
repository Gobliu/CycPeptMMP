"""MolLoader: DataModule for EnsemFormer.

Provides:
- ``MolLoader``: loads a preprocessed .pt cache and splits data into train/val/test DataLoaders.

Data representation lives in ``src.mol_dataset`` (MolItem, MolList, conformer_collate_fn).
"""

import logging
import pathlib
import sys

# Allow `python src/mol_loader.py` direct execution in addition to `python -m src.mol_loader`.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler, WeightedRandomSampler

from src.mol_dataset import MolItem, MolList, conformer_collate_fn
from src.utils import get_local_rank


def _get_dataloader(dataset: Dataset, shuffle: bool, **kwargs) -> DataLoader:
    sampler = (
        DistributedSampler(dataset, shuffle=shuffle) if dist.is_initialized() else None
    )
    return DataLoader(
        dataset, shuffle=(shuffle and sampler is None), sampler=sampler, **kwargs
    )


def get_conformer_selection_kwargs(data_cfg: dict) -> dict:
    """Extract conformer-selection kwargs accepted by MolLoader.

    Supports both the legacy ``n_conformers`` config key and the newer
    ``total_conformers`` / ``conformers_per_env`` pair.
    """
    keys = ("n_conformers", "total_conformers", "conformers_per_env")
    return {key: data_cfg[key] for key in keys if key in data_cfg}


class MolLoader:
    """DataModule that loads a preprocessed .pt cache and splits data.

    The cache file must be produced by ``scripts/preprocess_trajectories.py`` before
    training. This DataModule does **not** perform featurization.

    Labels are clipped to [LABEL_MIN, LABEL_MAX] and linearly scaled to [-1, 1].
    Use :meth:`inverse_transform_label` to map predictions back to original scale.

    Parameters
    ----------
    csv_path : str or pathlib.Path
        Full path to the CSV file.
    cache_file : str
        Path to a .pt file produced by ``scripts/preprocess_trajectories.py``.
    env : list[str] or str or None
        Environment(s) to use from the cache (e.g. ``["water"]`` or
        ``["water", "hexane"]``).  If None, all envs in the cache are used.
    n_conformers : int or None
        Legacy setting: number of conformers sampled from each environment.
    total_conformers : int or None
        Total number of conformers per molecule across all envs.
    conformers_per_env : int or None
        Number of conformers sampled from each environment.
        Must satisfy: ``total_conformers == conformers_per_env * len(envs)``.
    rep_frame_only : bool
        If True, use only the representative frame per molecule.
    split : int or None
    batch_size : int
    num_workers : int
    seed : int
    """

    LABEL_MIN = -8.0
    LABEL_MAX = -4.0

    def __init__(
        self,
        csv_path,
        cache_file: str | pathlib.Path | None = None,
        env: list[str] | str | None = None,
        n_conformers: int | None = None,
        total_conformers: int | None = None,
        conformers_per_env: int | None = None,
        rep_frame_only: bool = False,
        split: int | str | None = 0,
        batch_size: int = 32,
        num_workers: int = 4,
        balanced_sampling: str = "none",
        bin_counts_file: str | pathlib.Path | None = None,
    ):
        self._csv_path = pathlib.Path(csv_path)
        self._cache_file = pathlib.Path(cache_file) if cache_file else None
        if not self._cache_file or not self._cache_file.exists():
            raise FileNotFoundError(
                f"Cache file not found: {cache_file!r}. "
                "Run `python scripts/preprocess_trajectories.py` first."
            )
        if env is None:
            self._envs = None  # use all envs in cache
        elif isinstance(env, str):
            self._envs = [env]
        else:
            self._envs = list(env)

        self._requested_n_conformers = n_conformers
        self._requested_total_conformers = total_conformers
        self._requested_conformers_per_env = conformers_per_env
        self._n_conformers: int | None = None
        self._rep_frame_only = rep_frame_only
        self._split = split

        self._balanced_sampling = balanced_sampling
        self._bin_counts_file = pathlib.Path(bin_counts_file) if bin_counts_file else None
        self._train_weights: torch.Tensor | None = None
        if balanced_sampling != "none":
            if balanced_sampling not in ("sqrt", "inverse"):
                raise ValueError(
                    f"balanced_sampling must be 'none', 'sqrt', or 'inverse', "
                    f"got {balanced_sampling!r}"
                )
            if self._bin_counts_file is None or not self._bin_counts_file.exists():
                raise FileNotFoundError(
                    f"balanced_sampling={balanced_sampling!r} requires an existing "
                    f"bin_counts_file, got {bin_counts_file!r}"
                )

        self._d_atom: int | None = None
        self._dataloader_kwargs = {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "collate_fn": conformer_collate_fn,
            "pin_memory": True,
            "persistent_workers": num_workers > 0,
        }

        self._setup()

    def _setup(self):
        df = pd.read_csv(self._csv_path)

        logging.info(f"Loading preprocessed molecules from cache: {self._cache_file}")
        assert self._cache_file is not None  # guaranteed by __init__ check
        data = torch.load(self._cache_file, weights_only=False)
        raw_molecules = data["molecules"]
        self._d_atom = data["d_atom"]
        cache_envs = data["envs"]
        selected_envs = self._envs if self._envs is not None else cache_envs
        self._n_conformers = self._resolve_n_conformers(selected_envs)

        # Auxiliary target metadata (present in merged caches)
        self._aux_feature_names = data.get("aux_feature_names")
        self._aux_norm_stats = data.get("aux_norm_stats")
        has_aux = self._aux_feature_names is not None

        if has_aux:
            logging.info(f"Auxiliary features: {self._aux_feature_names}")

        # Convert raw dicts from cache into MolItem objects
        molecules = []
        for m in raw_molecules:
            rep_frame_idxs = m.get("rep_frame_idxs")
            if not isinstance(rep_frame_idxs, dict):
                raise ValueError(
                    f"Cache entry for '{m.get('CycPeptMPDB_ID', '?')}' has invalid "
                    f"rep_frame_idxs: {rep_frame_idxs!r}. "
                    "Re-run preprocess_trajectories.py to rebuild the cache."
                )
            confs, frame_indices = self._select_env_conformers(
                m["envs"], selected_envs, rep_frame_idxs,
            )
            if not confs:
                raise ValueError(
                    f"Molecule '{m.get('CycPeptMPDB_ID', '?')}' has no conformers after "
                    f"env/conformer selection (envs={selected_envs}). "
                    "Check your cache or env configuration."
                )

            # Select and normalize auxiliary targets for chosen frames
            aux_targets = None
            if has_aux and "aux_targets" in m:
                aux_targets = self._select_aux_targets(
                    m["aux_targets"], selected_envs, frame_indices,
                )

            label = self._transform_label(m["label"])
            label_cls = self._transform_label_cls(m["label"])
            molecules.append(
                MolItem(
                    node_feat=m["node_feat"],
                    adj=m["adj"],
                    bond_types=m["bond_types"],
                    conformers=confs,
                    label=label,
                    label_cls=label_cls,
                    CycPeptMPDB_ID=m["CycPeptMPDB_ID"],
                    SMILES=m.get("SMILES"),
                    Structurally_Unique_ID=m.get("Structurally_Unique_ID"),
                    rep_frame_idxs=rep_frame_idxs,
                    aux_targets=aux_targets,
                    bond_features=m.get("bond_features"),
                )
            )

        if self._split is None:
            raise ValueError(
                "data.split must be set to an integer index 0..9. "
                "The canonical CSV ships with 10 stratified splits "
                "(strat_split_0 .. strat_split_9)."
            )
        split_col = f"strat_split_{self._split}"
        if split_col not in df.columns:
            raise ValueError(
                f"Split column '{split_col}' not found in CSV '{self._csv_path}'. "
                "Expected the canonical CSV with strat_split_{0..9} columns."
            )
        split_map = dict(zip(df["CycPeptMPDB_ID"].astype(str), df[split_col]))
        train_mols, val_mols, test_mols = [], [], []
        for mol in molecules:
            if mol.CycPeptMPDB_ID not in split_map:
                raise KeyError(
                    f"Molecule '{mol.CycPeptMPDB_ID}' not found in split column '{split_col}'."
                )
            assignment = split_map[mol.CycPeptMPDB_ID]
            if assignment == "train":
                train_mols.append(mol)
            elif assignment == "val":
                val_mols.append(mol)
            elif assignment == "test":
                test_mols.append(mol)
            else:
                raise ValueError(
                    f"Unknown split assignment '{assignment}' for molecule "
                    f"'{mol.CycPeptMPDB_ID}' in column '{split_col}'. "
                    f"Expected 'train', 'val', or 'test'."
                )

        self.ds_train = MolList(train_mols)
        self.ds_val = MolList(val_mols)
        self.ds_test = MolList(test_mols)

        logging.info(
            f"Split sizes — train: {len(self.ds_train)}, "
            f"val: {len(self.ds_val)}, test: {len(self.ds_test)}"
        )

        if self._balanced_sampling != "none":
            self._train_weights = self._compute_balanced_weights(train_mols)

    def _compute_balanced_weights(self, train_mols) -> torch.Tensor:
        """Per-train-sample weights for WeightedRandomSampler.

        Bin counts are taken from the TRAIN SUBSET only (not the global pool),
        so weights correctly rebalance the actual training distribution. The
        bin-assignment map (peptide ID -> bin index) is loaded from the pt
        file, but the per-bin counts are computed fresh from ``train_mols``.

        Weight scheme:
            "sqrt"    : w_b = 1 / sqrt(train_count_b)
            "inverse" : w_b = 1 / train_count_b
        """
        assert self._bin_counts_file is not None
        bin_data = torch.load(self._bin_counts_file, weights_only=False)
        bin_per_id: dict = bin_data["bin_per_peptide"]
        bin_labels = bin_data["bin_labels"]
        n_bins = len(bin_labels)

        # Count train peptides per bin (not global).
        train_bin_idx = torch.empty(len(train_mols), dtype=torch.long)
        for i, mol in enumerate(train_mols):
            mid = str(mol.CycPeptMPDB_ID)
            if mid not in bin_per_id:
                raise KeyError(
                    f"Molecule '{mid}' not found in bin_counts_file "
                    f"{self._bin_counts_file}. Re-run the binning script."
                )
            train_bin_idx[i] = bin_per_id[mid]
        train_counts = torch.bincount(train_bin_idx, minlength=n_bins).to(torch.float64)

        if (train_counts == 0).any():
            zero_bins = [bin_labels[b] for b in range(n_bins) if train_counts[b] == 0]
            raise ValueError(
                f"Train set has zero peptides in bin(s) {zero_bins}. "
                "Balanced sampling needs every bin represented in train."
            )

        if self._balanced_sampling == "sqrt":
            bin_weights = 1.0 / train_counts.sqrt()
        else:  # "inverse"
            bin_weights = 1.0 / train_counts
        bin_weights = bin_weights / bin_weights.sum()  # normalize — cosmetic

        weights = bin_weights[train_bin_idx]

        logging.info(
            f"Balanced sampling ({self._balanced_sampling}) on TRAIN subset: "
            f"train bin counts = {dict(zip(bin_labels, train_counts.long().tolist()))}  "
            f"bin weights = {[f'{w:.4f}' for w in bin_weights.tolist()]}"
        )
        return weights

    def _transform_label(self, raw: float) -> float:
        """Clip to [LABEL_MIN, LABEL_MAX] and linearly scale to [-1, 1]."""
        clipped = max(self.LABEL_MIN, min(self.LABEL_MAX, raw))
        mid = (self.LABEL_MAX + self.LABEL_MIN) / 2.0
        half_range = (self.LABEL_MAX - self.LABEL_MIN) / 2.0
        return (clipped - mid) / half_range

    def inverse_transform_label(self, scaled: float) -> float:
        """Map a scaled label back to the original PAMPA scale."""
        mid = (self.LABEL_MAX + self.LABEL_MIN) / 2.0
        half_range = (self.LABEL_MAX - self.LABEL_MIN) / 2.0
        return scaled * half_range + mid

    @staticmethod
    def _transform_label_cls(raw: float) -> float:
        """Soft-binary classification label.

        Piecewise in PAMPA units (raw):
            raw <= -6.5           -> 0.0                    (confident impermeable)
            -6.5 < raw < -5.5     -> raw/4 + 2  (∈ (0.375, 0.625))  (uncertain)
            raw >= -5.5           -> 1.0                    (confident permeable)

        The discontinuous jumps at the boundaries are intentional: values
        outside the transition zone get hard 0/1 labels, while the uncertain
        zone gets soft labels clamped toward 0.5.
        """
        if raw <= -6.5:
            return 0.0
        if raw >= -5.5:
            return 1.0
        return raw / 4.0 + 2.0

    def _resolve_n_conformers(self, selected_envs: list[str]) -> int | None:
        """Resolve legacy/new conformer-count settings to a per-env count."""
        if self._rep_frame_only:
            return None

        legacy = self._requested_n_conformers
        total = self._requested_total_conformers
        per_env = self._requested_conformers_per_env
        n_envs = len(selected_envs)

        if legacy is not None:
            if total is not None and total != legacy * n_envs:
                raise ValueError(
                    f"Legacy n_conformers ({legacy}) implies total_conformers={legacy * n_envs} "
                    f"for envs={selected_envs}, but got total_conformers={total}."
                )
            if per_env is not None and per_env != legacy:
                raise ValueError(
                    f"n_conformers ({legacy}) and conformers_per_env ({per_env}) disagree."
                )
            return legacy

        if total is None and per_env is None:
            return None
        if total is None or per_env is None:
            raise ValueError(
                "Specify either legacy n_conformers or both total_conformers "
                "and conformers_per_env."
            )
        if total != per_env * n_envs:
            raise ValueError(
                f"total_conformers ({total}) != conformers_per_env ({per_env}) "
                f"* n_envs ({n_envs}) for envs={selected_envs}."
            )
        return per_env

    def _select_env_conformers(
        self,
        env_dict: dict[str, list],
        envs_to_use: list[str],
        rep_frame_idxs: dict[str, int],
    ) -> tuple[list, dict[str, list[int]]]:
        """Select and subsample conformers from requested envs.

        ``n_conformers`` is applied **per env** so each environment
        contributes equally to the conformer ensemble.

        Returns
        -------
        (conformers, frame_indices)
            conformers: flat list of (dist, coords) tuples
            frame_indices: dict mapping env -> list of 0-based frame indices selected
        """
        confs: list = []
        frame_indices: dict[str, list[int]] = {}
        for env in envs_to_use:
            if env not in env_dict:
                raise KeyError(
                    f"Requested env '{env}' not found in cached molecule. "
                    f"Available envs: {list(env_dict.keys())}. "
                    f"Re-run preprocess_trajectories.py with the correct --env flag."
                )
            env_confs = env_dict[env]
            if not env_confs:
                raise ValueError(
                    f"Env '{env}' has no conformers in the cache. "
                    "Re-run preprocess_trajectories.py to rebuild the cache."
                )
            if self._rep_frame_only:
                if env not in rep_frame_idxs:
                    raise ValueError(
                        f"rep_frame_only=True requires rep_frame_idxs['{env}'], but it is missing."
                    )
                rep_idx_1b = int(rep_frame_idxs[env])
                if rep_idx_1b < 1 or rep_idx_1b > len(env_confs):
                    raise IndexError(
                        f"Representative frame index out of range for env '{env}': "
                        f"{rep_idx_1b} (valid 1..{len(env_confs)})."
                    )
                chosen = [rep_idx_1b - 1]
            elif self._n_conformers is not None:
                if len(env_confs) < self._n_conformers:
                    raise ValueError(
                        f"Env '{env}' has {len(env_confs)} conformers in the cache, "
                        f"but n_conformers={self._n_conformers} was requested. "
                        f"Reduce n_conformers or rebuild the cache with more frames."
                    )
                chosen = list(np.linspace(0, len(env_confs) - 1, self._n_conformers, dtype=int))
            else:
                chosen = list(range(len(env_confs)))
            confs.extend(env_confs[i] for i in chosen)
            frame_indices[env] = chosen
        return confs, frame_indices

    def _select_aux_targets(
        self,
        aux_dict: dict[str, np.ndarray],
        envs_to_use: list[str],
        frame_indices: dict[str, list[int]],
    ) -> np.ndarray:
        """Select aux target rows matching chosen conformer frames and z-score normalize.

        Returns
        -------
        np.ndarray (N_conformers_total, N_aux_features)
        """
        parts = []
        for env in envs_to_use:
            env_aux = aux_dict[env]          # (N_frames, N_features)
            idx = frame_indices[env]
            parts.append(env_aux[idx, :])    # (N_selected, N_features)
        raw = np.concatenate(parts, axis=0)  # (N_conf_total, N_features)

        # Z-score normalize using precomputed stats
        for i, feat in enumerate(self._aux_feature_names):
            stats = self._aux_norm_stats[feat]
            std = stats["std"]
            if std > 0:
                raw[:, i] = (raw[:, i] - stats["mean"]) / std
            else:
                raw[:, i] = 0.0
        return raw.astype(np.float32)

    def train_dataloader(self) -> DataLoader:
        if self._train_weights is not None:
            # Weighted random sampling for bin-imbalanced labels. Disables
            # shuffle (sampler controls order). DDP + weighted sampling not
            # supported yet — falls back to standard path if distributed.
            if dist.is_initialized():
                raise NotImplementedError(
                    "balanced_sampling is not yet compatible with DDP."
                )
            sampler = WeightedRandomSampler(
                weights=self._train_weights,
                num_samples=len(self.ds_train),
                replacement=True,
            )
            return DataLoader(
                self.ds_train, sampler=sampler, **self._dataloader_kwargs,
            )
        return _get_dataloader(self.ds_train, shuffle=True, **self._dataloader_kwargs)

    def val_dataloader(self) -> DataLoader:
        return _get_dataloader(self.ds_val, shuffle=False, **self._dataloader_kwargs)

    def test_dataloader(self) -> DataLoader:
        return _get_dataloader(self.ds_test, shuffle=False, **self._dataloader_kwargs)

    @property
    def d_atom(self) -> int:
        if self._d_atom is None:
            raise RuntimeError("d_atom is not set — featurization has not run yet.")
        return self._d_atom


if __name__ == "__main__":
    import pathlib

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    REPO = pathlib.Path(__file__).resolve().parent.parent
    CSV   = REPO / "data" / "thumb.csv"
    CACHE = REPO / "data" / "full_hexane+water_noH.pt"

    loader = MolLoader(
        csv_path=CSV,
        cache_file=CACHE,
        env=["water"],
        n_conformers=5,
        rep_frame_only=False,
        split=0,
        batch_size=4,
        num_workers=0,
    )

    print(f"\nd_atom : {loader.d_atom}")
    print(f"train  : {len(loader.ds_train)} molecules")
    print(f"val    : {len(loader.ds_val)}   molecules")
    print(f"test   : {len(loader.ds_test)}  molecules")

    batch = next(iter(loader.train_dataloader()))
    print("\n--- first train batch ---")
    for k, v in batch.items():
        desc = f"shape={tuple(v.shape)}, dtype={v.dtype}" if isinstance(v, torch.Tensor) else repr(v)
        print(f"  {k:20s}  {desc}")
