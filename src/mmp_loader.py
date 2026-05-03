"""MMPLoader: DataModule for matched-molecular-pair training.

See ``docs/design/matched-molecular-pair-design.md`` for the full design.

Loads the preprocessed multi-conformer ``.pt`` cache, joins it with the
canonical CycPeptMPDB-4D CSV's ``Source`` and ``strat_split_{N}`` columns,
and exposes DataLoaders matching the MMP design:

- **train** — per-source quota sampling via ``ToggleBatchSampler``: T/K/F
  always-on at ``k_large``, W/N share a 50/50 toggling slot at ``k_small``.
  Each peptide carries a static ``loss_weight`` for the prevalence-weighted
  ``L_pep_mse`` (``w_s = n_s_train / E[k_s/batch]``).
- **val** / **test** — sequential DataLoaders. Caller iterates once,
  accumulates per-source predictions, then computes per-source losses and
  aggregates with prevalence weighting (`L^val = Σ_s (n_s_val / N_val) ·
  L_s^val`).

The CSV stores ``Source`` as ``"<year>_<name>"`` (e.g. ``2020_Townsend``);
this module strips the year prefix to ``"Townsend"`` etc.
"""

import itertools
import logging
import pathlib
import random
import sys

# Allow direct execution: `python src/mmp_loader.py`.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Sampler

from src.mol_dataset import MolItem, MolList, conformer_collate_fn


# Source taxonomy --------------------------------------------------------------

SOURCE_NAMES  = ["Townsend", "Kelly", "Furukawa", "Wang", "Naylor"]
LARGE_SOURCES = ["Townsend", "Kelly", "Furukawa"]
SMALL_SOURCES = ["Wang", "Naylor"]
SPLIT_VALUES  = ("train", "val", "test")


# -----------------------------------------------------------------------------
# MMPLoader (the public API)
# -----------------------------------------------------------------------------

class MMPLoader:
    """DataModule for MMP-aware multi-task training.

    All parameters required (no defaults — YAML config is the source of
    truth):

    csv_path : pathlib.Path
        Canonical CycPeptMPDB-4D CSV; must have ``Source`` and
        ``strat_split_{0..9}`` columns.
    cache_file : pathlib.Path
        ``.pt`` cache produced by ``scripts/preprocess_trajectories.py``.
    env : list[str]
        Environments to use, e.g. ``["water", "hexane"]``.
    total_conformers : int
        Total conformers per molecule across all envs.
    conformers_per_env : int
        Conformers sampled per env. Must satisfy
        ``total_conformers == conformers_per_env * len(env)``.
    split : int
        Which ``strat_split_{N}`` column, ``N ∈ {0, ..., 9}``.
    train_sources : list[str]
        Subset of ``SOURCE_NAMES`` to include in the training set. Use the
        full list for the standard multi-source run; a subset (e.g.
        ``["Townsend"]``) for source-restricted experiments. The
        always-on / toggle slots in ``ToggleBatchSampler`` are derived
        from this list ∩ ``LARGE_SOURCES`` / ``SMALL_SOURCES``.
    eval_sources : list[str]
        Subset of ``SOURCE_NAMES`` to include in val / test. May differ
        from ``train_sources`` (e.g. leave-one-source-out: train on 4
        sources, eval on the held-out source).
    k_large : int
        Per-batch quota for each always-on large source present in
        ``train_sources``.
    k_small : int
        Per-batch quota for the toggling small slot. Ignored if
        ``train_sources`` contains no small source.
    num_train_batches_per_epoch : int
        Number of batches in one training epoch (typically one Townsend
        train pass: ``n_Townsend_train // k_large``).
    num_workers : int
    seed : int
        Seed for the train-side ``ToggleBatchSampler``.
    """

    LABEL_MIN = -8.0
    LABEL_MAX = -4.0

    def __init__(
        self,
        csv_path: pathlib.Path,
        cache_file: pathlib.Path,
        env: list[str],
        total_conformers: int,
        conformers_per_env: int,
        split: int,
        train_sources: list[str],
        eval_sources: list[str],
        k_large: int,
        k_small: int,
        num_train_batches_per_epoch: int,
        num_workers: int,
        seed: int,
    ):
        self._csv_path = pathlib.Path(csv_path)
        self._cache_file = pathlib.Path(cache_file)
        self._envs = list(env)
        self._total_conformers = total_conformers
        self._conformers_per_env = conformers_per_env
        if total_conformers != conformers_per_env * len(self._envs):
            raise ValueError(
                f"total_conformers ({total_conformers}) != conformers_per_env "
                f"({conformers_per_env}) * n_envs ({len(self._envs)})."
            )
        if not 0 <= split <= 9:
            raise ValueError(f"split must be in 0..9, got {split}.")
        bad_train = set(train_sources) - set(SOURCE_NAMES)
        bad_eval  = set(eval_sources)  - set(SOURCE_NAMES)
        if bad_train or bad_eval:
            raise ValueError(
                f"Unknown source(s): train_sources extras={bad_train}, "
                f"eval_sources extras={bad_eval}; expected in {SOURCE_NAMES}."
            )
        if not train_sources:
            raise ValueError("train_sources cannot be empty.")
        if not eval_sources:
            raise ValueError("eval_sources cannot be empty.")
        self._split = split
        self._train_sources = list(train_sources)
        self._eval_sources  = list(eval_sources)
        self._train_always_on = [s for s in LARGE_SOURCES if s in self._train_sources]
        self._train_toggle    = [s for s in SMALL_SOURCES if s in self._train_sources]
        if not self._train_always_on:
            raise ValueError(
                f"train_sources={train_sources} contains no large source "
                f"({LARGE_SOURCES}); the sampler needs at least one always-on slot."
            )
        self._k_large = k_large
        self._k_small = k_small
        self._num_train_batches_per_epoch = num_train_batches_per_epoch
        self._num_workers = num_workers
        self._seed = seed

        if not self._cache_file.exists():
            raise FileNotFoundError(
                f"Cache file not found: {cache_file!r}. "
                "Run `python scripts/preprocess_trajectories.py` first."
            )

        self._setup()

    # -------------------------- DataLoader factories --------------------------

    def train_dataloader(self) -> DataLoader:
        sampler = ToggleBatchSampler(
            src_to_indices=self._train_src_to_indices,
            always_on_sources=self._train_always_on,
            toggle_sources=self._train_toggle,
            k_large=self._k_large,
            k_small=self._k_small,
            num_batches=self._num_train_batches_per_epoch,
            seed=self._seed,
        )
        return DataLoader(
            self.ds_train,
            batch_sampler=sampler,
            num_workers=self._num_workers,
            collate_fn=conformer_collate_fn,
            pin_memory=True,
            persistent_workers=self._num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return self._eval_dataloader(self.ds_val)

    def test_dataloader(self) -> DataLoader:
        return self._eval_dataloader(self.ds_test)

    def _eval_dataloader(self, ds: MolList) -> DataLoader:
        # Eval batch size is purely a forward-pass efficiency knob — losses
        # are aggregated post-hoc per source, independent of batch composition.
        bs = 3 * self._k_large + self._k_small
        return DataLoader(
            ds,
            batch_size=bs,
            shuffle=False,
            num_workers=self._num_workers,
            collate_fn=conformer_collate_fn,
            pin_memory=True,
            persistent_workers=self._num_workers > 0,
        )

    # -------------------------- Setup pipeline --------------------------------

    def _setup(self) -> None:
        df = self._read_csv()
        id_to_split, id_to_source = self._build_csv_maps(df)
        train_mols, val_mols, test_mols = self._load_molecules(id_to_split, id_to_source)

        self.n_s_train = self._count_per_source(train_mols)
        self.n_s_val   = self._count_per_source(val_mols)
        self.n_s_test  = self._count_per_source(test_mols)
        self._validate_train_quotas()

        # Prevalence-weighted L_pep_mse weights, one per train peptide.
        # Only sources actually in train_sources contribute; others would
        # otherwise divide by zero in expected_k.
        e_k = self._expected_k_per_batch()
        w_s = {s: (self.n_s_train[s] / e_k[s] if s in self._train_sources else 0.0)
               for s in SOURCE_NAMES}
        for m in train_mols:
            m.loss_weight = w_s[m.source]

        self.ds_train = MolList(train_mols)
        self.ds_val   = MolList(val_mols)
        self.ds_test  = MolList(test_mols)

        # Per-source index map for the train sampler — only sources in
        # train_sources are populated; the sampler iterates the same set.
        self._train_src_to_indices = {s: [] for s in self._train_sources}
        for i, m in enumerate(train_mols):
            self._train_src_to_indices[m.source].append(i)

        logging.info(
            f"MMPLoader split (strat_split_{self._split}): "
            f"train_sources={self._train_sources} eval_sources={self._eval_sources}  "
            f"train={len(train_mols)} (per-src {self.n_s_train})  "
            f"val={len(val_mols)} (per-src {self.n_s_val})  "
            f"test={len(test_mols)} (per-src {self.n_s_test})"
        )
        logging.info(f"Train L_pep_mse per-source weights w_s = {w_s}")

    def _read_csv(self) -> pd.DataFrame:
        df = pd.read_csv(self._csv_path)
        if "Source" not in df.columns:
            raise ValueError(f"CSV {self._csv_path} missing 'Source' column.")
        split_col = f"strat_split_{self._split}"
        if split_col not in df.columns:
            existing = [c for c in df.columns if c.startswith("strat_split_")]
            raise ValueError(
                f"Split column '{split_col}' not found in {self._csv_path}. "
                f"Existing strat_split columns: {existing}"
            )
        invalid = set(df[split_col].unique()) - set(SPLIT_VALUES)
        if invalid:
            raise ValueError(
                f"Column '{split_col}' has unexpected values {invalid}; "
                f"expected {SPLIT_VALUES}."
            )
        return df

    def _build_csv_maps(self, df: pd.DataFrame) -> tuple[dict, dict]:
        split_col = f"strat_split_{self._split}"
        id_to_split = dict(zip(df["CycPeptMPDB_ID"].astype(str), df[split_col]))
        id_to_source = {
            str(row.CycPeptMPDB_ID): _strip_year_prefix(row.Source)
            for row in df.itertuples(index=False)
        }
        return id_to_split, id_to_source

    def _load_molecules(
        self,
        id_to_split: dict[str, str],
        id_to_source: dict[str, str],
    ) -> tuple[list[MolItem], list[MolItem], list[MolItem]]:
        data = torch.load(self._cache_file, weights_only=False)
        raw_molecules = data["molecules"]
        cache_envs = data["envs"]
        self._d_atom = data["d_atom"]
        self._aux_feature_names = data.get("aux_feature_names")
        self._aux_norm_stats = data.get("aux_norm_stats")
        has_aux = self._aux_feature_names is not None

        for env in self._envs:
            if env not in cache_envs:
                raise KeyError(
                    f"Requested env '{env}' not in cache (available: {cache_envs})."
                )

        # Bond features must already be in the cache (added by
        # `scripts/add_bond_features_to_cache.py`). The cache builder is the
        # only place with the PDB-derived atom ordering, so we don't try to
        # recompute them here.
        if not raw_molecules or "bond_features" not in raw_molecules[0]:
            raise KeyError(
                f"Cache {self._cache_file} is missing 'bond_features'. "
                "Run scripts/add_bond_features_to_cache.py to patch it."
            )

        train_mols: list[MolItem] = []
        val_mols:   list[MolItem] = []
        test_mols:  list[MolItem] = []

        for m in raw_molecules:
            mol_id = str(m["CycPeptMPDB_ID"])
            if mol_id not in id_to_split:
                raise KeyError(
                    f"Molecule '{mol_id}' missing from CSV split column "
                    f"'strat_split_{self._split}'."
                )
            if mol_id not in id_to_source:
                raise KeyError(
                    f"Molecule '{mol_id}' missing from CSV 'Source' column."
                )
            confs, frame_indices = self._select_env_conformers(m["envs"])
            aux_targets = None
            if has_aux and "aux_targets" in m:
                aux_targets = self._select_aux_targets(m["aux_targets"], frame_indices)
            label = self._transform_label(m["label"])
            label_cls = self._transform_label_cls(m["label"])

            mol = MolItem(
                node_feat=m["node_feat"],
                adj=m["adj"],
                bond_types=m["bond_types"],
                conformers=confs,
                label=label,
                label_cls=label_cls,
                CycPeptMPDB_ID=mol_id,
                SMILES=m.get("SMILES"),
                Structurally_Unique_ID=m.get("Structurally_Unique_ID"),
                rep_frame_idxs=m.get("rep_frame_idxs"),
                aux_targets=aux_targets,
                source=id_to_source[mol_id],
                loss_weight=1.0,  # overwritten for train peptides in _setup
                bond_features=m["bond_features"],
            )
            assignment = id_to_split[mol_id]
            src = id_to_source[mol_id]
            if assignment == "train":
                if src in self._train_sources:
                    train_mols.append(mol)
            elif assignment == "val":
                if src in self._eval_sources:
                    val_mols.append(mol)
            elif assignment == "test":
                if src in self._eval_sources:
                    test_mols.append(mol)
            else:
                raise ValueError(
                    f"Unknown split assignment '{assignment}' for '{mol_id}'."
                )
        return train_mols, val_mols, test_mols

    def _select_env_conformers(self, env_dict: dict[str, list]):
        """Linspace-sample ``conformers_per_env`` frames from each env."""
        confs: list = []
        frame_indices: dict[str, list[int]] = {}
        for env in self._envs:
            env_confs = env_dict[env]
            if len(env_confs) < self._conformers_per_env:
                raise ValueError(
                    f"Env '{env}' has {len(env_confs)} conformers; "
                    f"conformers_per_env={self._conformers_per_env} requested."
                )
            chosen = list(np.linspace(0, len(env_confs) - 1,
                                      self._conformers_per_env, dtype=int))
            confs.extend(env_confs[i] for i in chosen)
            frame_indices[env] = chosen
        return confs, frame_indices

    def _select_aux_targets(
        self,
        aux_dict: dict[str, np.ndarray],
        frame_indices: dict[str, list[int]],
    ) -> np.ndarray:
        parts = [aux_dict[env][frame_indices[env], :] for env in self._envs]
        raw = np.concatenate(parts, axis=0)
        for i, feat in enumerate(self._aux_feature_names):
            stats = self._aux_norm_stats[feat]
            std = stats["std"]
            if std > 0:
                raw[:, i] = (raw[:, i] - stats["mean"]) / std
            else:
                raw[:, i] = 0.0
        return raw.astype(np.float32)

    def _expected_k_per_batch(self) -> dict[str, float]:
        # Only sources in train_sources are sampled. Toggle-slot sources
        # share the slot equally (each active 1 / len(toggle) of batches).
        out: dict[str, float] = {}
        for s in self._train_always_on:
            out[s] = float(self._k_large)
        n_toggle = len(self._train_toggle)
        if n_toggle:
            per = float(self._k_small) / n_toggle
            for s in self._train_toggle:
                out[s] = per
        return out

    def _validate_train_quotas(self) -> None:
        for s in self._train_always_on:
            if self.n_s_train[s] < self._k_large:
                raise ValueError(
                    f"Train set has {self.n_s_train[s]} {s} peptides; "
                    f"k_large={self._k_large} requires at least that many."
                )
        for s in self._train_toggle:
            if self.n_s_train[s] < self._k_small:
                raise ValueError(
                    f"Train set has {self.n_s_train[s]} {s} peptides; "
                    f"k_small={self._k_small} requires at least that many."
                )

    @staticmethod
    def _count_per_source(mols: list[MolItem]) -> dict[str, int]:
        counts = {s: 0 for s in SOURCE_NAMES}
        for m in mols:
            counts[m.source] += 1
        return counts

    # -------------------------- Label scaling ---------------------------------

    def _transform_label(self, raw: float) -> float:
        clipped = max(self.LABEL_MIN, min(self.LABEL_MAX, raw))
        mid = (self.LABEL_MAX + self.LABEL_MIN) / 2.0
        half_range = (self.LABEL_MAX - self.LABEL_MIN) / 2.0
        return (clipped - mid) / half_range

    def inverse_transform_label(self, scaled: float) -> float:
        mid = (self.LABEL_MAX + self.LABEL_MIN) / 2.0
        half_range = (self.LABEL_MAX - self.LABEL_MIN) / 2.0
        return scaled * half_range + mid

    @staticmethod
    def _transform_label_cls(raw: float) -> float:
        if raw <= -6.5:
            return 0.0
        if raw >= -5.5:
            return 1.0
        return raw / 4.0 + 2.0

    @property
    def d_atom(self) -> int:
        return self._d_atom


# -----------------------------------------------------------------------------
# ToggleBatchSampler
# -----------------------------------------------------------------------------

class ToggleBatchSampler(Sampler):
    """Per-source quota sampler with optional small-source toggle slot.

    Each batch contains:
      - ``k_large`` peptides from each source in ``always_on_sources``.
      - ``k_small`` peptides from one of ``toggle_sources``, chosen
        uniformly at random per batch. Skipped when ``toggle_sources``
        is empty (e.g. single-source training).

    Within-source draws use a continuous-stream reshuffle (no peptide is
    dropped at a shuffle boundary). Yields lists of dataset indices for
    ``DataLoader(batch_sampler=...)``.
    """

    def __init__(
        self,
        src_to_indices: dict[str, list[int]],
        always_on_sources: list[str],
        toggle_sources: list[str],
        k_large: int,
        k_small: int,
        num_batches: int,
        seed: int,
    ):
        if not always_on_sources:
            raise ValueError("always_on_sources cannot be empty.")
        for s in always_on_sources + toggle_sources:
            if s not in src_to_indices:
                raise KeyError(f"src_to_indices missing source '{s}'.")
            if not src_to_indices[s]:
                raise ValueError(f"src_to_indices['{s}'] is empty.")
        self._src_to_indices = {s: list(src_to_indices[s])
                                for s in always_on_sources + toggle_sources}
        self._always_on = list(always_on_sources)
        self._toggle    = list(toggle_sources)
        self._k_large = k_large
        self._k_small = k_small
        self._num_batches = num_batches
        self._seed = seed

    def __len__(self) -> int:
        return self._num_batches

    def __iter__(self):
        rng = random.Random(self._seed)
        streams = {
            s: self._infinite_stream(rng, self._src_to_indices[s])
            for s in self._always_on + self._toggle
        }
        for _ in range(self._num_batches):
            batch: list[int] = []
            for s in self._always_on:
                batch.extend(itertools.islice(streams[s], self._k_large))
            if self._toggle:
                toggle = rng.choice(self._toggle)
                batch.extend(itertools.islice(streams[toggle], self._k_small))
            rng.shuffle(batch)
            yield batch

    @staticmethod
    def _infinite_stream(rng: random.Random, indices: list[int]):
        """Yield shuffled ``indices`` forever, reshuffling at each cycle end."""
        while True:
            yield from rng.sample(indices, len(indices))


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _strip_year_prefix(raw_source: str) -> str:
    """Convert ``"2020_Townsend"`` -> ``"Townsend"``. Raise on unexpected input."""
    parts = str(raw_source).split("_", 1)
    if len(parts) != 2 or parts[1] not in SOURCE_NAMES:
        raise ValueError(
            f"Unexpected Source value '{raw_source}'; expected '<year>_<name>' "
            f"with name in {SOURCE_NAMES}."
        )
    return parts[1]


# -----------------------------------------------------------------------------
# Smoke test
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    REPO  = pathlib.Path(__file__).resolve().parent.parent
    CSV   = REPO / "data" / "CycPeptMPDB-4D.csv"
    CACHE = REPO / "data" / "full_hexane+water_noH.pt"

    if not CACHE.exists():
        print(f"Cache not found at {CACHE}; skipping live smoke test.")
        sys.exit(0)

    loader = MMPLoader(
        csv_path=CSV,
        cache_file=CACHE,
        env=["water", "hexane"],
        total_conformers=10,
        conformers_per_env=5,
        split=0,
        k_large=8,
        k_small=4,
        num_train_batches_per_epoch=296,
        num_workers=0,
        seed=42,
    )
    print(f"d_atom: {loader.d_atom}")
    print(f"per-source train: {loader.n_s_train}")
    print(f"per-source val:   {loader.n_s_val}")
    print(f"per-source test:  {loader.n_s_test}")

    batch = next(iter(loader.train_dataloader()))
    n = len(batch["CycPeptMPDB_ID"])
    print(f"\n--- first train batch (n={n}) ---")
    print(f"  source counts in batch: "
          f"{ {s: batch['source'].count(s) for s in SOURCE_NAMES} }")
    print(f"  loss_weight (first 4): {batch['loss_weight'][:4].tolist()}")
    print(f"  target.shape: {tuple(batch['target'].shape)}")
