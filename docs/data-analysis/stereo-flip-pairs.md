# D/L-flip pair analysis

Peptides sharing the same 2D topology but differing in chirality form
**D/L-flip pairs**. The number of chiral-center differences between two stereoisomers
is the **flip count**. 1-flip pairs (single L/D switch) are the cleanest test of
whether a model captures chirality on a fixed scaffold.

(File name keeps the legacy `stereo-flip-pairs` slug; the data artifacts
`stereo_diff_matrices.pkl` / `compute_stereo_diff_matrices.py` are also
unchanged. In prose we use "D/L flip" for the axis.)

## Role: independent cross-check for the per-source pair pipeline

`stereo_diff_matrices.pkl` is built by RDKit topology clustering
(`Chem.RemoveStereochemistry` + canonical SMILES) and is **independent** of
the Sequence-based Hamming-1 pipeline that produces
`<source>_pairs.pkl[category=='D/L flip']`. The two methods should agree
on the set of 1-flip pairs (same data, different mechanism). Discrepancies
flag edge cases worth investigating — Sequence/HELM parsing bugs, atom
canonicalisation issues, or subtle chiral-center cases that one method
catches and the other misses. Confirmed agreement (e.g. Kelly: 1,166
within-library variable-position D/L flips match exactly between the two
pipelines) gives high confidence in both.

## Data artifacts

### Topology clusters
- **Path**: `/home/liuw/GitHub/Data/CycPeptMPDB_4D/topology_clusters.csv`
- **Format**: CSV, 5160 rows
- **Columns**: `CycPeptMPDB_ID, cluster_id, cluster_size, Source, PAMPA, SMILES, topology_smiles`
- **Built by**: `scripts/data_analysis/cluster_by_topology.py`
- Grouping key: canonical SMILES after `Chem.RemoveStereochemistry` (strips atom
  chirality and bond E/Z).

### Per-cluster flip + DeltaPAMPA matrices
- **Path**: `/home/liuw/GitHub/Data/CycPeptMPDB_4D/stereo_diff_matrices.pkl`
- **Format**: Python pickle, `dict[cluster_id] -> dict`
- **Built by**: `scripts/data_analysis/compute_stereo_diff_matrices.py`
- Per-cluster entry:
  ```
  {
      'ids':               list[int],       # CycPeptMPDB_ID per matrix row
      'sources':           list[str],       # Source per row
      'pampa':             np.ndarray (N,)  # PAMPA per row
      'flip_matrix':       np.ndarray (N,N) int32   # # stereocenters differing
      'pampa_diff_matrix': np.ndarray (N,N) float32 # pampa[i] - pampa[j]
  }
  ```
- Atom alignment across stereoisomers uses
  `Chem.CanonicalRankAtoms(mol, includeChirality=False)` so the same carbon has
  the same canonical index in every cluster member — position-wise chirality
  comparison is a valid flip count.
- Only clusters with >=2 members are included.

### Loading
```python
import pickle
with open("/home/liuw/GitHub/Data/CycPeptMPDB_4D/stereo_diff_matrices.pkl", "rb") as f:
    clusters = pickle.load(f)
```

## Cluster statistics

Source: run of `scripts/data_analysis/cluster_by_topology.py` on CycPeptMPDB-4D (5160 peptides).

| Quantity                          | Value |
| --------------------------------- | ----- |
| Total peptides                    | 5160  |
| Total clusters                    | 829   |
| Singleton clusters                | 484   |
| Multi-member clusters             | 345   |
| Peptides in multi-member clusters | 4676  |

## Flip-count statistics (multi-member clusters only)

Source: run of `scripts/data_analysis/compute_stereo_diff_matrices.py`.

| Quantity              | Value                              |
| --------------------- | ---------------------------------- |
| Multi-member clusters | 345                                |
| Total unordered pairs | 76151                              |
| Max flip count        | 8                                  |
| **1-flip pairs**      | **7006** (mean \|DeltaPAMPA\| = 0.585) |

Non-monotonic trend in mean |DeltaPAMPA| vs flip count — peaks at 2–3 flips, then
decreases — suggests chirality effects are **not additive**, consistent
with chameleon folding.

Baseline for interpreting signal size: intra-report PAMPA std ~ 0.206
(paper Table 1). 1-flip pairs have mean |DeltaPAMPA| ~ 2.8x that floor -> learnable.

### Cluster membership by source

- **343 / 345** multi-member clusters are single-source.
- **2 / 345** are mixed (Wang + Naylor only).

**Per-source breakdown of single-source clusters:**

| Source                    | Clusters | Peptides in clusters | 1-flip pairs |
| ------------------------- | -------: | -------------------: | -----------: |
| 2020_Townsend             |      242 |                 2949 |         4307 |
| 2021_Kelly                |       58 |                 1392 |         2208 |
| 2016_Furukawa             |       36 |                  306 |          486 |
| 2015_Wang                 |        7 |                   20 |            3 |
| **total (single-source)** |  **343** |             **4667** |     **7004** |

2018_Naylor has **zero** single-source multi-member clusters — all its stereoisomer neighbors are in the mixed clusters below.

**Mixed-source clusters:**

| cluster_id | N members | Source composition | 1-flip pairs |
| ---------- | --------: | ------------------ | -----------: |
| 192        |         7 | Wang: 6, Naylor: 1 |            2 |
| 203        |         2 | Wang: 1, Naylor: 1 |            0 |

Pair-level: 76144 / 76151 (99.99%) same-source; 7005 / 7006 1-flip pairs same-source.

**Implications**

1. D/L-flip ranking is **within-report** by construction -> the noise floor is the 0.206 intra-report sigma, not the 0.867 inter-report sigma (paper Table 1). Cross-source calibration bias is **not** a confounder for flip-pair losses / metrics.
2. **Wang / Naylor contribute <0.1% of the flip-pair signal** (7 pairs out of 7006 involve either). Pair-ranking effectively trains on Townsend + Kelly + Furukawa only. Wang / Naylor remain valuable as chemical-space diversity + LOSO probes on absolute scale, not for ranking.

## 1-flip pairs by stratified split

For each of the 10 `strat_split_*` columns in
`/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv` (source x PAMPA-quartile
stratified 80/10/10; see `scripts/prepare_splits.py`):

| split         | test–test | one-test / one-non-test | any-test involvement |
| ------------- | --------: | ----------------------: | -------------------: |
| strat_split_0 |        75 |                    1314 |                 1389 |
| strat_split_1 |        70 |                    1278 |                 1348 |
| strat_split_2 |        83 |                    1256 |                 1339 |
| strat_split_3 |        78 |                    1241 |                 1319 |
| strat_split_4 |        69 |                    1261 |                 1330 |
| strat_split_5 |        65 |                    1228 |                 1293 |
| strat_split_6 |        78 |                    1215 |                 1293 |
| strat_split_7 |        71 |                    1251 |                 1322 |
| strat_split_8 |        72 |                    1244 |                 1316 |
| strat_split_9 |        78 |                    1217 |                 1295 |

- **test–test**: both peptides are in test. Mean ~ 74 per split, matches the
  7006 x 0.1^2 ~ 70 expectation for a 10% test fraction. These are the pairs
  usable for a test-side ranking/pair-accuracy metric where neither peptide was
  seen during training.
- **one-test / one-non-test**: the other peptide is in train **or** val.
- **any-test involvement** = test–test + one-test/one-non-test.
