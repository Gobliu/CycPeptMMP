# MARCEL Benchmark Summary (ICLR 2024)

Paper: "Learning Over Molecular Conformer Ensembles: Datasets and Benchmarks"
Authors: Zhu, Hwang, Adams, Liu, Nan, Stenfors, Du, Chauhan, Wiest, Isayev, Coley, Sun, Wang
Code: https://github.com/SXKDZ/MARCEL (cloned to ~/GitHub/MARCEL)

## What it is
Benchmark paper (not a new architecture). Defines 4 datasets / 9 regression tasks, tests 6 3D GNN backbones with conformer ensemble strategies.

## Architecture pattern (same as ours)
```
Conformers → shared 3D GNN → per-conformer embeddings → set encoder → prediction
```

## Datasets
| Dataset   | Molecules       | Conformers | Avg Heavy Atoms | Tasks                      |
|-----------|-----------------|------------|-----------------|----------------------------|
| Drugs-75K | 75,099          | 558,002    | 30.56           | IP, EA, electronegativity  |
| Kraken    | 1,552           | 21,287     | 23.70           | Sterimol B5/L, buried B5/L |
| EE        | 872 reactions   | ~29K       | 59.32           | Enantiomeric excess        |
| BDE       | 5,915 reactions | ~114K      | 29-32           | Bond dissociation energy   |

## Backbones tested
SchNet, DimeNet++, GemNet, PaiNN, ClofNet, LEFTNet

## Key findings

### 1. Ensemble learning works
Improves over single-conformer in 48/54 experiments.

### 2. Aggregation: DeepSets > Self-Attention > Mean
- DeepSets (MLP -> sum -> MLP): best in 42/54 experiments
- Self-attention: inconsistent, sometimes hurts
- Mean pooling: weakest

DeepSets matches the physics — ensemble property is a sum over independent conformer contributions (Boltzmann average).

### 3. No universal best backbone
- GemNet: best on large datasets and reaction tasks
- DimeNet++: best on small datasets (simpler = more data-efficient)
- PaiNN: middle of the pack

### 4. Conformer data augmentation is cheap and effective
Random conformer per epoch at training, lowest-energy at inference.
Especially effective with noisy conformers (force-field level).

### 5. 2D models surprisingly competitive
On electronic properties (IP, EA), 2D GNNs nearly match 3D.
But 3D is essential for steric and reaction tasks.

## Relevance to EnsemFormer
- Our architecture matches their Strategy 2 exactly
- Their finding that DeepSets beats attention is worth noting — but our Transformer is justified for future diffusion-generated conformers where attention can filter noise
- They cap at 20 conformers per molecule
- PaiNN hyperparams: hidden=128, n_layers=6, n_rbf=64, cutoff=12.0 Å (much larger than our initial settings)

## Related work
- Adams & Coley (2025): DimeNet++ insensitive to conformer geometry. Performance improves when functionally relevant conformer is present.
- CREMP dataset: 36K macrocyclic peptides, 31M conformers, 3,258 overlap with CycPeptMPDB.
