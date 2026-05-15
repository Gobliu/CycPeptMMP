# Cross-source bias cancellation: experimental plan (length-6 pool)

Plan for the experimental sub-series that supports Contribution 2 of the
matched-molecular-pair-graph paper (differential prediction cancels
inter-lab PAMPA bias). Narrows §3.8 of
`docs/publication-readiness-pair-graph.md` to a single peptide length
and sharpens the experimental designs.

Last updated: 2026-05-11.

---

## 1. Claim and scope

**Headline claim**: Inter-lab PAMPA inconsistency in CycPeptMPDB hurts
single-peptide model performance. The pair-graph siamese-F framework is
structurally invariant to per-source scale offsets (within-source Delta_y
supervision) and we demonstrate this both on real cross-lab duplicates
and under controlled synthetic bias.

**Scope**: **length-6 peptides only**. Length-6 is the only length in
CycPeptMPDB with broad cross-source coverage (16 sources contribute
length-6 PAMPA peptides; lengths 7/8/9/12/14 are single-source or close
to it). Other lengths cannot anchor a cross-source residual figure.

**Position in the paper**: this plan implements §3.8 (cross-source
residual analysis) from `docs/publication-readiness-pair-graph.md`,
narrowed to length-6 + with three sharper experimental designs replacing
the earlier residual-distribution proposal.

---

## 2. Pre-experiment fact: lab bias on duplicates

CycPeptMPDB's full PAMPA pool (6,941 rows, 36 sources) contains
**19 peptides reported by 2+ sources** (Structurally_Unique_ID with
>=2 distinct Source values, PAMPA-bearing). Of these:

```
n_sources    n_peptides     example
   2            16
   5             1          "compound.9"
   6             1          "Cyclosporine A"
   7             1          "1NMe3"
```

For the 19 multi-source peptides:

```
median std of PAMPA across labs   0.55 log units
median range across labs          1.08
90th-percentile std               1.08
max range observed                2.46  ("compound.9", 5 labs)
```

This is a direct empirical measurement of inter-lab inconsistency with
chemistry held constant. The pair-graph's R2_test/MAE on Kelly is
~0.18 log; the lab-bias std is **~3x larger than the model's
prediction error**, so lab bias dominates the noise floor for any
single-peptide approach.

This finding is reportable **pre-experiment**, requires no model
training, and is the strongest single piece of evidence for the
bias-cancellation motivation.

---

## 3. Data setup

### 3.1 12-source length-6 pool

Selection criteria: PAMPA-bearing, Monomer_Length == 6, source has
>= 10 length-6 PAMPA peptides.

```
Source                    n      %     assay tag
---------------------------------------------------------
2020_Townsend           1063   52.78   PAMPA
2016_Furukawa            688   34.16   PAMPA (8 also Caco2)
2015_Wang                 62    3.08   PAMPA+Caco2
2018_Naylor               54    2.68   PAMPA+RRCK
2022_Taechalertpaisarn    52    2.58   PAMPA (5 also Caco2)
2021_Golosov              19    0.94   PAMPA (7 also RRCK)
2015_Bockus_2             17    0.84   PAMPA+Caco2
2015_Bockus_1             15    0.74   PAMPA / PAMPA+RRCK
2015_Ahlbach              13    0.65   PAMPA
2020_Hosono               11    0.55   PAMPA
2015_Marelli              10    0.50   PAMPA+Caco2
2022_Bhardwaj             10    0.50   PAMPA
---------------------------------------------------------
Total                   2014  100.00   12 sources
```

### 3.2 Why two big training anchors (Townsend + Furukawa)

The pool deliberately includes both Townsend and Furukawa as training
anchors, not one. Reasons:

- **Chemistry diversity**: only **1.4% Murcko scaffold overlap**
  between Townsend (39 scaffolds) and Furukawa (213 scaffolds);
  Townsend uses standard AAs + N-methylation (14 monomers), Furukawa
  uses specialty Mono1/34/38 + pentyl_Gly chemistry (32 monomers)
- **Atom-type compatibility**: both use C/H/N/O (Furukawa also has
  trace Cl); chemprop can process both without OOD atoms
- **Two scale-distinct anchors** is a harder problem for single-peptide
  than one anchor + small sources -- forces the model to reconcile two
  big-source scales

**Important caveat**: the Townsend-Furukawa PAMPA mean difference of
0.43 log units is **NOT a clean lab-bias measurement** (different
peptides, different chemistry). It cannot be attributed to lab offset
versus intrinsic chemistry difference. The 0.55 log std from
Section 2 remains the only clean lab-bias number; the
Townsend-Furukawa mean diff is mentioned only as context for pool
heterogeneity, not as evidence.

### 3.3 Cross-source duplicates at length-6

9 of the 19 cross-source duplicates are length-6 (26 total peptide-lab
observations, 11 distinct labs):

```
Peptide       n_labs  range  Labs (PAMPA value)
-----------------------------------------------------------------------------------
1NMe3            7    2.00   Bockus_1 -5.52, Lewis -4.50, Marelli -4.40,
                             Nielsen -6.00, Wang -6.24, Hickey -6.40, Naylor -5.52
compound.9       5    2.46   Rezai_1 -8.10, Lewis -6.55, Wang -5.91,
                             Naylor -5.64, Hosono -6.52
compound.1       2    0.74   Rezai_1 -6.20, Wang -5.46
compound.4       2    1.41   Rezai_1 -7.20, Wang -5.79
compound.8       2    1.14   Rezai_1 -8.10, Wang -6.96
Compound.6       2    0.11   Wang -6.11, Hosono -6.22
Compound.7       2    0.46   Wang -6.12, Hosono -5.66
Compound.8       2    0.11   Wang -5.89, Hosono -6.00
Compound.28      2    1.94   Frost -5.81, Saunders -7.75
```

**Structural limitation**: Furukawa and Townsend (the planned training
anchors) do NOT appear in any length-6 duplicate. The duplicate-based
test measures lab-invariance **among the small labs**, not against the
training-anchor scale.

### 3.4 Per-source pair graphs

- Existing length-6 pair-graph PKLs: Townsend, Furukawa, Wang, Naylor
  (from `data/CycPeptMPDB_4D/*_pair_graph.pkl`)
- To build: Taechalertpaisarn, Golosov, Bockus_2, Bockus_1, Ahlbach,
  Hosono, Marelli, Bhardwaj
- Per-source dist cutoff: target ~3 edges per peptide median; small
  sources may need cutoff >=2 or >=3 to reach this

---

## 4. Experiments

Three independent sub-experiments, each addressing a different aspect
of the lab-bias claim.

### 4.1 Experiment A (option 1): duplicates as held-out lab-invariance test

**Goal**: show that pair-graph predictions on real cross-lab duplicates
are uncorrelated with training-set lab size, while single-peptide
predictions are anti-correlated (closer to bigger training labs).

**Setup**:
1. Exclusion list: 9 length-6 duplicate Structurally_Unique_IDs.
2. 10 stratified splits over the 2,005 non-duplicate length-6 peptides
   (existing `strat_split_<k>` machinery; by (Source, PAMPA quartile
   per source), SUI grouping).
3. Train pair-graph + single-peptide on each split (20 training runs).
4. Inference per split: predict held-out non-duplicate peptides
   (standard R1/R2/R3 eval) AND the 9 duplicates (same in every split).
5. Aggregate duplicate predictions across 10 splits (90 predictions per
   peptide-lab combination).

**Primary diagnostic**: Spearman rank correlation between training-set
lab size and per-lab MAE on duplicates.

For each lab L participating in length-6 duplicates:
- size_L = median across splits of (# training peptides from L at
  length-6, after duplicate exclusion)
- MAE_L^model = mean over (peptide X measured by L, split s) of
  |f_split_s^model(X) - PAMPA_L(X)|

Compute Spearman(size_L, MAE_L^model) for each model. Bootstrap 95% CI
by resampling duplicate peptides + splits.

**Expected**:
- Pair-graph: Spearman rho ~ 0
- Single-peptide: Spearman rho < 0

**Figure**: scatter (size_L on x, MAE_L on y), one set of points per
model, with a horizontal-ish line for pair-graph and a downward-sloping
line for single-peptide.

**Hard limitations**:
- 9 peptides, 26 observations, ~11 labs (uneven: Wang 7, Hosono 4,
  Rezai_1 4, Naylor 2, others 1-2)
- Statistical power is modest; effect must be large to detect
- **No Furukawa/Townsend coverage**: this experiment does NOT directly
  test whether the dominant training anchors bias predictions
  (Experiment B covers that)
- Lab training-size range narrow: ~9 (Marelli) to ~55 (Wang)
- Some duplicate-participating labs are too small to be in training
  even before exclusion: Lewis (2 length-6), Saunders (1), Hickey (2),
  Nielsen (3). They appear in test-only role; the model's prediction
  is compared against their measurements but they contributed no
  training data. This is fine -- it tests the model's behavior against
  unseen labs.

### 4.2 Experiment B (option 2): synthetic bias on Townsend

**Goal**: directly quantify how much per-source scale offset shifts
each model's predictions, under controlled bias magnitude with
chemistry held identical.

**Setup**:
1. Take Townsend-2020 length-6 alone (1,063 peptides, single PAMPA
   assay).
2. Random split into halves A and B (~531 each); fix split for
   reproducibility.
3. Sweep bias_offset over {0.0, 0.27, 0.55, 0.82, 1.10, 1.50} log
   units. Centered on 0.55 (the empirical duplicate std).
4. For each bias_offset:
   - Add bias_offset to all half-B PAMPA values.
   - Label A and B as separate "sources" (within-source pairing only
     within A or within B).
   - Train pair-graph and single-peptide on the resulting
     two-source dataset.
   - Compute f_bias(X) for held-out test peptides.
5. Hold out 10% of A and 10% of B as a fixed test set across all bias
   levels.

**Primary diagnostic**: mean over test peptides of
|f_bias(X) - f_no_bias(X)|, plotted as a function of bias_offset.

**Expected** (analytically derived from Delta_y supervision invariance):
- Pair-graph: flat at 0 across all bias magnitudes. The +bias_offset
  cancels exactly in within-source Delta_y supervision; f's parameters
  converge to the same solution as bias_offset == 0.
- Single-peptide: linear in bias_offset with slope ~ 0.5. Half the
  targets are shifted by +bias_offset; the random A/B split is
  invisible in input features (chemprop sees only SMILES), so the
  model fits the global mean = no_bias_mean + bias_offset/2. Every
  prediction shifts by bias_offset/2.

**Figure**: line plot, x = bias_offset (0 to 1.5 log), y = mean
|f_bias - f_no_bias|, one line per model.

**Important assumption to disclose**:
- The baseline single-peptide model does **not** see source-as-input
  feature. If it did, it could learn the synthetic offset trivially
  and pair-graph's advantage on this test would disappear.
- This matches how chemprop is typically used (SMILES-only input).
- Pair-graph's structural invariance does not depend on the absence
  of source-as-input; it's a property of the loss function.

**Caveat to disclose**:
- Synthetic uniform offset is the simplest model of lab bias. Real
  lab bias may be heteroscedastic (more variance for some peptide
  classes than others) or peptide-specific (some peptides are easier
  to measure consistently). Pair-graph's structural invariance still
  holds for any per-source offset structure, but the slope-0.5
  single-peptide result is specific to the uniform-shift case.

### 4.3 Experiment C: multi-source pool MAE with source-as-feature ablation

**Goal**: the realistic-claim experiment (pair-graph vs single-peptide
on the 12-source pool), with attribution test that disentangles lab
bias from chemistry generalization.

**Setup**:
1. 12-source length-6 pool (2,014 peptides) with existing
   `strat_split_<k>` 10-split machinery.
2. Train 4 models per split:
   - Pair-graph (baseline; no source feature)
   - Single-peptide chemprop (baseline; no source feature)
   - Single-peptide chemprop + source-as-one-hot input
   - (Optionally) Pair-graph + source-as-one-hot input -- expected
     redundant since within-source supervision already encodes source
3. Evaluate all variants on R1/R2/R3 regimes; per-source MAE
   breakdown.

**Primary diagnostic**:
- Gap_baseline = MAE_single_peptide - MAE_pair_graph (overall and per
  source)
- Gap_with_src = MAE_single_peptide_src - MAE_pair_graph_src (same)
- Reduction = Gap_baseline - Gap_with_src
  - **Large reduction**: the baseline gap was lab bias (now learnable
    by single-peptide via source feature)
  - **Small reduction**: the gap was chemistry generalization, not
    bias

**Confounding disclosure**:
- The unconfounded multi-source MAE win for pair-graph (without source
  feature) combines lab-bias absorption AND chemistry generalization
  difficulty
- The source-feature ablation lets us decompose

**Per-source MAE figure**: bar chart, x = source (sorted by size),
y = MAE per source, grouped bars for {pair-graph, single-peptide,
single-peptide+src}. Demonstrates that source-feature helps
single-peptide on small sources but doesn't fully close the gap.

---

## 5. Evidence chain for the paper

Three independent lines support the bias-cancellation claim:

```
Evidence                          Strength   What it shows                                  Confounds
-----------------------------------------------------------------------------------------------------------------
0.55 log std on duplicates        High       Lab bias is real, measurable, ~3x model MAE   None (pre-experiment)
Experiment B (synthetic bias)     High       Structural invariance: slope 0 vs slope 0.5   Synthetic, not real bias
Experiment A (real duplicates)    Modest     Pair-graph lab-invariance on real data        Small sample, no big-anchor
Experiment C (multi-source MAE)   Realistic  Pair-graph wins on diverse pool               Bias + chemistry confounded
Experiment C (src-feature ablation)  Strong  Decomposes win into bias vs chemistry         Adds training runs
```

The combined narrative:

1. **Lab bias is empirically measurable** at 0.55 log std (duplicates,
   no model needed).
2. **Pair-graph is structurally invariant** to per-source bias; slope
   of prediction-shift vs bias-magnitude is ~ 0, single-peptide's is
   ~ 0.5 (Experiment B).
3. **On real-data duplicates**, pair-graph predictions don't track
   training-lab size while single-peptide's do (Experiment A).
4. **On a multi-source pool**, pair-graph outperforms single-peptide;
   most but not all of the gap is recovered by giving single-peptide
   the source as input feature (Experiment C ablation). The
   remaining gap is chemistry generalization.

This decomposition gives reviewers a complete and honest picture
without the conflation that earlier framings allowed.

---

## 6. Pipeline & infrastructure

### 6.1 Data prep
- New script: subset CycPeptMPDB to length-6 + PAMPA + 12 sources
  >=10 -> CSV
- Exclude 9 duplicate Structurally_Unique_IDs (Experiment A) or
  reserve for held-out test (depending on experiment)
- Reuse existing `strat_split_<k>` 10-split machinery

### 6.2 Pair graphs
- Build per-source length-6 pair graph PKLs for the 8 new sources
  (Taechalertpaisarn, Golosov, Bockus_2, Bockus_1, Ahlbach, Hosono,
  Marelli, Bhardwaj)
- Reuse existing 4 PKLs (Townsend, Furukawa, Wang, Naylor)
- Per-source dist cutoff: target ~3 edges per peptide median; report
  the cutoff used in each pair-graph

### 6.3 Training
- Chemprop baseline: existing hf=128/d=3/dropout=0/agg=norm config
- Pair-graph: existing matched_molecular_pair_graph config with
  chemprop2d backbone, hf=128
- Source-as-feature variants: extend the chemprop config to take a
  one-hot source vector concatenated to molecule features (new
  config + small loader change)

### 6.4 Evaluation
- Standard pair_eval pipeline
  (`scripts/main_eval_matched_molecular_pair_graph.py`)
- New script: duplicate-prediction extraction + Spearman rank
  correlation
- New script: synthetic-bias sweep runner (Experiment B)
- New script: per-source MAE breakdown for Experiment C

---

## 7. Open decisions

1. **Pair-graph + source feature variant**: whether to include in
   Experiment C. Likely redundant since within-source supervision
   already encodes source, but worth a single training run to confirm.
2. **Bias magnitudes for sweep**: proposed {0, 0.27, 0.55, 0.82, 1.10,
   1.50}. Could be denser around 0.55 if the slope estimate needs
   tighter fitting.
3. **Per-source pair-graph cutoffs** for the 8 new sources -- need to
   compute pair counts at dis=1, 2, 3 for each source and pick.
4. **Sample-size mitigations for Experiment A**: should we relax the
   length-6 restriction for Experiment A only, to include length-11
   duplicates (8 more peptides, mostly CsA variants)? Trade-off:
   stronger statistics vs. mixing lengths in the diagnostic.
5. **Bonferroni / multiple-test correction** if reporting per-lab
   stats AND a combined correlation -- decide before running.

---

## 8. Estimated effort

```
Data prep + 8 new pair graphs                   1 day
Experiment A (option 1): 10 splits x 2 models   1 day
Experiment B (option 2): 6 biases x 2 models    1-2 days
Experiment C: 10 splits x 4 models              1 day
Analysis + figures                              2 days
                                                ----
                                                ~6-7 days
```

---

## 9. Cross-references

- `docs/publication-readiness-pair-graph.md` -- §3.8 (parent
  cross-source residual analysis spec; this plan replaces and sharpens
  it)
- `docs/design/peptide-pair-distance.md` -- 4-axis distance rule
  governing pair-graph construction
- `docs/design/mmp-architecture-and-sampling-design.md` -- pair-graph
  siamese-F architecture
- `docs/data-analysis/peptide-pair-graph-summary.md` -- per-source
  edge stats for existing pair graphs
- `docs/experiment/mmp-graph-vs-chemprop-baseline-kelly-10splits.md`
  -- Kelly-only headline result (the no-multi-source baseline)
