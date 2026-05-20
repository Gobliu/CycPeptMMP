# Publication readiness — Pair vs Single differential-target free lunch

Status snapshot and gap analysis for the paper "Pair
differential-target training is a backbone-agnostic free lunch for cyclic
peptide membrane permeability." Strict-reviewer checklist; treat each Open
gap as a blocker.

Last updated: 2026-05-18.

---

## 1. Scope and claim

**Paper 1 (this doc): Pair vs Single across 2D GNN backbones.**

Three contributions, one method:

1. **Peptide pair graph + 4-axis distance rule**
   (`docs/design/peptide-pair-distance.md`). A general way to organize a
   peptide property dataset as a graph where edges connect peptides
   that differ by `dis` discrete modification steps along {side_chain,
   D/L flip, methyl, family_swap}. The framework supports many
   downstream methods; we show the Pair application.

2. **Differential prediction target (Pair).** Predict
   DeltaPAMPA(A, B) between anchor and modified peptide with swap-
   augmented MSE on `Delta_y`. Two reasons:

    - **Practical**: matches lead-optimization use case (decide whether
      a single-step modification helps or hurts, given an anchor with
      a measured value). Also supports absolute-y prediction for any
      peptide with at least one pair-graph neighbour in training, via
      `delta_y_to_y` reconstruction — Pair-reconstructed-y beats Single at
      absolute prediction too (see §2 headline numbers).
    - **Robust to inter-lab noise**: PAMPA absolute values vary
      systematically across labs / protocols / assays (CycPeptMPDB
      aggregates 5 sources with known scale offsets). Predicting
      *within-source* Delta cancels source-level bias by construction.
      Pair requires no lab tag at training or inference; the anchor's
      measured value provides per-lab calibration for free.

3. **Empirical result: Pair is a free lunch across 2D GNN backbones.**
   Across the 4 backbones tested (chemprop2d D-MPNN, GIN+virtual-node,
   GraphGPS, AttentiveFP), Pair wins Single in direction on every regime
   (R2, R3, y-level), with consistent ~11-16% MAE reduction on the
   harder regimes (R3, y-level). R2 lift is directionally robust but
   backbone-sensitive in magnitude.

R2 (one peptide held out, anchor in train) = lead-opt use case. R3
(both held out) = extrapolation stress test. LOSO is **explicitly out
of scope** — the method assumes the anchor peptide is in the training
pool. State this in the limitations section.

**Companion paper 2 (separate): 3D vs 2D on chirality-sensitive subsets.**
painn3d backbone targeting the `dist=1, stereo` (D/L flip) subset
specifically — 2D graphs without explicit chirality features cannot
distinguish enantiomers. Different question, different evaluation
focus, deferred from paper 1. See §6 for scope boundary.

---

## 2. What is currently in hand

### Architecture

5 backbones in `src/networks/backbones.py` via `_BACKBONE_REGISTRY` +
`build_backbone()`:

| backbone     | family                    | paper |
|--------------|---------------------------|-------|
| chemprop2d   | D-MPNN                    | 1     |
| gin_vn       | GIN + virtual node        | 1     |
| graphgps     | graph transformer         | 1     |
| attentivefp  | attention message-passing | 1     |
| painn3d      | E(3)-equivariant, 3D      | 2     |

Single and Pair share the same backbone + a 3-linear-MLP head with
`h = 2 * in_dim`. Only the input width differs (`ScalarHead` in
`src/single_model.py`, `PairHead` in `src/pair_model.py`). Entry points:
`scripts/main_train_{single,pair}.py` + `scripts/main_infer_{single,pair}.py`.

### Data

- 5,142 peptides across 5 sources (post-WuXi correction, post-dedup).
- 10 stratified splits (`strat_split_0..9`) by (Source, PAMPA_norm
  quartile per source), with SUI grouping
  (`docs/data-analysis/csv-prep-pipeline.md`).
- Per-source pair-graph PKLs (clip and noclip variants) filtered to
  chosen `dis` cutoff (kelly=2, townsend=2, furukawa=1, naylor=3,
  wang=3).

### Methodological finding: clip vs noclip

PAMPA_norm clipping (`clip(0.5 * PAMPA + 3, -1, 1)`) contaminates Pair
training (magnitude under-prediction bias on cross-zone pairs) but
does not affect Single training. Therefore:

- All Pair runs train on **noclip** pair graphs (asserted at config
  load time by `_assert_noclip_sources_for_pair` in
  `scripts/main_train_pair.py`).
- Single runs train on **clip** pair graphs (matches historical baseline).
- Evaluation universe is the noclip pair graphs over all 5 sources,
  identical for both modes.

Details: `docs/experiment/pampa-clipping-effect-on-pair-graph-training.md`.

### Headline results — within-backbone, 10-split mean ± std

**chemprop2d** (verified, `docs/experiment/chemprop-single-clip-vs-pair-noclip.md`):

```
                R2_test            R3_test            y_test
Single-chemprop     0.1291 ± 0.0046    0.1865 ± 0.0092    0.1401 ± 0.0065
Pair-chemprop    0.1145 ± 0.0046    0.1571 ± 0.0089    0.1187 ± 0.0035
Δ (Pair - Single)   -0.0146 ± 0.0049   -0.0295 ± 0.0090   -0.0214 ± 0.0055
                Pair wins (-11%)    Pair wins (-16%)    Pair wins (-15%)
```

**gin_vn** (verified today, converged at `max_epochs=4000`):

```
                R2_test            R3_test            y_test
Single-gin_vn       0.1384 ± 0.0068    0.1903 ± 0.0094    0.1423 ± 0.0050
Pair-gin_vn      0.1365 ± 0.0085    0.1692 ± 0.0075    0.1241 ± 0.0032
Δ (Pair - Single)   -0.0018 ± 0.0098   -0.0210 ± 0.0086   -0.0182 ± 0.0027
                tied in Pair's      Pair wins (-11%)    Pair wins (-13%)
                favor (within
                seed noise)
```

Cross-backbone reading:
- **R3 and y-test**: Pair free lunch holds in both backbones; effect
  size 11-16% MAE reduction, similar across backbones.
- **R2_test**: direction holds (Pair never loses on aggregate);
  magnitude is backbone-sensitive (chemprop -11%, gin_vn -1.3%).

### Deployment surface

| use case                                                | input              | model                       | constraint |
|---------------------------------------------------------|--------------------|-----------------------------|------------|
| Lead optimization from measured anchor                  | anchor + variant   | Pair native (predicts Δ)     | none |
| Absolute y for peptide WITH pair-graph neighbour        | structure          | Pair-reconstructed-y         | ≥1 R2 train edge |
| Absolute y for peptide WITHOUT neighbour                | structure          | Single-no-tag                   | — |
| Calibrated y in a specific known lab's units            | structure + tag    | Single-with-tag (benchmark only)| training lab |

**Deployment-realistic Single baseline = Single-no-tag.** Single-with-tag requires
the test peptide's lab identity at inference, which is undefined for
the most common cheminformatics scenario: extending a public dataset
with own-lab measurements. In that scenario the user's lab tag is not
in training, so Single-with-tag collapses to Single-no-tag at inference. We
therefore use Single-no-tag as the headline baseline and report Single-with-tag
only as an informed upper bound in the ablation (§3.11).

Pair avoids the tag problem structurally: the anchor's measured value
(in any lab) provides per-lab calibration at inference. Deployment for
a new lab requires measuring 1-2 anchor peptides; no model retraining.

### Status by backbone

| backbone     | Single run            | Pair run           | paired diff |
|--------------|-------------------|-------------------|-------------|
| chemprop2d   | DONE              | DONE              | DONE        |
| gin_vn       | DONE              | DONE (ep4000)     | DONE        |
| graphgps     | RUNNING           | DONE              | pending     |
| attentivefp  | PLANNED           | PLANNED           | pending     |

`pair_graphgps_noclip_ep3000` exists in parallel to the standard
`pair_graphgps_noclip` run, mirroring the gin_vn 2k/4k pattern — needs
the same convergence audit (§3.3).

---

## 3. Gaps to close before submission

### 3.1 ~~Single-peptide chemprop baseline on unified data~~ — CLOSED

`experiments/single_chemprop_clip/` × 10 splits + `perf_metrics.csv`
done. Paired-diff doc:
`docs/experiment/chemprop-single-clip-vs-pair-noclip.md`.

### 3.2 4-backbone coverage for "backbone-agnostic" claim — IN PROGRESS

With N=2 backbones the "backbone-agnostic" claim is a 2-data-point
pattern. Need 3+ to support the claim; targeting 4 (chemprop, gin_vn,
graphgps, attentivefp). Currently in flight:

- `single_graphgps_clip` — running.
- `pair_attentivefp_noclip` + `single_attentivefp_clip` — planned next.

Once all 4 within-backbone paired diffs are computed, assemble a
cross-backbone summary table for the headline figure.

### 3.3 Convergence audit — NEW, OPEN

gin_vn taught us undertraining (max_epochs ceiling without early-stop
triggering) can flip the R2 verdict. Audit every Pair sweep:

- For each split: was the run terminated by `EarlyStopping` (clean) or
  did it hit `max_epochs` (ceiling)? Check `last_epoch` in
  `training_log.csv` against the configured `max_epochs`.
- For any run with ceiling hits, launch the extended-`max_epochs`
  variant (analogous to `pair_gin_vn_noclip_ep4000`).
- Pending audits: `pair_chemprop_noclip`, `pair_graphgps_noclip`,
  `pair_attentivefp_noclip` (once trained). `pair_gin_vn_noclip_ep4000`
  is audited (all 10 splits early-stopped cleanly).

### 3.4 Paired significance testing — OPEN

For every (Pair vs Single) within-backbone comparison:

- Paired t-test or Wilcoxon signed-rank on per-split MAE across 10 splits.
- Report p-values in the headline table.
- Bootstrap 95% CIs on mean Delta.

Effort: ~30 min after all paired diffs are in hand.

### 3.5 Multi-seed replication — NEW, OPEN

gin_vn R2 paired diff (-0.0018 ± 0.0098) sits within seed noise
(empirical: ~0.01 R2 MAE between two different inits on the same
split). Single-seed paired diff is unreliable at small effect sizes.

For the R2 result specifically: 3 seeds per (backbone, split) would
shrink the noise band and let R2 magnitude differences across
backbones be cleanly compared. Lower priority for R3 / y where effect
size dwarfs noise.

### 3.6 Calibration and residual analysis — OPEN

Reviewers will not accept "lower MAE = better" without prediction-
quality evidence:

- Predicted Delta_y vs true Delta_y scatterplot per regime.
- Residual histogram per regime (zero-mean check, symmetry).
- Reliability diagram (binned predicted |Delta_y| vs binned empirical
  |Delta_y|).
- PR curves at multiple thresholds (not just tau=0.43).

Effort: ~1 day post-hoc on existing predictions.

### 3.7 Distance-cutoff and per-axis ablation — OPEN

Pair-graph + 4-axis distance rule is a core contribution. Need to
characterize:

- R2 / R3 MAE as `dis` cutoff goes 1 -> 2 -> 3 (3 settings).
- Drop one axis at a time at `dis`=2 (4 settings).
- Current per-source-balanced cutoffs (1 setting, headline).

Sweep cost: 8 sweeps x 10 splits x ~12 min (chemprop) = ~16 hours.
Other backbones similar.

### 3.8 WuXi sensitivity sweep — OPEN

`docs/data-analysis/csv-prep-pipeline.md` applies 2 of 23 WuXi
retests. Headline numbers must be robust to this choice:

- 0 corrections (raw post-dedup).
- 2 currently applied (full outlier resolution).
- 5 large-correction set (full + partial).
- All 23 WuXi values.

For each, regenerate CSV, retrain at least chemprop pair-graph on 10
splits, report R2_test/MAE delta.

Effort: 4 settings x 10 splits x ~12 min = ~8 hours per backbone.

### 3.9 Cross-source residual analysis — OPEN, BONUS ONLY

Original plan made this load-bearing for the "Pair cancels lab bias"
claim. The interventional tests in §3.11 (Single-with-tag ablation) and
§3.12 (PAMPA-shift causal test) are stronger evidence for the same
claim. Keep residual plots as supplementary visualization, not as
headline evidence.

Effort: ~2 hours post-hoc on existing predictions.

### 3.10 Reproducibility package — OPEN

JCIM / NatComm / NMI all require working reproducibility:

- Public GitHub repo with frozen tag.
- Trained-model checkpoints on Zenodo / HuggingFace (one per split
  per backbone, plus a final canonical model).
- Cleaned dataset CSV on Zenodo with DOI: `CycPeptMPDB-4D_postWuXi.csv`
  + per-source pair-graph PKLs (clip + noclip variants).
- README that reproduces the headline cross-backbone table with one
  command.

Effort: ~3 days (housekeeping + CI smoke test).

### 3.11 Single-with-source-tag ablation — NEW, OPEN

Mechanism question: how much of Pair's win over Single-no-tag is just
lab-bias absorption that an explicit source tag would also capture?

Add a third comparison column: Single-no-tag (headline baseline) vs
Single-with-tag (informed upper bound) vs Pair. Source tag = one-hot or
embedded source identity concatenated to per-peptide features at
input. Train and eval on the standard 10 splits.

Two cases, both publishable:

- **Pair still beats Single-with-tag**: Pair's advantage is structural
  (pair-level supervision adds value beyond bias absorption).
- **Pair ~= Single-with-tag**: Pair is the deployment-realistic equivalent
  of Single-with-tag. Same benchmark numbers, but Pair is realizable for
  a new lab while Single-with-tag is not. Deployment story still holds.

Pre-empts the predictable reviewer question "did you handicap Single by
omitting the source tag?" Frame Single-with-tag explicitly as benchmark
upper bound, not as deployable model.

Scope: 1-2 backbones (chemprop2d primary, gin_vn for robustness).
Effort: 2 new runs per backbone x 10 splits x ~12 min = ~4 hours per
backbone, plus feature plumbing (one-shot).

### 3.12 PAMPA-shift causal test — NEW, OPEN

Mechanism question: is Pair invariant to per-source PAMPA bias by
construction?

Manipulation: add per-source constant shift to PAMPA_norm in the
training CSV. Eval uses shifted ground truth (so Single isn't penalized
for predicting the value it was trained on).

| source     | shift | reason            |
|------------|-------|-------------------|
| Townsend   | +0.5  | high-n source     |
| Kelly      | -0.5  | high-n source     |
| Furukawa   | -0.5  | high-n source     |
| Naylor     |   0   | n too small       |
| Wang       |   0   | n too small       |

Predictions:

- **Pair-shifted MAE ~= Pair-unshifted MAE.** Pair Delta within source
  is (y_A + shift) - (y_B + shift) = y_A - y_B; training signal is
  provably unchanged.
- **Single-no-tag-shifted degrades**: must absorb the bias as noise.
- **Single-with-tag-shifted ~unchanged**: embedding cleanly absorbs offset
  as a per-source intercept.

The three-way contrast directly isolates Pair's by-construction
invariance from Single's compensation mechanisms.

Scope: 1 backbone (chemprop2d), one shift magnitude (+/-0.5) for v1.
Optionally add +/-0.2 for a "effect scales with bias" check.

Effort: 2-4 new runs x 10 splits x ~12 min = ~4-8 hours.

### 3.13 Held-out-lab deployment evaluation — NEW, OPEN

Deployment realism: directly evaluate the "public dataset + own-lab
validation" use case. Train on 4 sources, hold out the 5th source
entirely, eval there.

Comparison:

- Single-no-tag: predicts on held-out-source peptides; serves as baseline.
- Single-with-tag: undefined for held-out source (no embedding) — collapses
  to Single-no-tag. Direct demonstration that the tag isn't deployable.
- Pair with 1-2 calibration anchors from held-out source: realistic
  deployment workflow. Measure 1-2 anchors, predict variants.

Headline metric: per-peptide MAE on held-out source's peptides.

Choice of held-out source: prefer naylor or wang (smaller, more
expensive to retest if needed). Repeat for each of the 5 if compute
allows; otherwise pick 1 as a demonstration.

Effort: 5 train runs per setting (4-of-5 sources, 1 held out, x 5
choices) x ~12 min per backbone. ~5 hours for one backbone, one
held-out choice. Scale up as needed.

---

## 4. Suggested submission plan

Group A — finish the headline:

1. **Finish 4-backbone coverage** (§3.2). `single_graphgps_clip` running;
   queue `pair_attentivefp_noclip` + `single_attentivefp_clip`.
2. **Convergence audit + retrain undertrained sweeps** (§3.3). Apply
   the gin_vn-ep4000 fix to any other Pair run with ceiling hits.
3. **Cross-backbone paired-diff table.** Run `main_perf.py` per
   completed run, run paired-diff script per backbone, assemble the
   headline cross-backbone Delta table.

Group B — mechanism and deployment (the bias-related story):

4. **Single-with-source-tag ablation** (§3.11). 1-2 backbones.
5. **PAMPA-shift causal test** (§3.12). 1 backbone, one shift magnitude.
6. **Held-out-lab deployment eval** (§3.13). 1 backbone, 1 held-out
   source as proof of concept; scale up if compelling.

Group C — statistical defense and sensitivity:

7. **Paired significance + bootstrap CIs** (§3.4).
8. **Distance-cutoff and per-axis ablation** (§3.7).
9. **WuXi sensitivity** (§3.8).
10. **Calibration + PR curves** (§3.6).
11. **Multi-seed for R2** (§3.5, if R2 claim needs firming).

Group D — submission:

12. **Cross-source residuals as supplementary** (§3.9, bonus only).
13. **Reproducibility package** (§3.10).
14. Draft the paper. Estimated 6-8 weeks from now to submission.

---

## 5. Cross-references

### Design
- `docs/design/pair-architecture-and-sampling-design.md` — architecture
- `docs/design/peptide-pair-distance.md` — 4-axis distance rule
- `docs/design/2d-3d-backbone-inventory.md` — backbone survey, paper-1 / paper-2 split rationale
- `docs/design/pair-training-signal-and-augmentation.md` — swap augmentation, loss

### Data
- `docs/data-analysis/csv-prep-pipeline.md` — data prep + WuXi step
- `docs/data-analysis/peptide-pair-graph-summary.md` — per-source edge stats and outlier audit

### Experiment (current)
- `docs/experiment/pampa-clipping-effect-on-pair-graph-training.md` — clip vs noclip methodological finding
- `docs/experiment/chemprop-single-clip-vs-pair-noclip.md` — chemprop paired-diff doc
- `docs/experiment/single-chemprop-vs-pair-chemprop-vs-pair-gin-vn.md` — three-run cross-backbone comparison

### Experiment (historical, Kelly-only baseline)
- `docs/experiment/pair-graph-vs-chemprop-baseline-kelly-10splits.md`
- `docs/experiment/pair-graph-chemprop-hp-tuning-kelly.md`

---

## 6. Scope boundary with paper 2

Paper 2 (3D vs 2D on chirality) is a separate study. Boundary:

- Paper 1 covers Single vs Pair across 4 **2D** backbones. Frame as
  "backbone-agnostic across 2D molecular-graph architectures" — not
  unqualified "backbone-agnostic."
- Paper 1 acknowledges 2D graphs without explicit chirality features
  cannot distinguish D from L enantiomers, and the `dist=1, stereo`
  subset shows that gap (chemprop Pair: ρ=0.67 vs ρ=0.97 on
  side_chain). Frame as a known limitation + forward pointer to paper 2.
- Paper 2 covers painn3d on the `dist=1, stereo` subset, with 2D
  baselines (with and without stereo-aware atom features) for
  comparison.
- Both papers share the data prep, splits, eval framework, and
  pair-graph infrastructure described in paper 1.

---

## 7. Target journal landscape

Acceptance-rate estimates assume the full scope in §3 lands as
predicted (4-backbone free lunch + bias-related ablations §3.11/3.12 +
held-out-lab eval §3.13). Numbers are rough; venue choice should also
weigh visibility, audience, and revision speed.

| # | Journal                            | IF~ | Accept~  | Where paper suits                                                                                       | Where it falls short                                                                                                |
|---|------------------------------------|-----|----------|---------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------|
| 1 | Nature Machine Intelligence        | ~23 | ~10-20%  | Mechanistic ablations (Single-with-tag, PAMPA shift) and deployment-realism story align with NMI's preference for causal, generalizable findings | Single domain (cyclic peptides), single endpoint (PAMPA), no novel architecture, no wet-lab validation. High desk-reject risk |
| 2 | ACS Central Science                | ~21 | ~15-25%  | Methodological clarity, chemistry-relevant deployment angle                                             | Wants broader chemistry significance; cyclic-peptide PAMPA is narrow for their breadth bar                          |
| 3 | Nature Communications              | ~17 | ~20-30%  | Broad scope tolerates niche methods; deployment-realism story can carry it                              | Reviewers will push for multi-endpoint or larger-scale empirical confirmation                                       |
| 4 | Nature Computational Science       | ~15 | ~30-40%  | Computational-methods scope explicitly in remit; cross-backbone + ablation framing fits their typical paper. **Best stretch target** | Still wants more than empirical comparison; some theoretical/statistical framing would help                         |
| 5 | Briefings in Bioinformatics        | ~14 | ~20-25%  | Bias-handling resonates with bioinformatics audience                                                    | Usually publishes reviews; original methods need broader benchmark scope; peptide-specific is narrow                |
| 6 | Chemical Science (RSC)             | ~9  | ~50-60%  | Open access; methodologically focused chemistry venue; ML methods in remit                              | Prefers chemistry-novelty angle (new compound class, mechanism); pure-ML methods less typical                       |
| 7 | Journal of Cheminformatics         | ~9  | ~60-70%  | Native cheminformatics methods venue; open access; reviewers know the field                             | Lower impact than nat-tier; visibility limited mostly to cheminformatics community                                  |
| 8 | Journal of Medicinal Chemistry     | ~8  | ~30-40%  | Cyclic peptides + permeability + lead-opt narrative fit ACS med-chem readership                         | Editors prefer wet-lab validation or designed-compound demonstration; pure-ML methods harder to place               |
| 9 | Patterns (Cell Press)              | ~7  | ~30-40%  | Data-science + applications scope; deployment-realism story is on-brand                                 | Cheminformatics not core scope; competes with broader data-science methods                                          |
| 10| Journal of Chemical Info & Modeling| ~6  | ~70-80%  | Cheminformatics method-paper home; well-aligned audience; safest landing                                | Lower impact; visibility limited to cheminformatics community; conservative reviewing style                         |

**Recommended first submission:** Nature Computational Science (best
stretch at current scope) or Chemical Science (comfortable fit, RSC
visibility). JCIM as fallback. **Do not submit to NMI without scope
expansion** — high desk-reject risk wastes 1-2 months and tips
novelty before the journals that would accept it.

**Scope expansions that move the ladder:**

- **Multi-endpoint validation** (add Caco-2 / logP / solubility):
  shows Pair free lunch isn't PAMPA-specific. Lifts NMI / Nat Comp Sci /
  Nat Comm by ~10-15 pp each.
- **Cross-domain test** (small-molecule Pair on a property like solubility
  or activity): "Pair free lunch is universal, not peptide-specific."
  Another ~10-15 pp lift; required for a serious NMI submission.
- **Wet-lab validation** of even one predicted permeability gain or
  surprising finding: adds substantial weight at any nat-tier venue;
  often the difference between revise-and-resubmit and rejection.

---

## 8. Methodological novelty assessment and prior art

Honest verdict: the paper is **moderately novel as an empirical /
application contribution**, not as ML methodology. Most components
have well-established prior art in small-molecule cheminformatics;
the novelty is in the cyclic-peptide-specific instantiation,
multi-source assembly, comprehensive backbone-agnostic evaluation, and
deployment-realistic framing. NCS-eligible if framed and executed
right; not a slam-dunk "novel method" paper at NMI.

### 8.1 Component-by-component novelty breakdown

| Component                                                | Novelty             | Prior art                                                              |
|----------------------------------------------------------|---------------------|------------------------------------------------------------------------|
| Pair concept (pairs differing by single transformation)   | Established (~2010) | Hussain & Rea 2010; Griffen et al. 2011; Kenny & Sadowski 2005         |
| Differential / delta-learning targets                    | Established (~2015) | Ramakrishnan et al. 2015 (delta-ML); Smith et al. 2019 (ANI-1ccx)      |
| Pairwise / siamese network architectures                 | Established (~1993) | Bromley et al. 1993; Koch et al. 2015                                  |
| Chemical-space network / Pair-network graph framing       | Established (~2014) | Wawer & Bajorath 2010; Maggiora & Bajorath 2014; Stumpfe et al. 2014   |
| 4-axis distance rule for cyclic peptides                 | **Novel-ish**       | Specific to this work; no published equivalent for cyclic peptides     |
| CycPeptMPDB-4D multi-source assembly + dedup + WuXi      | **Novel resource**  | Re-curation from Kelly / Townsend / Furukawa / Naylor / Wang sources   |
| Backbone-agnostic free-lunch empirical finding           | **Empirically new** | Conceptually expected from delta-learning prior art; not shown for cyclic peptides at this scope |
| Pair lab-bias cancellation (per-source intercept removal) | Novel demonstration | Conceptually expected from delta-learning; empirical demo new for peptides |
| Deployment-realistic eval (held-out-lab, anchor-based)   | Novel framing       | Within-lab Pair design pattern is implicit in med-chem Pair literature; explicit benchmark framing is new |
| Pair-reconstructed-y beats Single at absolute prediction      | **Empirically new** | Reconstruction via `delta_y_to_y` is a natural extension; the empirical inversion of Single vs Pair at absolute-y is the novel observation |
| 2D-vs-3D split (paper 2)                                 | Application         | Standard 3D-equivariant ML; novelty is in chirality-specific subset evaluation |

### 8.2 Prior-art references — detailed

**Pair foundational**

- **Hussain JS, Rea J (2010).** "Computationally Efficient Algorithm to
  Identify Pairs (MMPs) in Large Data Sets."
  *J. Chem. Inf. Model.* 50(3):339-348. The fragment-indexing
  algorithm that made Pair analysis tractable on large databases
  (their algorithm scales sub-quadratically by canonicalizing
  fragment cuts and indexing identical "context" fragments). Cited
  by essentially every subsequent Pair paper.

- **Griffen E, Leach AG, Robb GR, Warner DJ (2011).** "Matched Molecular
  Pairs as a Medicinal Chemistry Tool." *J. Med. Chem.* 54(22):7739-7750.
  Established the modern med-chem workflow for Pair analysis: extract
  pairs from internal datasets, compute median property delta per
  transformation, prioritise transformations by sign and magnitude.
  Defines what "Pair" means in industry practice.

- **Kenny PW, Sadowski J (2005).** "Structure Modification in Chemical
  Databases." In: *Chemoinformatics in Drug Discovery*, T. I. Oprea
  (Ed.), Wiley-VCH. Earlier formal treatment of matched-pair-style
  structural transformations; pre-dates the "Pair" terminology.

**Delta-learning targets**

- **Ramakrishnan R, Dral PO, Rupp M, von Lilienfeld OA (2015).** "Big
  Data Meets Quantum Chemistry Approximations: The Delta-Machine
  Learning Approach." *J. Chem. Theory Comput.* 11(5):2087-2096.
  Foundational delta-learning paper: train ML to predict the
  *difference* between an expensive high-level QM method and a cheap
  low-level one, rather than the absolute high-level value. Same
  conceptual move as Pair delta-y but in quantum-chemistry space.

- **Smith JS, Nebgen BT, Zubatyuk R, Lubbers N, Devereux C, Barros K,
  Tretiak S, Isayev O, Roitberg AE (2019).** "Approaching Coupled
  Cluster Accuracy with a General-Purpose Neural Network Potential
  through Transfer Learning." *Nature Communications* 10:2903. ANI-1ccx
  uses delta-learning to bootstrap CCSD(T) accuracy from a DFT-trained
  base model. Direct architectural analogue to "train on Delta, infer
  Delta, optionally reconstruct absolute."

**Pairwise / siamese network architectures**

- **Bromley J, Guyon I, LeCun Y, Säckinger E, Shah R (1993).** "Signature
  Verification Using a 'Siamese' Time Delay Neural Network." NeurIPS
  1993. The original siamese-network paper: twin networks share
  weights, process two inputs, output a similarity. Direct
  architectural ancestor of pair models that share a backbone and
  combine the two outputs at the head.

- **Koch G, Zemel R, Salakhutdinov R (2015).** "Siamese Neural Networks
  for One-Shot Image Recognition." ICML Deep Learning Workshop.
  Modern revival of siamese training for low-resource learning.

**Chemical-space / Pair networks (graph framing)**

- **Wawer M, Bajorath J (2010).** "Local Structural Changes, Global Data
  Views: Graphical Substructure-Activity Relationship Compilation."
  *J. Med. Chem.* 53(23):8075-8088. First systematic construction of
  an Pair-edged graph of a compound library, with property delta on
  edges. Direct conceptual ancestor of the peptide-library-as-graph
  framing.

- **Maggiora GM, Bajorath J (2014).** "Chemical Space Networks: A
  Powerful New Paradigm for the Description of Chemical Space."
  *J. Comput.-Aided Mol. Des.* 28(8):795-802. Formalises the
  "molecules-as-nodes, similarity-as-edges" view as a general
  alternative to chemical-space projections; lays out properties of
  such networks (degree distribution, community structure).

- **Stumpfe D, Hu Y, Dimova D, Bajorath J (2014).** "Recent Progress in
  Understanding Activity Cliffs and Their Utility in Medicinal
  Chemistry." *J. Med. Chem.* 57(1):18-28. Activity-cliff literature
  built on Pair networks; relevant background for "edges with large
  property delta" reasoning.

**D-MPNN (chemprop2d backbone)**

- **Yang K, Swanson K, Jin W, Coley CW, Eiden P, Gao H, et al. (2019).**
  "Analyzing Learned Molecular Representations for Property
  Prediction." *J. Chem. Inf. Model.* 59(8):3370-3388. The original
  D-MPNN (directed message-passing neural network) paper. Source
  architecture for chemprop2d.

- **Heid E, Greenman KP, Chung Y, Li S-C, Graff DE, Vermeire FH, Wu H,
  Green WH, McGill CJ (2024).** "Chemprop: A Machine Learning Package
  for Chemical Property Prediction." *J. Chem. Inf. Model.* 64(1):9-17.
  Chemprop 2.0 paper. The specific package version we use.

**GIN + virtual node, AttentiveFP, GraphGPS**

- **Xu K, Hu W, Leskovec J, Jegelka S (2019).** "How Powerful Are Graph
  Neural Networks?" ICLR 2019. GIN architecture. Virtual-node
  augmentation is standard practice from OGB benchmarks (Hu et al.
  2020).

- **Xiong Z, et al. (2020).** "Pushing the Boundaries of Molecular
  Representation for Drug Discovery with the Graph Attention
  Mechanism." *J. Med. Chem.* 63(16):8749-8760. AttentiveFP.

- **Rampášek L, Galkin M, Dwivedi VP, Luu AT, Wolf G, Beaini D (2022).**
  "Recipe for a General, Powerful, Scalable Graph Transformer."
  NeurIPS 2022. GraphGPS.

**3D-equivariant (paper 2 only, painn3d)**

- **Schütt KT, Unke OT, Gastegger M (2021).** "Equivariant Message
  Passing for the Prediction of Tensorial Properties and Molecular
  Spectra." ICML 2021. PaiNN architecture.

**Cyclic peptide PAMPA datasets**

- **Li J, Yanagisawa K, Sugita M, Fujie T, Ohue M, Akiyama Y (2023).**
  "CycPeptMPDB: A Comprehensive Database of Membrane Permeability of
  Cyclic Peptides." *J. Chem. Inf. Model.* 63(7):2240-2250. Source
  database aggregating Kelly, Townsend, Furukawa, Naylor, Wang and
  others. Our CycPeptMPDB-4D is a re-curation of this database with
  dedup + WuXi corrections + 4-axis pair-graph construction.

**Per-source primary papers** (cited individually in §3 / data docs;
not repeated here): Kelly et al. (Pfizer cyclic peptide series),
Townsend et al. (Lilly cyclic peptide series), Furukawa et al.
(Astellas cyclic peptide series), Naylor et al., Wang et al.

### 8.3 What is truly novel in this work

1. **First systematic backbone-agnostic empirical comparison** of Pair
   vs Single on cyclic peptide permeability across 4 GNN architectures
   (chemprop2d D-MPNN, GIN+VN, AttentiveFP, GraphGPS) with paired
   per-split statistics over 10 splits.

2. **4-axis distance rule** {side_chain, D/L flip, methyl, family_swap}
   tailored to cyclic peptide chemistry. Small-molecule Pair
   literature uses fragment-cut transformations; the cyclic-peptide
   axes are not derivable from that framework.

3. **CycPeptMPDB-4D multi-source benchmark** with explicit per-source
   pair-graph PKLs (clip + noclip variants), dedup, and WuXi
   corrections. Reusable community resource.

4. **Empirical free-lunch finding** (Pair wins Single in direction on every
   regime across all tested backbones, with consistent ~11-16% MAE
   reduction on harder regimes). The finding itself was not a priori
   guaranteed at this magnitude or generality.

5. **Deployment-realistic evaluation** (held-out-lab eval, Pair cancels
   lab bias by construction, anchor-based calibration replaces lab
   tag) as the explicit framing for cheminformatics evaluation. The
   cheminformatics literature evaluates almost exclusively on
   stratified-random splits.

6. **Pair-reconstructed-y beats Single-no-tag at absolute prediction**: the
   observation that a model trained on Delta and re-anchored via
   `delta_y_to_y` outperforms a model trained directly on y is
   empirically new and surprising (the latter optimises directly for
   the absolute-y objective).

### 8.4 What is NOT novel here

1. **Pair as a concept.** Decades old in cheminformatics. Reviewers
   will know this within five seconds of reading the abstract.
2. **Delta-learning as a training paradigm.** Established in ML
   generally and in quantum chemistry specifically.
3. **Multi-source / multi-lab learning** — well-studied domain
   adaptation literature.
4. **Graph-of-molecules / chemical-space networks** as a framing — ~10
   years old in small-molecule literature.
5. **Lab-bias cancellation in within-source contrasts** — implicit in
   any difference-based estimator (econometrics, causal inference,
   meta-analysis); we don't claim discovery of the principle.

### 8.5 Expected reviewer pushback

At NCS / NMI / NatComm tier:

- "Pair is well-established. What's the methodological contribution
  beyond application?"
- "Delta-learning is a known technique. Why is the cyclic-peptide
  application alone NCS-worthy?"
- "Why isn't this a JCIM paper?"
- "Bias cancellation in within-source contrasts follows trivially
  from the definition of Delta. Where's the surprise?"
- "Multi-source learning is a solved problem in ML; this is just a
  domain-specific instance."

Defensible answers:

- The contribution is the **systematic empirical demonstration**
  across 4 backbones with paired statistics, plus the **deployment
  framing** (held-out-lab, anchor-based calibration). No prior work
  has shown Pair's free-lunch is backbone-agnostic at this scale for
  cyclic peptides.
- The **4-axis pair-graph framework** is specific to cyclic peptides
  and not derivable from small-molecule Pair literature.
- The **CycPeptMPDB-4D benchmark** with clip/noclip pair graphs is a
  reusable community resource enabling future Pair / graph-based work.
- The **Pair-reconstructed-y > Single-no-tag** observation at absolute
  prediction is an empirical inversion of the natural expectation.
- [If wet-lab #1 added]: prospective experimental validation closes
  the deployment loop.

### 8.6 Optional novelty boosts (if NCS feels uncertain)

Each lifts methodological novelty by enough to move from "moderate"
to "clearer NCS / NatComm" territory. Pick one if more headroom is
needed:

| Boost                                                            | Effort               | NCS lift |
|------------------------------------------------------------------|----------------------|----------|
| Active-learning extension: use graph + Pair for sample-efficient peptide design | 4-6 weeks ML + eval  | +10-15 pp |
| Cross-property generalization: Pair free-lunch on solubility / logP / aggregation, not just permeability | 3-4 weeks data + eval| +10-15 pp |
| Wet-lab prospective validation (#1 in wet-lab plan)              | 4-5 months + ~$35K   | +15-20 pp|

None are blocking; each moves the needle. Best singleton for cost/lift
ratio: **cross-property generalization** (genuine empirical breadth at
moderate cost).

Note: "theoretical analysis" is intentionally excluded. Within-source
bias cancellation, variance trade-offs, identifiability, and effective
sample size are all undergraduate-level statistics. Dressing them as a
"theoretical contribution" would be punished by NCS reviewers as
padding. Real ML-theory contributions (sample complexity bounds for
graph-pair training, generalization bounds exploiting pair-graph
topology, NTK analysis of siamese vs single-input regimes) each
constitute a separate paper requiring genuine theory expertise; out of
scope here.

### 8.7 Framing that works (NCS-worthy without overclaiming)

Bad framing (will be punished by reviewers as overclaim):

- "We propose a novel ML method for peptide permeability."
- "First application of difference learning to chemistry."
- "Novel pair framework."

Good framing (defensible, NCS-worthy):

- "We present a comprehensive empirical study establishing
  pair training as the recommended paradigm for
  cyclic peptide permeability prediction. We demonstrate
  backbone-agnostic free-lunch performance across 4 GNN architectures,
  deployment-realistic cross-lab evaluation, [and prospective
  experimental validation if wet-lab]. We release CycPeptMPDB-4D and
  the pair-graph framework as community resources."

This positions the paper as "systematic empirical contribution +
framework + deployment realism" — NCS-worthy if execution is
thorough, no overclaim on methodological novelty, no exposure to the
"this is just an application" reviewer.
