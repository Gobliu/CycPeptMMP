# Source-Aware Training and Evaluation for 4D.csv

Session date: 2026-04-24. How the source structure of `data/CycPeptMPDB-4D.csv` constrains what objective is trainable and what claims are evaluable. Sibling to `ranking-aware-loss.md` and `filter-aligned-objective.md`.

---

## 1. The actual data structure

Per-source counts and PAMPA statistics from the 4D subset:

| Source        |    n |     % | PAMPA mean | PAMPA std | PAMPA range   |
| ------------- | ---: | ----: | ---------: | --------: | ------------- |
| 2020_Townsend | 2960 | 57.4% |      -5.97 |      1.19 | [-10.0, -4.0] |
| 2021_Kelly    | 1396 | 27.1% |      -5.92 |      0.69 | [-9.0, -4.6]  |
| 2016_Furukawa |  688 | 13.3% |      -6.11 |      1.09 | [-10.0, -4.8] |
| 2015_Wang     |   62 |  1.2% |      -7.14 |      1.35 | [-10.0, -5.4] |
| 2018_Naylor   |   54 |  1.0% |      -5.71 |      0.81 | [-7.9, -4.9]  |

**Peptides shared across sources: 2** (out of 5140 structurally-unique peptides across 5160 rows).

Three structural facts drop out:

- **Townsend dominates.** 57% of data from one paper. Any model trained on 4D.csv primarily fits Townsend chemistry.
- **The dataset is effectively three big + two small sources.** Kelly and Furukawa are meaningful secondaries. Wang and Naylor are < 1.3% each — noise-level by count, but potentially diversity-valuable.
- **Cross-source calibration is unavailable.** Two shared peptides cannot identify five source offsets.

---

## 2. What `papers/my_paper.pdf` Table 1 does and doesn't transfer

The paper's variability numbers (Liu et al. 2025, *J Cheminformatics*, Table 1):

| Variability type     |         Value |    n | Source of estimate                           |
| -------------------- | ------------: | ---: | -------------------------------------------- |
| Intra-record (PAMPA) | 0.098 +/- 0.107 |  688 | Furukawa peptides — **in 4D.csv**            |
| Intra-report (PAMPA) | 0.206 +/- 0.191 |   21 | Furukawa 2016 — **in 4D.csv**                |
| Inter-report (PAMPA) | 0.867 +/- 0.631 |   19 | Full CycPeptMPDB — **not in 4D.csv overlap** |

Consequence:

- **Intra-record and intra-report bounds transfer** — they're physical properties of the PAMPA assay measured on peptides that live in 4D.csv.
- **Inter-report bias in 4D.csv is assumed, not measured.** Same assays and labs as the full DB makes the 0.867 a reasonable prior, but the magnitude is extrapolated. Arguments that lean on this number should say so.

---

## 3. Per-source offset is dead for this dataset

The approach `y_hat = f(x) + b_source` (or its affine variant `y_hat = a_source * f(x) + b_source`) needs cross-source overlap peptides to identify each `b_source` separately from chemistry signal. With 2 overlap peptides across 5 sources, any learned offset is absorbed into `f(x)` as chemistry effect; the optimization is degenerate.

This is true regardless of the bias's functional form — identifiability fails at the root. Per-source offset was a live option on the full CycPeptMPDB (47 sources, 68 overlap peptides); it is not one here.

---

## 4. What this leaves: ranking-within-source, and its honest trade-off

Ranking within-source sidesteps identifiability by construction — within-source ordering is invariant to any monotone source-specific transformation. What the trade-off looks like in 4D.csv specifically:

- ~70% of within-source pair budget is within Townsend.
- ~18% within Kelly.
- ~4% within Furukawa.
- < 0.1% within Wang or Naylor — effectively not contributing to the ranking gradient.

So "ranking-within-source" is closer to *"jointly training a Townsend ranker + a Kelly ranker + a smaller Furukawa ranker on a shared backbone."* It trains analog SAR within each cluster cleanly. It does **not** get cross-source (likely cross-scaffold) gradient — cross-scaffold generalization must come from the backbone's inductive bias and from the two small sources that contribute almost nothing to the pairwise loss.

---

## 5. Using Wang and Naylor in training

These two sources are ~116 peptides total, probably diversity-valuable (different scaffolds, different chemistry) but at 2.2% of data their natural gradient share is small. Two things to avoid:

- **Upweighting.** Amplifies unknown source-specific bias alongside chemistry signal — no way to separate the two here.
- **Excluding.** Drops the diversity that motivates keeping them.

The middle path: **balanced batch sampling** — guarantee each mini-batch includes at least 1–2 Wang/Naylor peptides so their gradient stays visible at SGD-step level. Same mechanism as preventing small classes from disappearing in stochastic noise; not the same as class reweighting (which changes the loss landscape).

---

## 6. Evaluation — per-source reporting is the baseline

The aggregate test metric is dominated by Townsend. A model that does well on Townsend and poorly on Wang/Naylor looks fine in aggregate. Always split by source.

For small sources, prefer **ranking-robust metrics over magnitude metrics**:

- **Spearman rho within each source.** Invariant to additive source bias. If Wang reads systematically low, MAE penalizes the model for something it couldn't infer; rho doesn't care.
- **AUPRC within each source** only if the positive rate at tau is reasonable — at n=62 with a skewed PAMPA distribution this may be noisy.
- **Avoid Precision@K on n < 100 sources.** P@5 from 54 peptides is noise.

**Bootstrap CIs on every small-source metric.** At n=62 with sigma~1, MAE CI is roughly +/-0.13 — comparable to between-model differences. Conclusions below that bar aren't conclusions.

---

## 7. Leave-one-source-out (LOSO) as the generalization test

With 5 sources and no cross-source overlap, random split and scaffold split both leak source identity into training. LOSO holds an entire source out. Not all 5 folds are useful, though — training-data loss confounds the generalization signal when the held-out source is large.

| Fold          | Train size | Test size | Useful?                                                              |
| ------------- | ---------: | --------: | -------------------------------------------------------------------- |
| LOSO-Furukawa |       4472 |       688 | **Primary** — largest clean LOSO, calibrated noise floor             |
| LOSO-Wang     |       5098 |        62 | Diversity probe — small N, no calibrated floor                       |
| LOSO-Naylor   |       5106 |        54 | Diversity probe — small N, no calibrated floor                       |
| LOSO-Townsend |       2200 |      2960 | No — loses 57% training; test set larger than remaining training set |
| LOSO-Kelly    |       3764 |      1396 | No — loses 27% training; same concern at smaller scale               |

### LOSO-Furukawa as the primary generalization test

Three reasons it is the most scientifically defensible fold:

- **Test set is large enough for tight CIs** on Spearman rho and MAE (n=688).
- **Noise floor is calibrated.** `papers/my_paper.pdf` Table 1 reports PAMPA intra-report variability of 0.206 +/- 0.191 on Furukawa specifically. LOSO-Furukawa MAE has an interpretable scale against that floor: ~0.25 means "at the measurement limit"; 0.4+ means "real headroom"; 0.6+ means "not generalizing."
- **Training-data loss is modest (13%)** — not enough to confound data-starvation with generalization failure.

### LOSO-Wang and LOSO-Naylor as diversity probes

Role is supporting evidence, not primary claim. Report with bootstrap CIs; expect wide intervals. Use within-source Spearman rho as the headline metric per §6 — invariant to (additive) assay bias that couldn't have been calibrated for. Do not treat MAE on these folds as interpretable in isolation: no known intra-report floor, and n is too small for stable estimates.

### Why LOSO-Townsend and LOSO-Kelly are excluded

Not because the question is uninteresting, but because the interpretation is muddled. If a model trained on 2200 peptides does poorly on 2960 held-out Townsend peptides, you cannot separate:

- "the model doesn't generalize to Townsend's chemistry" (scientifically interesting), from
- "2200 peptides isn't enough to train this model at all" (uninteresting).

A reviewer will ask this; pre-empt by excluding these folds from reported LOSO results.

### Implementation notes

- Inside each LOSO fold, carve ~10% of the non-held-out sources as a validation set for early stopping. Never touch the held-out source for model selection.
- Run multiple seeds per fold for CI on across-model comparisons.
- LOSO replaces scaffold-split as the rigorous generalization bar for 4D.csv. Scaffold split within this dataset is essentially "scaffold split within Townsend" given the mass-weighting; the stronger test is scaffold-plus-source change together, which LOSO-Furukawa delivers directly.

---

## 8. Paper-structure implications — main vs SI

**Main paper:**

- LOSO-Furukawa headline result: within-source Spearman rho and MAE (plotted against the 0.206 intra-report floor), for whatever models are being compared.
- Random-split per-source test results, for continuity with prior work and the paper's own baseline.
- Table showing train/test sizes for all 5 possible LOSO folds, with a one-line note explaining why LOSO-Townsend and LOSO-Kelly are not reported — pre-empt the reviewer.
- One sentence pointing to SI: *"Additional LOSO probes on the smaller, more chemically diverse sources (Wang 2015, Naylor 2018) are reported in SI."*

**Supplementary:**

- LOSO-Wang and LOSO-Naylor full results with bootstrap CIs.
- Detailed rationale for excluding Townsend and Kelly from LOSO (data-starvation / test-larger-than-training argument).
- Per-source source-structure table (§1 of this doc) and supporting diagnostic plots.
- Full per-seed / per-fold metric tables.

### What NOT to bury

If LOSO-Wang or LOSO-Naylor results diverge from LOSO-Furukawa, that divergence belongs in the main paper discussion, not only in SI. The honest version of a narrower outcome — *"generalizes within PAMPA-like assays but not to more diverse scaffolds"* — is still defensible and paper-worthy. Decide the framing in advance of seeing the numbers; a result-agnostic commitment makes the claim credible regardless of which way the numbers land.

---

## 9. The irreducible caveat

With 2 overlap peptides you cannot separate *"generalizes to new chemistry"* from *"handles a new assay protocol"* when evaluating on held-out Wang or Naylor. Ranking metrics reduce the assay-bias term (invariant to monotone transforms) but don't eliminate it (a sufficiently nonlinear source transform could permute ranks).

Honest claim formulation: **"model generalizes to the chemistry of source X in the ordering sense"**, not "model predicts PAMPA on source X." The first is defensible from this data; the second requires calibration data we don't have.

---

## 10. Open diagnostics

Cheap to run; would firm up the analysis before any loss change:

- **The 2 overlap peptides.** Too few for calibration, but reading the PAMPA difference across sources for those two tells us whether cross-source bias is directionally visible in 4D.csv specifically. If small, the 0.867 prior from the full DB may overstate bias here.
- **Scaffold diversity per source.** If Townsend is one large scaffold family, the "source = scaffold" framing holds and Townsend's 2960 peptides are narrow-chemistry. If Townsend is diverse, within-Townsend training already exercises cross-scaffold gradient and the concern about losing cross-source gradient weakens. Per-source Murcko scaffold counts + pairwise Tanimoto distributions answer this.
- **Per-source PAMPA distribution shape.** KDE overlays per source. Additive bias shows as translation; multiplicative as scaling; physical differences as different shapes. Sanity-check which functional form the per-source-offset approach would even have targeted, had it been identifiable.

---

## 11. Relation to sibling design docs

- **`ranking-aware-loss.md`**: pairwise-margin infrastructure still applies. Under this doc's constraints, the pair-selection rule becomes `same_source(i, j)` — no cross-source pairs. Quartile-stratified sampling runs per-source (quartiles computed within each source's PAMPA distribution), not globally.
- **`filter-aligned-objective.md`**: the threshold-based panel (AUPRC at tau, P@K, Enrichment Factor) applies to the aggregate test set. For small sources, substitute within-source Spearman rho per §6. The filter framing and the source framing are orthogonal — both constraints apply simultaneously.

---

## 12. Open questions

- Is Townsend 2020 one scaffold family or many? Determines whether "source = scaffold" holds and therefore whether within-Townsend ranking already gives cross-scaffold training signal.
- Do 4D backbone embeddings separate Wang and Naylor peptides from the big-three manifold? If Wang/Naylor land inside the training manifold, generalization to them is plausible; if outside, LOSO performance is a cleaner OOD test but expected performance should be lower.
- For the *"does dynamics help?"* claim, LOSO-Furukawa is the most scientifically defensible test: calibrated noise floor, tight CIs, clean interpretation. A well-formed test is paper-worthy regardless of outcome direction — plan for both the "dynamics wins" and "dynamics ties" narratives in advance.
