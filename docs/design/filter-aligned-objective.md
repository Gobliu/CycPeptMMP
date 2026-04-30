# Filter-Aligned Objective for Permeability Prediction

Session date: 2026-04-24. Distils the practical framing: permeability is a gate, not an optimization target — loss and eval metric should both match that.

---

## 1. The framing

Drug design consumes permeability as a **filter**, not a property to maximize:

- A candidate needs permeability above a threshold tau (e.g., PAMPA > -5.5, chemist-validated in `ranking-aware-loss.md` §1). Beyond tau, "more permeable" adds no value — other properties (potency, selectivity, toxicity, solubility, metabolic stability) dominate the decision.
- A candidate clearly below tau is rejected regardless of how far below.
- The only region where prediction accuracy actually shapes decisions is **near tau**.

Consequences for the training objective:

- **Plain L1** wastes capacity distinguishing -8 from -7.5, both of which fail the filter. Deep-impermeable-tail MAE is noise.
- **Global pairwise ranking** (Track 1 of `ranking-aware-loss.md`) wastes gradient on pairs where both members are above tau or both below — ordering inside "all pass" or "all fail" doesn't affect any decision.

The existing ranking-aware-loss.md **eval panel** is already threshold-centric (AUPRC at tau, P@K in the permeable tail), but the proposed **loss** is globally ranked. Loss and panel should optimize the same decision; this is the bigger inconsistency than L1-vs-ranking.

---

## 2. Three loss families that match the filter

### A. BCE at threshold

Train `sigma(f(x))` on `1[y > tau]` directly.

- **Pros**: objective = decision. AUPRC at tau falls out naturally.
- **Cons**: throws away magnitude information near the boundary; can't triage borderline cases by "how close" to tau.

### B. Censored / saturated L1 (insensitive zone)

Regress inside a window around tau (e.g., [-6.5, -5.0]); zero loss outside once the prediction is on the correct side of the window.

- **Pros**: keeps calibration where decisions happen; stops spending capacity on deep tails.
- **Cons**: needs a defensible window; two knobs (lower + upper) instead of one.

### C. Threshold-straddling pairwise margin

Same hinge as Track 1, but restrict the pair set to `(i, j)` with `y_i > tau > y_j`:

```
L_rank = mean_{(i, j): y_i > τ > y_j} max(0, margin − (ŷ_i − ŷ_j))
```

- **Pros**: one-line change on the pair sampler; discards uninformative intra-side pairs; trains the decision boundary directly. Quartile-stratified sampling from `ranking-aware-loss.md` §3 still applies — Q1 and Q2 sit fully below tau = -5.5 and Q4 fully above (tau falls inside Q3), so most cross-quartile pairs straddle tau by construction.
- **Cons**: hard-codes tau; if the deployment threshold shifts (different membrane model, different project), retrain.

**Lean: (C).** Minimum-surgery path — reuses the pairwise infrastructure Track 1 already proposes, makes the loss consistent with the threshold panel, costs a handful of extra lines. (B) is tau-robust but two knobs. (A) is clean but throws away the near-threshold magnitude signal chemists use for triage.

---

## 3. Metric panel deltas vs `ranking-aware-loss.md` §1

Do not rewrite the panel wholesale; apply these deltas:

- **Demote**: Global Spearman rho (was Secondary). Global ordering is not the decision; small-K ranking near tau is, and it's already covered by P@5/10/20.
- **Add Secondary**: MAE restricted to `|y - tau| < 0.5`. Catches calibration precisely where chemists triage borderline cases, which neither AUPRC nor P@K captures directly.
- **Keep everything else** — the existing primary tier (AUPRC at -5.5, P@K, Enrichment Factor at top 5%) is already filter-aligned.

---

## 4. What this changes in `ranking-aware-loss.md`

Still right:

- Mean collapse under L1 is real (Var(y_hat)/Var(y) = 0.51, residual slope +0.50).
- Pairwise ranking is a good lever.
- Quartile-stratified batch sampling gives informative pairs.

Should change if this framing is adopted:

- Swap the pair filter from `y_i > y_j` to `y_i > tau > y_j` — option (C) above.
- Drop global Spearman rho from the primary panel.
- Reframe §1's conclusion: the failure mode is "loss and panel disagree on the decision," not "plain L1 collapses to the mean." Mean collapse is a symptom; the cause is objective/decision mismatch.

---

## 5. Open questions

- Is tau = -5.5 portable across membrane models (PAMPA vs Caco-2 vs MDCK), or CycPeptMPDB-4D-specific? If portable, option (C) is safe. If not, option (B) with a wider window hedges.
- Do chemists want calibrated probabilities near tau (triage) or hard decisions (filter only)? Different answer -> different loss choice — (A) for hard decisions, (B)/(C) for triage.
- **Asymmetric costs**: false positives (synthesize a predicted-permeable candidate that actually fails) are more expensive than false negatives (drop a good candidate) in early-stage discovery. Worth a weighted-BCE or asymmetric-hinge pass once a baseline filter-aligned loss is in place — not baked in now, because the asymmetry depends on project stage and should be set by the chemist.
- If the objective is fundamentally a filter, is regression even the right output head, or should the model emit `P(y > tau)` directly with a calibrated sigmoid?
