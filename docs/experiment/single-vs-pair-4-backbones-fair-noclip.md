# Single vs Pair, fair (same-universe) comparison across 4 backbones

The honest re-run of `single-vs-pair-4-backbones.md`. That doc paired Single
on **clip** data against Pair on **noclip** data ("established convention"),
which is a confound: Single and Pair trained on different peptide universes.
Here we put Single on **noclip** too — the identical training universe as
Pair — and re-ask whether the Pair (MMP) advantage survives.

Run date: 2026-06-02. Backbones: chemprop2d, graphgps, gin_vn, attentivefp
(painn3d not swept — needs the 3D trajectory cache, no comparison runs).

**Headline: the general "MMP beats SP" thesis does not survive.** Once Single
trains on the same noclip universe, Pair never wins the one-endpoint-unseen
regime (R2_test) for any backbone, and keeps a clear edge in the harder
regimes only for chemprop and graphgps. gin_vn washes to a tie; attentivefp
reverses — Single wins. Most of the published advantage was Single's clipping
handicap, not a Pair benefit.

---

## Setup

Three runs per backbone, all 10 stratified splits, `max_epochs=3000`:

| role          | run dir                          | training pool                    |
| ------------- | -------------------------------- | -------------------------------- |
| Single-noclip | `single_<bb>_noclip_ep3000`      | non-clipped peptides (NEW)       |
| Single-clip   | `sp_<bb>_clip_ep3000`            | all peptides incl. clipped       |
| Pair-noclip   | `mmp_<bb>_noclip_ep3000`         | non-clipped pairs                |

- **Eval universe is always the noclip pair graphs over the 5 sources**
  (`main_perf.py`), identical for every run — so all three are scored on the
  same held-out set. Per-cell sanity: `max|n_A - n_B| <= 1` everywhere (one
  boundary edge), i.e. the pairing is valid.
- Metrics from `src/performance_metrics.py`: MAE (lower better), Spearman and
  PR-AUC (higher better), `source=all`, `subset=all`. Only **held-out test**
  cells are reported (val is the early-stopping target, so mildly optimistic),
  matching the convention of the original 4-backbone doc.
- Paired two-sided t-test (`scipy.stats.ttest_rel`, df=9), one split = one
  pair. Stars: `***` p<0.001, `**` p<0.01, `*` p<0.05, `ns` p>=0.05.

Two comparisons:
- **[A] Pair - Single_noclip** — the fair test. MAE `-` = Pair wins; Spearman
  / PR-AUC `+` = Pair wins.
- **[B] Single_noclip - Single_clip** — the clipping confound. MAE `-` =
  noclip Single better; Spearman / PR-AUC `+` = noclip Single better.

---

## Verdict matrix — [A] Pair vs Single_noclip

Winner per (backbone, test cell), by MAE; Spearman and PR-AUC agree with the
MAE verdict in **every** cell.

```
┌─────────────┬──────────────────┬──────────────────┬──────────────────┐
│ backbone    │ R2_test          │ R3_test          │ y_test           │
│             │ (1 endpt unseen) │ (both unseen)    │ (peptide level)  │
├─────────────┼──────────────────┼──────────────────┼──────────────────┤
│ chemprop    │ tie              │ Pair  **         │ Pair  *          │
│ graphgps    │ SINGLE **        │ Pair  ***        │ Pair  ***        │
│ gin_vn      │ SINGLE **        │ tie              │ Pair  * (tiny)   │
│ attentivefp │ SINGLE ***       │ SINGLE **        │ SINGLE **        │
└─────────────┴──────────────────┴──────────────────┴──────────────────┘
```

- **R2_test**: Pair wins for nobody. Single beats it for 3 of 4 backbones;
  chemprop ties.
- **R3_test**: Pair keeps a real win only for chemprop + graphgps. gin_vn is a
  dead tie; attentivefp flips to Single.
- **y_test**: Pair wins chemprop/graphgps clearly, gin_vn barely
  (Δmae -0.004); attentivefp flips to Single.

### [A] full numbers

Delta-level R2_test:

| backbone    | MAE_S  | MAE_P  | ΔMAE    | p_MAE    |   | Sp_S   | Sp_P   | ΔSp     | p_Sp     |   | PR_S   | PR_P   | ΔPR     | p_PR     |
| ----------- | -----: | -----: | ------: | -------: | - | -----: | -----: | ------: | -------: | - | -----: | -----: | ------: | -------: |
| chemprop    | 0.1135 | 0.1132 | -0.0003 | 0.87 ns  |   | 0.8949 | 0.8941 | -0.0008 | 0.81 ns  |   | 0.8736 | 0.8775 | +0.0039 | 0.43 ns  |
| graphgps    | 0.1227 | 0.1346 | +0.0119 | 6.8e-3 \*\* | | 0.8831 | 0.8501 | -0.0330 | 1.1e-3 \*\* | | 0.8627 | 0.8418 | -0.0209 | 2.3e-2 \* |
| gin_vn      | 0.1265 | 0.1394 | +0.0129 | 7.4e-3 \*\* | | 0.8820 | 0.8513 | -0.0307 | 2.3e-3 \*\* | | 0.8568 | 0.8379 | -0.0190 | 1.9e-2 \* |
| attentivefp | 0.1269 | 0.1398 | +0.0129 | 3.4e-4 \*\*\* | | 0.8722 | 0.8384 | -0.0338 | 4.0e-5 \*\*\* | | 0.8524 | 0.8300 | -0.0223 | 9.1e-4 \*\*\* |

Delta-level R3_test:

| backbone    | MAE_S  | MAE_P  | ΔMAE    | p_MAE    |   | Sp_S   | Sp_P   | ΔSp     | p_Sp     |   | PR_S   | PR_P   | ΔPR     | p_PR     |
| ----------- | -----: | -----: | ------: | -------: | - | -----: | -----: | ------: | -------: | - | -----: | -----: | ------: | -------: |
| chemprop    | 0.1631 | 0.1546 | -0.0086 | 2.9e-3 \*\* | | 0.7846 | 0.7983 | +0.0137 | 3.9e-2 \* | | 0.7784 | 0.7971 | +0.0187 | 1.4e-2 \* |
| graphgps    | 0.1740 | 0.1636 | -0.0105 | 8.1e-4 \*\*\* | | 0.7575 | 0.7765 | +0.0191 | 1.3e-3 \*\* | | 0.7582 | 0.7773 | +0.0191 | 5.7e-3 \*\* |
| gin_vn      | 0.1747 | 0.1727 | -0.0020 | 0.35 ns  |   | 0.7701 | 0.7653 | -0.0047 | 0.32 ns  |   | 0.7682 | 0.7624 | -0.0058 | 0.16 ns  |
| attentivefp | 0.1816 | 0.1912 | +0.0096 | 7.9e-3 \*\* | | 0.7353 | 0.7053 | -0.0300 | 5.0e-3 \*\* | | 0.7485 | 0.7278 | -0.0208 | 2.5e-2 \* |

y-level test:

| backbone    | MAE_S  | MAE_P  | ΔMAE    | p_MAE    |   | Sp_S   | Sp_P   | ΔSp     | p_Sp     |   | PR_S   | PR_P   | ΔPR     | p_PR     |
| ----------- | -----: | -----: | ------: | -------: | - | -----: | -----: | ------: | -------: | - | -----: | -----: | ------: | -------: |
| chemprop    | 0.1216 | 0.1169 | -0.0047 | 1.3e-2 \* | | 0.8223 | 0.8339 | +0.0116 | 2.9e-2 \* | | 0.9510 | 0.9548 | +0.0037 | 0.19 ns  |
| graphgps    | 0.1302 | 0.1218 | -0.0084 | 2.5e-5 \*\*\* | | 0.8030 | 0.8240 | +0.0210 | 1.6e-4 \*\*\* | | 0.9447 | 0.9540 | +0.0093 | 2.7e-3 \*\* |
| gin_vn      | 0.1302 | 0.1264 | -0.0038 | 2.8e-2 \* | | 0.8110 | 0.8188 | +0.0078 | 3.8e-2 \* | | 0.9470 | 0.9528 | +0.0058 | 1.3e-2 \* |
| attentivefp | 0.1351 | 0.1434 | +0.0083 | 4.7e-4 \*\*\* | | 0.7838 | 0.7575 | -0.0263 | 4.2e-3 \*\* | | 0.9413 | 0.9335 | -0.0078 | 8.0e-2 ns |

(`S` = Single_noclip, `P` = Pair_noclip.)

---

## [B] The clipping confound — Single_noclip vs Single_clip

Going clip -> noclip (dropping the ~292 censored `|PAMPA_norm|==1` peptides
from Single's training pool) improves Single on **every test cell, every
metric, every backbone** — almost all p<0.001. ΔMAE (noclip - clip), negative
= noclip better:

```
┌─────────────┬──────────┬──────────┬──────────┐
│ ΔMAE        │ R2_test  │ R3_test  │ y_test   │
│ (ncl-clip)  │          │          │          │
├─────────────┼──────────┼──────────┼──────────┤
│ chemprop    │ -0.0160  │ -0.0248  │ -0.0202  │
│ graphgps    │ -0.0194  │ -0.0210  │ -0.0217  │
│ gin_vn      │ -0.0106  │ -0.0138  │ -0.0126  │
│ attentivefp │ -0.0168  │ -0.0198  │ -0.0175  │
└─────────────┴──────────┴──────────┴──────────┘
all cells *** (p<0.001) except a few ** ; Spearman and PR-AUC all positive,
same significance pattern.
```

Mechanism (corrects the clipping doc §2/§5, which claimed censoring barely
affects Single): the censored `y = -1` targets pin many distinct
low-permeability peptides at the exact floor, so Single both trains and
early-stops (its val MAE includes those peptides) partly toward "predict the
floor", which trades off against accuracy on the non-clipped peptides we
test. The effect is universal across backbones, not a chemprop quirk.

---

## Decomposition — where the published advantage went

The old `single_clip` vs `pair_noclip` gap splits exactly:

```
(Pair - Single_clip)  =  (Pair - Single_noclip)  +  (Single_noclip - Single_clip)
   published gap       =        [A] real edge      +        [B] clip handicap
```

At R3_test MAE (the regime where Pair looked strongest):

```
┌─────────────┬───────────┬───────────┬───────────────┬─────────────────────┐
│ backbone    │ [A] real  │ [B] clip  │ published gap │ confound share of   │
│             │ Pair edge │ handicap  │ (Pair-clip)   │ the published gap   │
├─────────────┼───────────┼───────────┼───────────────┼─────────────────────┤
│ chemprop    │  -0.0086  │  -0.0248  │   -0.0334     │   ~74%              │
│ graphgps    │  -0.0105  │  -0.0210  │   -0.0315     │   ~67%              │
│ gin_vn      │  -0.0020  │  -0.0138  │   -0.0158     │   ~87%              │
│ attentivefp │  +0.0096  │  -0.0198  │   -0.0102     │   >100% (reverses)  │
└─────────────┴───────────┴───────────┴───────────────┴─────────────────────┘
```

For attentivefp the published "Pair wins R3" was entirely the confound and
then some: once fair, Single wins.

---

## What this means for the thesis

- **No general free lunch.** The Pair advantage is **backbone-dependent**
  (chemprop/graphgps modest yes; gin_vn marginal; attentivefp net-negative)
  and **regime-dependent** (only both-endpoints-unseen R3 and the y level;
  never the one-endpoint-unseen R2).
- The strongest honest claim: *for the 2D message-passing backbones chemprop
  and graphgps, pair training gives a modest, significant edge in the hardest
  extrapolation regime (both endpoints unseen) and at the peptide level — but
  this does not generalize across backbones and reverses for attentivefp.*
- **New robust counter-finding:** in the one-endpoint-unseen regime
  (R2_test), Single ties-or-beats Pair on every backbone.
- The clipping confound ([B]) is itself a clean methodological result: any
  Single-vs-Pair comparison must put both modes on the same clip state.

---

## Caveats

- **CV folds are not independent** (shared peptide pool across the 10 splits),
  so paired t-test p-values are optimistically small (Nadeau & Bengio 2003).
  The `***` cells survive any reasonable correction; `*` cells are suggestive.
- **n=10** is small; a couple of outlier splits can swing a `*`-level p.
- The level scored slightly favors each mode's native task (Pair native at Δ,
  Single native at y), so the y-level Pair wins are the more conservative ones
  and the y-level Single wins (attentivefp) the more striking.
- chemprop's [A] R2/R3/y numbers here are the same paired runs as the prior
  chemprop-only analysis; reproduced in this uniform pass.

---

## Reproduce

```
conda activate mmp-unified
# per backbone: single_<bb>_noclip_ep3000 / sp_<bb>_clip_ep3000 / mmp_<bb>_noclip_ep3000
# merge perf_metrics.csv on (split,level,regime,group,source,subset),
# paired ttest_rel over the 10 splits at source=all, subset=all, test cells.
```

Single-noclip sweeps:
`scripts/train_single_chemprop_noclip_ep3000_all_splits.sh` (chemprop),
`scripts/train_single_graphgps_ginvn_attentivefp_noclip_ep3000_all_splits.sh`
(the other three).

## Cross-references

- `docs/experiment/single-vs-pair-4-backbones.md` — the confounded original
  (Single-clip vs Pair-noclip) this doc corrects.
- `docs/experiment/chemprop-single-clip-vs-pair-noclip.md` — chemprop-only
  predecessor, same confound.
- `docs/experiment/pampa-clipping-effect-on-pair-graph-training.md` — §2/§5
  claim that clipping barely affects Single is contradicted by [B].
- `docs/publication-readiness-pair-graph.md` — the free-lunch framing this
  result substantially weakens.
