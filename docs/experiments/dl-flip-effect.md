# D/L flip effect on PAMPA permeability — ground truth

Three-way categorisation of every pure D/L-flip pair across the
CycPeptMPDB-4D dataset by the sign of the D→L stereo flip's effect on
measured PAMPA permeability.

Inputs: `<source>_pairs.pkl[category=='D/L flip']` for the 5 sources.
Script: `scripts/dl_flip_effect_signs.py`.

## Sign convention

For each pair, `decode_monomer` identifies the D-stereo and L-stereo
peptide, then

```
delta_DL = pampa(L) - pampa(D)
```

so positive means L is more permeable than D — **D→L flip raises
PAMPA**. This is the negation of the Townsend SI Tables S4/S5 convention
(which uses L→D); we use D→L because that's the direction we care about
("does flipping a D residue to L help permeability?").

## Three-way bucketing (τ = 0.3)

τ = 0.3 ≈ 1σ for the difference of two independent Lokey-lab PAMPA
measurements. Pairs within ±τ of zero are treated as within noise.

| bucket | rule | meaning |
|---|---|---|
| **positive** | δ > +0.3 | D→L raises PAMPA |
| **hard to tell** | \|δ\| ≤ 0.3 | within measurement noise |
| **negative** | δ < −0.3 | D→L lowers PAMPA |

## Aggregate (n = 7,268)

| bucket | count | % |
|---|---:|---:|
| positive | 1,761 | 24.2% |
| hard to tell | 3,878 | 53.4% |
| negative | 1,629 | 22.4% |

`δ` distribution: mean **+0.024**, median **+0.010**, std **1.12**.

## By source

| source | positive | hard | negative | total | %pos | %neg | mean δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wang | 2 | 0 | 2 | 4 | 50.0% | 50.0% | −0.422 |
| Naylor | — | — | — | 0 | — | — | — |
| Furukawa | 128 | 257 | 101 | 486 | 26.3% | 20.8% | +0.083 |
| Kelly | 461 | 1,237 | 510 | 2,208 | 20.9% | 23.1% | −0.015 |
| Townsend | 1,170 | 2,384 | 1,016 | 4,570 | 25.6% | 22.2% | +0.037 |

Wang has too few pairs to read. Naylor's library design fixes the D/L
state at every position, so pure D/L flips don't exist there.

## By residue family at the flipping position

| family | positive | hard | negative | total | %pos | %neg | mean δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| F (Phe) | 29 | 37 | 16 | 82 | 35.4% | 19.5% | **+0.226** |
| A (Ala) | 157 | 216 | 87 | 460 | 34.1% | 18.9% | **+0.144** |
| P (Pro) | 585 | 1,192 | 512 | 2,289 | 25.6% | 22.4% | +0.064 |
| NMe-L | 345 | 1,170 | 353 | 1,868 | 18.5% | 18.9% | +0.029 |
| NMe-A | 136 | 340 | 123 | 599 | 22.7% | 20.5% | −0.003 |
| L (Leu) | 509 | 923 | 538 | 1,970 | 25.8% | 27.3% | **−0.056** |

## By (source, position) — positions with > 50 pairs

| source | position | total | %pos | %neg | mean δ |
|---|---:|---:|---:|---:|---:|
| Furukawa | 1 (R¹ peptide) | 162 | **53.7%** | 9.9% | **+0.369** |
| Furukawa | 3 (Leu³) | 162 | 6.8% | **34.0%** | **−0.162** |
| Furukawa | 5 (Pro⁵) | 162 | 18.5% | 18.5% | +0.042 |
| Kelly | 2 (Pro¹ sublib) | 305 | 25.9% | 15.1% | +0.078 |
| Kelly | 3 (MeLeu² sublib) | 291 | 18.6% | 21.6% | −0.030 |
| Kelly | 5 (variable Leu) | 296 | 14.2% | **36.1%** | **−0.193** |
| Kelly | 6 (variable Leu) | 286 | 22.4% | 24.5% | −0.001 |
| Kelly | 7 (variable Leu) | 284 | 16.9% | 25.4% | −0.088 |
| Kelly | 8 (variable Ala) | 300 | 15.0% | 20.7% | −0.014 |
| Kelly | 9 (Leu⁸ sublib) | 220 | **32.7%** | 16.4% | +0.112 |
| Kelly | 10 (Pro⁹ sublib) | 226 | 25.2% | 23.9% | +0.059 |
| Townsend | 1 (mostly Pro¹ hep) | 874 | 20.8% | 27.9% | **−0.149** |
| Townsend | 2 | 744 | 25.8% | 21.1% | +0.056 |
| Townsend | 3 | 751 | **29.8%** | 19.7% | **+0.170** |
| Townsend | 4 | 785 | 28.3% | 22.4% | +0.091 |
| Townsend | 5 (mostly Pro⁵) | 898 | 27.1% | 18.8% | **+0.166** |
| Townsend | 6 | 518 | 20.7% | 23.6% | **−0.176** |

Kelly position numbers count from sequence index 1 (`ac-`); scaffold
positions 1–9 correspond to sequence positions 2–10.

## Takeaways

1. **D→L flip is mostly neutral.** 53% of pairs sit within ±0.3 log
   units (the ~1σ noise floor); 24% positive vs 22% negative makes the
   tails roughly balanced. Mean δ ≈ +0.02 across the whole dataset.
   Single D/L flips are not a reliable lever in either direction *at the
   dataset level*.

2. **Residue identity matters more than stereo sign in isolation.**
   Phe (+0.23) and Ala (+0.14) lean toward L being more permeable;
   unmethylated Leu (−0.06) is the only family where D is on average
   slightly preferred. All effect sizes are < 0.25 log units.

3. **N-methylation flattens the effect** (NMe-L +0.03, NMe-A −0.003 vs
   non-methylated L −0.06, A +0.14). Once the backbone NH is removed,
   the H-bond donor that drives stereo-dependent IMHB topology is gone,
   so stereo at that position barely matters for permeability.

4. **Position is more informative than residue.** Strongest direction
   effects, all > |0.15| log units:

   | direction | source / position | mean δ | n |
   |---|---|---:|---:|
   | D→L raises | Furukawa pos 1 (R¹ peptide) | +0.37 | 162 |
   | D→L raises | Townsend pos 3 | +0.17 | 751 |
   | D→L raises | Townsend pos 5 | +0.17 | 898 |
   | D→L lowers | Kelly pos 5 (variable Leu) | −0.19 | 296 |
   | D→L lowers | Townsend pos 6 | −0.18 | 518 |
   | D→L lowers | Furukawa pos 3 (Leu³) | −0.16 | 162 |
   | D→L lowers | Townsend pos 1 (mostly hep Pro¹) | −0.15 | 874 |

   Different positions in the same scaffold prefer opposite stereo,
   consistent with the standard cyclic peptide model: the permeable
   conformation needs specific stereo at specific sites to place
   β-turns and intramolecular H-bonds correctly. Any single flip is
   good or bad depending on whether it aligns with the conformational
   preference at that site. The data is consistent with this framework
   but does not prove the mechanism for any specific position —
   scaffold-aware analysis (MD or NMR per molecule) would be needed for
   that.

## Files

| file | content |
|---|---|
| `scripts/dl_flip_effect_signs.py` | analysis script (parameterised by `TAU`) |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/dl_flip_effect_signs.log` | full tabular output |

## Out of scope (future sections)

- **Model agreement**: do chemprop / EnsemFormer predictions land in the
  same 3-way bucket as ground truth? Per-pair predictions are already
  available in `/home/liuw/GitHub/Data/CycPeptMPDB_4D/dl_flip_pair_predictions.pkl`.
- **Threshold sensitivity** (τ = 0.2 vs 0.5).
- **Decomposition by sub-library / library**.
- **Multi-property pairs** (D/L flip + methylation, D/L flip + residue
  substitution, etc.) — same 3-way analysis on the other 6 buckets of
  the taxonomy.
