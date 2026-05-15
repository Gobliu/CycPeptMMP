# Peptide pair-graph cross-source summary

Cross-source view of the per-source pair graphs in
`<source>_pair_graph.pkl`, built by
`scripts/data_analysis/build_<source>_pair_graph.py` under the residue-axis
distance rule defined in
[`../design/peptide-pair-distance.md`](../design/peptide-pair-distance.md).

Five sources are covered: Kelly, Townsend, Wang, Naylor, Furukawa. Each
graph holds ordered peptide pairs `(i, j)` with `i < j`, total residue
distance `dis <= 3`, and matching HELM ring topology. PAMPA values are
`PAMPA_norm` (clipped, scaled to `[-1, 1]`); the `zone` column tags each
edge as POS / NEG / HARD using `tau = 0.43`.

The complementary legacy view (Hamming-1 only, 7-category scheme on
`<source>_pairs.pkl`) is in
[`matched-molecular-pair-data-summary.md`](matched-molecular-pair-data-summary.md).

## Edges by distance

| source   | peptides |   edges | dis=1 |  dis=2 |   dis=3 |
| -------- | -------: | ------: | ----: | -----: | ------: |
| Kelly    |    1,396 |  58,949 | 3,307 | 14,417 |  41,225 |
| Townsend |    2,960 | 150,902 | 7,832 | 35,230 | 107,840 |
| Furukawa |      670 | 107,943 | 5,451 | 32,976 |  69,516 |
| Naylor   |       54 |     602 |    99 |    213 |     290 |
| Wang     |       62 |     169 |    33 |     57 |      79 |

Pairs with different HELM ring connectivity are rejected before any
distance is computed. Kelly (4 lariat connectivity strings across
L1/L2/L3/L4) and Townsend (hex `1:R1-6:R2` vs hep `1:R1-7:R2`) are
the only sources where this fires: 345,309 Kelly pairs and 1,997,679
Townsend pairs are skipped on this rule. The other three sources
have a single ring topology in-source so all their ordered pairs go
through to the distance check.

Furukawa's 670-peptide count is post-dedup; the legacy `furukawa_pairs.pkl`
file is built on the pre-dedup 688 row set. Difference traced in
[`duplicated-peptides.md`](duplicated-peptides.md).

### Connectivity by distance cutoff

For each cutoff value, the same peptide set is wired up via a
different edge subset. As the cutoff grows, fragmentation drops
(fewer components) and density rises (higher edges/node).

**dist <= 1** (single-modification edges only)

| source   | edges | components | edges/node (mean/max) |
| -------- | ----: | ---------: | --------------------: |
| Kelly    | 3,307 |         17 |              4.7 / 12 |
| Townsend | 7,832 |         76 |              5.3 / 10 |
| Furukawa | 5,451 |          1 |             16.3 / 25 |
| Naylor   |    99 |          4 |               3.7 / 9 |
| Wang     |    33 |         35 |               1.1 / 5 |

**dist <= 2**

| source   |  edges | components | edges/node (mean/max) |
| -------- | -----: | ---------: | --------------------: |
| Kelly    | 17,724 |          3 |             25.4 / 49 |
| Townsend | 43,062 |          2 |             29.1 / 54 |
| Furukawa | 38,427 |          1 |           114.7 / 186 |
| Naylor   |    312 |          2 |             11.6 / 23 |
| Wang     |     90 |         17 |               2.9 / 9 |

**dist <= 3**

| source   |   edges | components | edges/node (mean/max) |
| -------- | ------: | ---------: | --------------------: |
| Kelly    |  58,949 |          3 |            84.5 / 151 |
| Townsend | 150,902 |          2 |           102.0 / 171 |
| Furukawa | 107,943 |          1 |           322.2 / 495 |
| Naylor   |     602 |          1 |             22.3 / 35 |
| Wang     |     169 |         10 |              5.5 / 15 |

`components` = connected components of the per-cutoff graph (peptides
as nodes, edges with `dis <= cutoff`). Furukawa is the only source
fully connected at every cutoff (1 component throughout). Kelly's
dist <= 3 components correspond to its lariat connectivity classes
(L1, L2 ↔ L3, L4); at dist <= 1 the same scaffold is fragmented
into 17 sub-clusters because single-modification edges don't bridge
within-library peptides that are 2+ modifications apart. Townsend's
dist <= 3 split (2 components) is hex vs hep; at lower cutoffs the
same hex / hep groups fragment into many smaller components for the
same reason. Wang stays sparse at every cutoff — 35 components at
dist <= 1, only 10 even at dist <= 3.

## Dist=1 axis breakdown

A `dis=1` edge means **exactly one position changed along exactly one
axis**. Four axes are defined by the distance rule:

- `side_chain` — alpha-AA residue swap or peptoid N-substituent swap.
- `D/L flip` — chirality flip on Calpha (the code field on `Residue`
  is named `stereo`; in prose we say "D/L flip").
- `methyl` — N-methylation toggled.
- `family_swap` — backbone family changed (alpha <-> peptoid, alpha <-> beta,
  beta <-> peptoid) **with side chains matching**, i.e. an isomeric
  cross-backbone swap. (Side-chain mismatch makes it a 2-event change at
  that position, so it lands at `dis = 2`, not `dis = 1`.)

| source   | total | side_chain | D/L flip | methyl | family_swap |
| -------- | ----: | ---------: | -------: | -----: | ----------: |
| Kelly    | 3,307 |          0 |    2,208 |  1,099 |           0 |
| Townsend | 7,832 |          0 |    4,570 |  2,967 |         295 |
| Furukawa | 5,451 |      4,875 |      432 |    144 |           0 |
| Naylor   |    99 |         99 |        0 |      0 |           0 |
| Wang     |    33 |         10 |        4 |     19 |           0 |

## Dist=1 |delta_pampa| by source and modification

Effect size of each dist=1 modification as mean and sample std (ddof=1)
of `|pampa_i - pampa_j|`. PAMPA_norm units, clipped to `[-1, 1]`.
Larger mean = the modification typically moves PAMPA more. Rows
grouped by modification (same column order as the count table above),
sources within a group ordered Kelly, Townsend, Furukawa, Naylor,
Wang.

| source   | modification |     n |   mean |    std |
| -------- | ------------ | ----: | -----: | -----: |
| Furukawa | side_chain   | 4,875 | 0.4246 | 0.3491 |
| Naylor   | side_chain   |    99 | 0.2473 | 0.2203 |
| Wang     | side_chain   |    10 | 0.2345 | 0.3171 |
| Kelly    | D/L flip     | 2,208 | 0.1786 | 0.1717 |
| Townsend | D/L flip     | 4,570 | 0.2501 | 0.3024 |
| Furukawa | D/L flip     |   432 | 0.1929 | 0.1937 |
| Wang     | D/L flip     |     4 | 0.3437 | 0.1586 |
| Kelly    | methyl       | 1,099 | 0.2345 | 0.1992 |
| Townsend | methyl       | 2,967 | 0.3108 | 0.3186 |
| Furukawa | methyl       |   144 | 0.2569 | 0.2212 |
| Wang     | methyl       |    19 | 0.2111 | 0.2270 |
| Townsend | family_swap  |   295 | 0.2669 | 0.3252 |

Notes:

- **Furukawa's side_chain mean (0.42) is the largest** dist=1 effect
  across the table. This row blends two sub-types: 4,140 peptoid
  N-substituent swaps (mean 0.41) and 735 alpha-AA residue
  substitutions (mean 0.51). The 2x-rule flag in
  `peptide-pair-distance.md` uses the alpha-AA-only slice
  (0.51 / 0.19 = 2.65x); the aggregate side_chain shown here is 2.2x
  the Furukawa D/L flip mean.
- **Kelly's D/L flip mean (0.18) is the smallest.** Within-Kelly
  chirality flips on fixed Leu/Ala scaffolds rarely move PAMPA much
  in absolute terms.
- **Townsend std ~ 0.30 on every modification** — the highest
  dispersion in the table, consistent with its larger and more
  chemistry-diverse pool.
- **Wang per-modification n <= 19** — means are descriptive only; do
  not read Wang rows as effect-size estimates.

### Furukawa side_chain breakdown by chemistry pair

The 4,875 Furukawa side_chain pairs split into two chemistry sub-types
with very different distributions of effect size. Grouping by unordered
`side_chain_id` pair (combines L/D variants of the same chemistry):

#### alpha-AA <-> alpha-AA residue swaps (n = 735, 6 unique chemistry pairs)

| from_chemistry  ↔ to_chemistry |    n |   mean |    std | example pair (IDs, tokens) |
| ------------------------------ | ---: | -----: | -----: | -------------------------- |
| methyl ↔ naphthylmethyl        |  100 | 0.8839 | 0.4002 | 1533 ↔ 1505 (`Nal ↔ A`)    |
| isobutyl ↔ naphthylmethyl      |  100 | 0.5857 | 0.3545 | 1533 ↔ 1516 (`Nal ↔ L`)    |
| benzyl ↔ methyl                |  235 | 0.5159 | 0.3180 | 1821 ↔ 1815 (`dF ↔ dA`)    |
| isobutyl ↔ methyl              |  100 | 0.4807 | 0.2626 | 1516 ↔ 1505 (`L ↔ A`)      |
| benzyl ↔ naphthylmethyl        |  100 | 0.4133 | 0.2942 | 1533 ↔ 1525 (`Nal ↔ F`)    |
| benzyl ↔ isobutyl              |  100 | 0.1846 | 0.1567 | 1525 ↔ 1516 (`F ↔ L`)      |

max-mean / min-mean = **4.79x** within Furukawa alpha-alpha swaps.

#### peptoid <-> peptoid N-substituent swaps (n = 4,140, 90 unique chemistry pairs)

Sorted by `n` descending, then `mean` descending. Per-pair count is
bimodal: 6 pairs at n=130 (Library 1 main sub-libraries), 84 at n=40
(everything else). No pair below n=40.

|    # | from_chemistry  ↔ to_chemistry    |    n |   mean |    std | example pair (IDs, tokens)                       |
| ---: | --------------------------------- | ---: | -----: | -----: | ------------------------------------------------ |
|    1 | cyclohexylmethyl ↔ mono_38        |  130 | 0.6362 | 0.3106 | 1821 ↔ 1820 (`Mono38 ↔ cHexCH2_Gly`)             |
|    2 | mono_38 ↔ n_pentyl                |  130 | 0.5443 | 0.2927 | 1821 ↔ 1819 (`Mono38 ↔ pentyl_Gly`)              |
|    3 | ethyl ↔ mono_1                    |  130 | 0.4904 | 0.3319 | 1821 ↔ 1812 (`Mono1 ↔ Et_Gly`)                   |
|    4 | mono_1 ↔ mono_34                  |  130 | 0.3366 | 0.3000 | 1821 ↔ 1818 (`Mono1 ↔ Mono34`)                   |
|    5 | ethyl ↔ mono_34                   |  130 | 0.1957 | 0.1047 | 1818 ↔ 1812 (`Mono34 ↔ Et_Gly`)                  |
|    6 | cyclohexylmethyl ↔ n_pentyl       |  130 | 0.1480 | 0.1543 | 1820 ↔ 1819 (`cHexCH2_Gly ↔ pentyl_Gly`)         |
|    7 | 4_chlorobenzyl ↔ mono_42          |   40 | 0.8151 | 0.3950 | 1373 ↔ 1333 (`Bn(4-Cl)_Gly ↔ Mono42`)            |
|    8 | mono_42 ↔ mono_43                 |   40 | 0.7914 | 0.4233 | 1413 ↔ 1333 (`Mono43 ↔ Mono42`)                  |
|    9 | ethyl ↔ mono_43                   |   40 | 0.7746 | 0.4441 | 1413 ↔ 1173 (`Mono43 ↔ Et_Gly`)                  |
|   10 | 4_chlorobenzyl ↔ ethyl            |   40 | 0.7631 | 0.4437 | 1373 ↔ 1173 (`Bn(4-Cl)_Gly ↔ Et_Gly`)            |
|   11 | mono_1 ↔ mono_42                  |   40 | 0.7526 | 0.2668 | 1453 ↔ 1333 (`Mono1 ↔ Mono42`)                   |
|   12 | mono_41 ↔ phenylpropyl            |   40 | 0.7511 | 0.4185 | 1533 ↔ 1530 (`Mono41 ↔ PhPr_Gly`)                |
|   13 | mono_41 ↔ n_pentyl                |   40 | 0.7313 | 0.3658 | 1533 ↔ 1523 (`Mono41 ↔ pentyl_Gly`)              |
|   14 | mono_42 ↔ mono_44                 |   40 | 0.7105 | 0.2659 | 1493 ↔ 1333 (`Mono44 ↔ Mono42`)                  |
|   15 | cyclohexylmethyl ↔ mono_41        |   40 | 0.7076 | 0.4353 | 1533 ↔ 1527 (`Mono41 ↔ cHexCH2_Gly`)             |
|   16 | mono_34 ↔ mono_43                 |   40 | 0.6949 | 0.3645 | 1413 ↔ 1293 (`Mono43 ↔ Mono34`)                  |
|   17 | mono_38 ↔ phenylpropyl            |   40 | 0.6903 | 0.3937 | 1530 ↔ 1528 (`PhPr_Gly ↔ Mono38`)                |
|   18 | benzyl ↔ mono_41                  |   40 | 0.6816 | 0.3690 | 1533 ↔ 1526 (`Mono41 ↔ Bn_Gly`)                  |
|   19 | methoxyethyl ↔ phenylpropyl       |   40 | 0.6766 | 0.3793 | 1530 ↔ 1520 (`PhPr_Gly ↔ MeOEt_Gly`)             |
|   20 | 4_chlorobenzyl ↔ mono_34          |   40 | 0.6597 | 0.3903 | 1373 ↔ 1293 (`Bn(4-Cl)_Gly ↔ Mono34`)            |
|   21 | cyclohexylmethyl ↔ methoxyethyl   |   40 | 0.6596 | 0.3272 | 1527 ↔ 1520 (`cHexCH2_Gly ↔ MeOEt_Gly`)          |
|   22 | mono_43 ↔ n_propyl                |   40 | 0.6589 | 0.3730 | 1413 ↔ 1213 (`Mono43 ↔ Pr_Gly`)                  |
|   23 | mono_39 ↔ mono_41                 |   40 | 0.6536 | 0.3941 | 1533 ↔ 1531 (`Mono41 ↔ Mono39`)                  |
|   24 | 3_pyridylethyl ↔ phenylpropyl     |   40 | 0.6382 | 0.3798 | 1530 ↔ 1529 (`PhPr_Gly ↔ 3-pyridylethyl_Gly`)    |
|   25 | 4_chlorobenzyl ↔ n_propyl         |   40 | 0.6319 | 0.3827 | 1373 ↔ 1213 (`Bn(4-Cl)_Gly ↔ Pr_Gly`)            |
|   26 | mono_40 ↔ phenylpropyl            |   40 | 0.6256 | 0.3812 | 1532 ↔ 1530 (`Mono40 ↔ PhPr_Gly`)                |
|   27 | 3_pyridylethyl ↔ cyclohexylmethyl |   40 | 0.6186 | 0.3404 | 1529 ↔ 1527 (`3-pyridylethyl_Gly ↔ cHexCH2_Gly`) |
|   28 | cyclohexylmethyl ↔ mono_40        |   40 | 0.6068 | 0.3432 | 1532 ↔ 1527 (`Mono40 ↔ cHexCH2_Gly`)             |
|   29 | mono_38 ↔ mono_39                 |   40 | 0.5996 | 0.3356 | 1531 ↔ 1528 (`Mono39 ↔ Mono38`)                  |
|   30 | methoxyethyl ↔ mono_39            |   40 | 0.5869 | 0.3188 | 1531 ↔ 1520 (`Mono39 ↔ MeOEt_Gly`)               |
|   31 | ethyl ↔ mono_44                   |   40 | 0.5687 | 0.3165 | 1493 ↔ 1173 (`Mono44 ↔ Et_Gly`)                  |
|   32 | isobutyl ↔ mono_42                |   40 | 0.5614 | 0.2826 | 1333 ↔ 1253 (`Mono42 ↔ iBu_Gly`)                 |
|   33 | isobutyl ↔ mono_43                |   40 | 0.5495 | 0.3451 | 1413 ↔ 1253 (`Mono43 ↔ iBu_Gly`)                 |
|   34 | 3_pyridylethyl ↔ mono_39          |   40 | 0.5447 | 0.3250 | 1531 ↔ 1529 (`Mono39 ↔ 3-pyridylethyl_Gly`)      |
|   35 | mono_42 ↔ mono_45                 |   40 | 0.5424 | 0.2394 | 1533 ↔ 1333 (`Mono45 ↔ Mono42`)                  |
|   36 | methoxyethyl ↔ n_pentyl           |   40 | 0.5422 | 0.3292 | 1523 ↔ 1520 (`pentyl_Gly ↔ MeOEt_Gly`)           |
|   37 | 3_pyridylethyl ↔ n_pentyl         |   40 | 0.5349 | 0.3409 | 1529 ↔ 1523 (`3-pyridylethyl_Gly ↔ pentyl_Gly`)  |
|   38 | mono_39 ↔ mono_40                 |   40 | 0.5334 | 0.3229 | 1532 ↔ 1531 (`Mono40 ↔ Mono39`)                  |
|   39 | benzyl ↔ mono_38                  |   40 | 0.5226 | 0.3272 | 1528 ↔ 1526 (`Mono38 ↔ Bn_Gly`)                  |
|   40 | mono_40 ↔ n_pentyl                |   40 | 0.5224 | 0.3357 | 1532 ↔ 1523 (`Mono40 ↔ pentyl_Gly`)              |
|   41 | 4_chlorobenzyl ↔ isobutyl         |   40 | 0.5085 | 0.3644 | 1373 ↔ 1253 (`Bn(4-Cl)_Gly ↔ iBu_Gly`)           |
|   42 | benzyl ↔ methoxyethyl             |   40 | 0.5064 | 0.2994 | 1526 ↔ 1520 (`Bn_Gly ↔ MeOEt_Gly`)               |
|   43 | 3_pyridylethyl ↔ benzyl           |   40 | 0.4918 | 0.3190 | 1529 ↔ 1526 (`3-pyridylethyl_Gly ↔ Bn_Gly`)      |
|   44 | benzyl ↔ mono_40                  |   40 | 0.4784 | 0.3180 | 1532 ↔ 1526 (`Mono40 ↔ Bn_Gly`)                  |
|   45 | mono_1 ↔ n_propyl                 |   40 | 0.4521 | 0.3293 | 1453 ↔ 1213 (`Mono1 ↔ Pr_Gly`)                   |
|   46 | mono_43 ↔ mono_45                 |   40 | 0.4395 | 0.2698 | 1533 ↔ 1413 (`Mono45 ↔ Mono43`)                  |
|   47 | mono_34 ↔ mono_42                 |   40 | 0.4323 | 0.2664 | 1333 ↔ 1293 (`Mono42 ↔ Mono34`)                  |
|   48 | mono_34 ↔ mono_44                 |   40 | 0.4303 | 0.2550 | 1493 ↔ 1293 (`Mono44 ↔ Mono34`)                  |
|   49 | mono_42 ↔ n_propyl                |   40 | 0.4188 | 0.2296 | 1333 ↔ 1213 (`Mono42 ↔ Pr_Gly`)                  |
|   50 | 4_chlorobenzyl ↔ mono_45          |   40 | 0.4133 | 0.2660 | 1533 ↔ 1373 (`Mono45 ↔ Bn(4-Cl)_Gly`)            |
|   51 | mono_44 ↔ n_propyl                |   40 | 0.4100 | 0.2425 | 1493 ↔ 1213 (`Mono44 ↔ Pr_Gly`)                  |
|   52 | methoxyethyl ↔ mono_41            |   40 | 0.4067 | 0.2208 | 1533 ↔ 1520 (`Mono41 ↔ MeOEt_Gly`)               |
|   53 | mono_38 ↔ mono_41                 |   40 | 0.3896 | 0.1942 | 1533 ↔ 1528 (`Mono41 ↔ Mono38`)                  |
|   54 | ethyl ↔ mono_45                   |   40 | 0.3762 | 0.2834 | 1533 ↔ 1173 (`Mono45 ↔ Et_Gly`)                  |
|   55 | ethyl ↔ isobutyl                  |   40 | 0.3564 | 0.2110 | 1253 ↔ 1173 (`iBu_Gly ↔ Et_Gly`)                 |
|   56 | isobutyl ↔ mono_1                 |   40 | 0.3145 | 0.3025 | 1453 ↔ 1253 (`Mono1 ↔ iBu_Gly`)                  |
|   57 | 3_pyridylethyl ↔ mono_41          |   40 | 0.3096 | 0.1432 | 1533 ↔ 1529 (`Mono41 ↔ 3-pyridylethyl_Gly`)      |
|   58 | mono_40 ↔ mono_41                 |   40 | 0.3085 | 0.1709 | 1533 ↔ 1532 (`Mono41 ↔ Mono40`)                  |
|   59 | mono_43 ↔ mono_44                 |   40 | 0.2936 | 0.1707 | 1493 ↔ 1413 (`Mono44 ↔ Mono43`)                  |
|   60 | ethyl ↔ mono_42                   |   40 | 0.2897 | 0.1744 | 1333 ↔ 1173 (`Mono42 ↔ Et_Gly`)                  |
|   61 | isobutyl ↔ mono_44                |   40 | 0.2741 | 0.2023 | 1493 ↔ 1253 (`Mono44 ↔ iBu_Gly`)                 |
|   62 | mono_34 ↔ mono_45                 |   40 | 0.2727 | 0.2239 | 1533 ↔ 1293 (`Mono45 ↔ Mono34`)                  |
|   63 | mono_1 ↔ mono_43                  |   40 | 0.2416 | 0.1496 | 1453 ↔ 1413 (`Mono1 ↔ Mono43`)                   |
|   64 | mono_1 ↔ mono_45                  |   40 | 0.2414 | 0.1856 | 1533 ↔ 1453 (`Mono45 ↔ Mono1`)                   |
|   65 | 4_chlorobenzyl ↔ mono_44          |   40 | 0.2409 | 0.1852 | 1493 ↔ 1373 (`Mono44 ↔ Bn(4-Cl)_Gly`)            |
|   66 | mono_45 ↔ n_propyl                |   40 | 0.2234 | 0.2071 | 1533 ↔ 1213 (`Mono45 ↔ Pr_Gly`)                  |
|   67 | mono_44 ↔ mono_45                 |   40 | 0.2176 | 0.1465 | 1533 ↔ 1493 (`Mono45 ↔ Mono44`)                  |
|   68 | 4_chlorobenzyl ↔ mono_1           |   40 | 0.2066 | 0.1396 | 1453 ↔ 1373 (`Mono1 ↔ Bn(4-Cl)_Gly`)             |
|   69 | ethyl ↔ n_propyl                  |   40 | 0.1923 | 0.1064 | 1213 ↔ 1173 (`Pr_Gly ↔ Et_Gly`)                  |
|   70 | benzyl ↔ phenylpropyl             |   40 | 0.1900 | 0.1719 | 1530 ↔ 1526 (`PhPr_Gly ↔ Bn_Gly`)                |
|   71 | n_pentyl ↔ phenylpropyl           |   40 | 0.1766 | 0.1641 | 1530 ↔ 1523 (`PhPr_Gly ↔ pentyl_Gly`)            |
|   72 | isobutyl ↔ mono_45                |   40 | 0.1763 | 0.1431 | 1533 ↔ 1253 (`Mono45 ↔ iBu_Gly`)                 |
|   73 | benzyl ↔ cyclohexylmethyl         |   40 | 0.1750 | 0.1186 | 1527 ↔ 1526 (`cHexCH2_Gly ↔ Bn_Gly`)             |
|   74 | isobutyl ↔ mono_34                |   40 | 0.1703 | 0.1677 | 1293 ↔ 1253 (`Mono34 ↔ iBu_Gly`)                 |
|   75 | isobutyl ↔ n_propyl               |   40 | 0.1669 | 0.1131 | 1253 ↔ 1213 (`iBu_Gly ↔ Pr_Gly`)                 |
|   76 | mono_39 ↔ n_pentyl                |   40 | 0.1524 | 0.1274 | 1531 ↔ 1523 (`Mono39 ↔ pentyl_Gly`)              |
|   77 | 3_pyridylethyl ↔ methoxyethyl     |   40 | 0.1419 | 0.0769 | 1529 ↔ 1520 (`3-pyridylethyl_Gly ↔ MeOEt_Gly`)   |
|   78 | benzyl ↔ mono_39                  |   40 | 0.1412 | 0.1086 | 1531 ↔ 1526 (`Mono39 ↔ Bn_Gly`)                  |
|   79 | methoxyethyl ↔ mono_40            |   40 | 0.1357 | 0.0656 | 1532 ↔ 1520 (`Mono40 ↔ MeOEt_Gly`)               |
|   80 | 3_pyridylethyl ↔ mono_38          |   40 | 0.1317 | 0.0721 | 1529 ↔ 1528 (`3-pyridylethyl_Gly ↔ Mono38`)      |
|   81 | mono_38 ↔ mono_40                 |   40 | 0.1266 | 0.0583 | 1532 ↔ 1528 (`Mono40 ↔ Mono38`)                  |
|   82 | mono_1 ↔ mono_44                  |   40 | 0.1179 | 0.1092 | 1493 ↔ 1453 (`Mono44 ↔ Mono1`)                   |
|   83 | mono_39 ↔ phenylpropyl            |   40 | 0.1080 | 0.1161 | 1531 ↔ 1530 (`Mono39 ↔ PhPr_Gly`)                |
|   84 | cyclohexylmethyl ↔ mono_39        |   40 | 0.1055 | 0.0837 | 1531 ↔ 1527 (`Mono39 ↔ cHexCH2_Gly`)             |
|   85 | 4_chlorobenzyl ↔ mono_43          |   40 | 0.0983 | 0.1120 | 1413 ↔ 1373 (`Mono43 ↔ Bn(4-Cl)_Gly`)            |
|   86 | benzyl ↔ n_pentyl                 |   40 | 0.0904 | 0.1051 | 1526 ↔ 1523 (`Bn_Gly ↔ pentyl_Gly`)              |
|   87 | mono_34 ↔ n_propyl                |   40 | 0.0728 | 0.0554 | 1293 ↔ 1213 (`Mono34 ↔ Pr_Gly`)                  |
|   88 | cyclohexylmethyl ↔ phenylpropyl   |   40 | 0.0696 | 0.1137 | 1530 ↔ 1527 (`PhPr_Gly ↔ cHexCH2_Gly`)           |
|   89 | 3_pyridylethyl ↔ mono_40          |   40 | 0.0596 | 0.0556 | 1532 ↔ 1529 (`Mono40 ↔ 3-pyridylethyl_Gly`)      |
|   90 | methoxyethyl ↔ mono_38            |   40 | 0.0561 | 0.0490 | 1528 ↔ 1520 (`Mono38 ↔ MeOEt_Gly`)               |

max-mean / min-mean = **14.54x** within Furukawa peptoid-peptoid swaps.

`mono_*` are CycPeptMPDB opaque peptoid IDs (mapped to Furukawa SI
codes A01–A20 per `furukawa-summary.md`); resolving `mono_X` to a
named chemistry would let these rows be merged with the named-peptoid
rows where applicable.

## Dist=1 outlier audit (3 sigma on reported |delta_pampa_norm|)

Using `T = mean + 3 * sigma` (per source, per modification, from the
table above) as the per-cell outlier threshold. The complication:
PAMPA_norm is clipped to `[-1, 1]`, and a clipped endpoint makes the
reported `|delta|` a one-sided lower bound on the modification's true
effect. For a pair (A, B) where A is clipped at the floor:

```
endpoint A clipped at -1.000 (true_A <= -1 in pre-clip space)
endpoint B at unclipped value x

|delta_reported| = |x - (-1)|
|delta_true|     = |x - true_A|       since true_A <= -1
                 >= |delta_reported|
```

(Symmetric argument at the +1 ceiling.)

### Three buckets per pair

| bucket          | reported \|delta\| | clipped endpoint? | what we know about true \|delta\|                  |
| --------------- | :----------------: | :---------------: | -------------------------------------------------- |
| A confirmed     |        > T         |        any        | \|delta_true\| >= reported > T  -> certain outlier |
| B could-also-be |        <= T        |    yes (>= 1)     | \|delta_true\| >= reported; could exceed T         |
| C safe          |        <= T        |        no         | \|delta_true\| = reported <= T  -> not an outlier  |

So a clipped pair always lands in either A or B (never C); the only
"safe" pairs are those that are both unclipped *and* below T.

### Counts across the 5 sources

```
A confirmed outliers:                  262
B could-also-be outliers:            1,632
                                     -----
upper bound under the same rule:     1,894    (if every B turns out >= T after release)
```

Per (source, modification):

| source   | modification |     n | A confirmed | B could-be |
| -------- | ------------ | ----: | ----------: | ---------: |
| Kelly    | D/L flip     | 2,208 |          36 |         36 |
| Kelly    | methyl       | 1,099 |          12 |         21 |
| Townsend | D/L flip     | 4,570 |         124 |        436 |
| Townsend | methyl       | 2,967 |          62 |        301 |
| Townsend | family_swap  |   295 |           4 |         53 |
| Furukawa | side_chain   | 4,875 |          11 |        763 |
| Furukawa | D/L flip     |   432 |           9 |         11 |
| Furukawa | methyl       |   144 |           2 |          5 |
| Naylor   | side_chain   |    99 |           2 |          0 |
| Wang     | side_chain   |    10 |           0 |          1 |
| Wang     | D/L flip     |     4 |           0 |          2 |
| Wang     | methyl       |    19 |           0 |          3 |

Of the 262 confirmed (A), **223 have at least one clipped endpoint**
— their true `|delta|` is at least as extreme as reported, possibly
more. 39 are fully unclipped (reported = true).

Of the 1,632 could-also-be (B), **232 have both endpoints at the same
clip boundary** (reported `|delta| = 0`); these carry zero magnitude
information about the modification effect. 125 of those 232 are in
Furukawa `side_chain` alone.

### Concrete bucket-B example

Townsend stereo, T = 1.157:

```
Pair:  ID 5599 vs ID 5597   (D/L flip at pos 5: meL -> Me_dL)
  ID 5599:  PAMPA_norm = -1.000   <- clipped at floor
  ID 5597:  PAMPA_norm = +0.115   <- unclipped

  |delta_reported| = 1.115 < T = 1.157   ->   not in bucket A
```

But ID 5599's true PAMPA_norm is some unknown value `<= -1`:

| if true PAMPA_norm of 5599 is... | true `\|delta\|` | exceeds T? |
| -------------------------------- | ---------------: | :--------: |
| -1.000 (right at floor)          |            1.115 |     no     |
| -1.500 (pre-clip raw ~ -9)       |            1.615 |  **yes**   |
| -2.000 (pre-clip raw ~ -10)      |            2.115 |  **yes**   |

Whether this pair is a true outlier depends on a value we can't
observe from the data alone. That ambiguity is exactly bucket B.

### What to do

Don't drop clipped pairs from the analysis — they carry one-sided
information, not noise.

- **Outlier reporting:** state `262 confirmed; up to 1,894 under the
  same 3-sigma rule`. Always pair the lower and upper bounds.
- **Training loss:** use censored / interval likelihood for clipped
  endpoints (Tobit-style), so a clipped value contributes a one-sided
  constraint (`|delta| >= reported`) instead of a point penalty.
  Handles A and B correctly without per-pair adjudication.

### WuXi cross-check (resolves 5 of bucket A directly)

`CycPeptMPDB-4D_WuXiFixed.csv` contains 23 retests. Only 5 are
meaningful corrections (peptides released from the clip floor); the
other 18 are within-noise confirmations on already-unclipped
peptides:

|   ID | source   | orig norm | WuXi norm | delta_norm | in bucket A | n outlier pairs |
| ---: | -------- | --------: | --------: | ---------: | :---------: | --------------: |
| 5556 | Townsend |    -1.000 |    +0.125 |     +1.125 |     yes     |               6 |
| 1820 | Furukawa |    -1.000 |    -0.245 |     +0.755 |     yes     |               4 |
| 1801 | Furukawa |    -1.000 |    -0.515 |     +0.485 |     yes     |               4 |
| 5557 | Townsend |    -1.000 |    -0.540 |     +0.460 |     yes     |               1 |
| 1729 | Furukawa |    -1.000 |    -0.590 |     +0.410 |     yes     |               3 |

All 5 corrected peptides were already in bucket A. The retests
resolve magnitude for those specific pairs; the remaining ~1,627
pairs in bucket B stay data-unresolved unless more boundary peptides
get retested.

### Repeat offenders (peptides in >= 2 bucket-A pairs) and WuXi-fix tally

81 peptides appear in two or more confirmed (bucket-A) outlier pairs.
All 81 point in the same direction — every one of their outlier pairs
has the same sign of `pampa_P - pampa_partner` (zero mixed-direction
cases). 53 are clipped (direction forced by clip floor / ceiling), 28
are unclipped.

4 of the 81 are in the WuXi retest set:

|   ID |    n | source   | name            | PAMPA_norm | direction    | WuXi PAMPA_norm | fixed by WuXi |
| ---: | ---: | -------- | --------------- | ---------: | ------------ | --------------: | :-----------: |
| 3161 |    6 | Townsend | hexa_647        |     -1.000 | P < partners |               — |       —       |
| 3319 |    6 | Townsend | hexa_805        |     -1.000 | P < partners |               — |       —       |
| 5556 |    6 | Townsend | hepta_1979      |     -1.000 | P < partners |          +0.125 |    **6/6**    |
| 2769 |    5 | Townsend | hexa_255        |     -1.000 | P < partners |               — |       —       |
| 3218 |    5 | Townsend | hexa_704        |     -1.000 | P < partners |               — |       —       |
| 4721 |    5 | Townsend | hepta_1144      |     +1.000 | P > partners |               — |       —       |
| 6160 |    5 | Kelly    | L1_15.2.4.3.1.2 |     -1.000 | P < partners |               — |       —       |
| 1801 |    4 | Furukawa | 2.8-16Me        |     -1.000 | P < partners |          -0.515 |      2/4      |
| 1820 |    4 | Furukawa | 2.8-17H         |     -1.000 | P < partners |          -0.245 |    **4/4**    |
| 3323 |    4 | Townsend | hexa_809        |     -1.000 | P < partners |               — |       —       |
| 3418 |    4 | Townsend | hexa_904        |     -1.000 | P < partners |               — |       —       |
| 3583 |    4 | Townsend | hepta_6         |     -1.000 | P < partners |               — |       —       |
| 4265 |    4 | Townsend | hepta_688       |     -1.000 | P < partners |               — |       —       |
| 4300 |    4 | Townsend | hepta_723       |     -1.000 | P < partners |               — |       —       |
| 4343 |    4 | Townsend | hepta_766       |     -1.000 | P < partners |               — |       —       |
| 4495 |    4 | Townsend | hepta_918       |     +1.000 | P > partners |               — |       —       |
| 4596 |    4 | Townsend | hepta_1019      |     -1.000 | P < partners |               — |       —       |
| 5593 |    4 | Townsend | hepta_2016      |     -1.000 | P < partners |               — |       —       |
| 1729 |    3 | Furukawa | 2.6-16Me        |     -1.000 | P < partners |          -0.590 |      2/3      |
| 3282 |    3 | Townsend | hexa_768        |     -1.000 | P < partners |               — |       —       |
| 3322 |    3 | Townsend | hexa_808        |     +0.255 | P > partners |               — |       —       |
| 3754 |    3 | Townsend | hepta_177       |     -1.000 | P < partners |               — |       —       |
| 3893 |    3 | Townsend | hepta_316       |     +0.330 | P > partners |               — |       —       |
| 3904 |    3 | Townsend | hepta_327       |     -1.000 | P < partners |               — |       —       |
| 4348 |    3 | Townsend | hepta_771       |     -1.000 | P < partners |               — |       —       |
| 4621 |    3 | Townsend | hepta_1044      |     -1.000 | P < partners |               — |       —       |
| 4624 |    3 | Townsend | hepta_1047      |     +0.520 | P > partners |               — |       —       |
| 4631 |    3 | Townsend | hepta_1054      |     +1.000 | P > partners |               — |       —       |
| 5381 |    3 | Townsend | hepta_1804      |     -1.000 | P < partners |               — |       —       |
| 5940 |    3 | Kelly    | L1_12.2.1.1.1.2 |     +0.245 | P > partners |               — |       —       |
| 6546 |    3 | Kelly    | L1_6.1.1.4.1.1  |     -1.000 | P < partners |               — |       —       |
| 1185 |    2 | Furukawa | 1.2-12          |     -0.980 | P < partners |               — |       —       |
| 1657 |    2 | Furukawa | 2.4-16Me        |     +0.275 | P > partners |               — |       —       |
| 2679 |    2 | Townsend | hexa_165        |     -1.000 | P < partners |               — |       —       |
| 3054 |    2 | Townsend | hexa_540        |     -1.000 | P < partners |               — |       —       |
| 3130 |    2 | Townsend | hexa_616        |     -1.000 | P < partners |               — |       —       |
| 3216 |    2 | Townsend | hexa_702        |     +0.355 | P > partners |               — |       —       |
| 3262 |    2 | Townsend | hexa_748        |     +0.280 | P > partners |               — |       —       |
| 3267 |    2 | Townsend | hexa_753        |     -1.000 | P < partners |               — |       —       |
| 3320 |    2 | Townsend | hexa_806        |     +0.300 | P > partners |               — |       —       |
| 3362 |    2 | Townsend | hexa_848        |     -1.000 | P < partners |               — |       —       |
| 3411 |    2 | Townsend | hexa_897        |     +0.470 | P > partners |               — |       —       |
| 3413 |    2 | Townsend | hexa_899        |     -1.000 | P < partners |               — |       —       |
| 3480 |    2 | Townsend | hexa_966        |     -1.000 | P < partners |               — |       —       |
| 3574 |    2 | Townsend | hexa_1060       |     -1.000 | P < partners |               — |       —       |
| 3891 |    2 | Townsend | hepta_314       |     -0.925 | P < partners |               — |       —       |
| 3903 |    2 | Townsend | hepta_326       |     +1.000 | P > partners |               — |       —       |
| 3914 |    2 | Townsend | hepta_337       |     -1.000 | P < partners |               — |       —       |
| 3973 |    2 | Townsend | hepta_396       |     +0.410 | P > partners |               — |       —       |
| 3990 |    2 | Townsend | hepta_413       |     -1.000 | P < partners |               — |       —       |
| 4023 |    2 | Townsend | hepta_446       |     -1.000 | P < partners |               — |       —       |
| 4036 |    2 | Townsend | hepta_459       |     -1.000 | P < partners |               — |       —       |
| 4145 |    2 | Townsend | hepta_568       |     +0.420 | P > partners |               — |       —       |
| 4262 |    2 | Townsend | hepta_685       |     +0.300 | P > partners |               — |       —       |
| 4277 |    2 | Townsend | hepta_700       |     -1.000 | P < partners |               — |       —       |
| 4314 |    2 | Townsend | hepta_737       |     +0.350 | P > partners |               — |       —       |
| 4339 |    2 | Townsend | hepta_762       |     -1.000 | P < partners |               — |       —       |
| 4351 |    2 | Townsend | hepta_774       |     +0.295 | P > partners |               — |       —       |
| 4374 |    2 | Townsend | hepta_797       |     -1.000 | P < partners |               — |       —       |
| 4552 |    2 | Townsend | hepta_975       |     +0.295 | P > partners |               — |       —       |
| 4572 |    2 | Townsend | hepta_995       |     +0.380 | P > partners |               — |       —       |
| 4577 |    2 | Townsend | hepta_1000      |     +0.345 | P > partners |               — |       —       |
| 4597 |    2 | Townsend | hepta_1020      |     +0.270 | P > partners |               — |       —       |
| 4786 |    2 | Townsend | hepta_1209      |     -1.000 | P < partners |               — |       —       |
| 4888 |    2 | Townsend | hepta_1311      |     +0.220 | P > partners |               — |       —       |
| 5220 |    2 | Townsend | hepta_1643      |     -1.000 | P < partners |               — |       —       |
| 5285 |    2 | Townsend | hepta_1708      |     -1.000 | P < partners |               — |       —       |
| 5564 |    2 | Townsend | hepta_1987      |     -1.000 | P < partners |               — |       —       |
| 5568 |    2 | Townsend | hepta_1991      |     -1.000 | P < partners |               — |       —       |
| 5576 |    2 | Townsend | hepta_1999      |     -1.000 | P < partners |               — |       —       |
| 5580 |    2 | Townsend | hepta_2003      |     -1.000 | P < partners |               — |       —       |
| 5584 |    2 | Townsend | hepta_2007      |     -1.000 | P < partners |               — |       —       |
| 5591 |    2 | Townsend | hepta_2014      |     -1.000 | P < partners |               — |       —       |
| 5809 |    2 | Kelly    | L1_10.3.3.1.1.2 |     -0.845 | P < partners |               — |       —       |
| 5929 |    2 | Kelly    | L1_12.1.1.1.1.2 |     -0.840 | P < partners |               — |       —       |
| 6039 |    2 | Kelly    | L1_14.1.1.2.1.2 |     -0.295 | P > partners |               — |       —       |
| 6060 |    2 | Kelly    | L1_14.2.2.2.1.2 |     -1.000 | P < partners |               — |       —       |
| 6162 |    2 | Kelly    | L1_15.2.4.4.1.2 |     +0.125 | P > partners |               — |       —       |
| 6632 |    2 | Kelly    | L1_7.2.4.4.1.1  |     -0.620 | P < partners |               — |       —       |
| 6735 |    2 | Kelly    | L1_9.3.1.3.3.2  |     -0.540 | P < partners |               — |       —       |
| 6799 |    2 | Kelly    | L2_2.2.2.3.1    |     -0.715 | P < partners |               — |       —       |

Applying WuXi values to all 23 retested peptides:

- **fixes 16 / 262** bucket-A outlier pairs (5556: 6/6, 1820: 4/4,
  1801: 2/4, 1729: 2/3, 5557: 1/1, plus 1 marginal fix from a
  small-correction retest)
- **introduces 1 new outlier**: Furukawa methyl pair (ID 1603 vs ID
  1430). ID 1430 is one of the 18 small-correction retests
  (orig norm -0.520, WuXi norm -0.705, delta -0.185); the small
  downward shift pushes this single pair from `|delta| = 0.900`
  (just under T = 0.921) to `|delta| = 1.085` (above T). Neither ID
  1603 nor ID 1430 has n>=2 in the original bucket A, so neither
  appears in the table above.

Net effect on bucket A: **262 -> 247** (-16 fixed, +1 new). The
remaining 246 bucket-A pairs involve peptides with no retest data;
their `|delta|` could be released or not, no way to tell from the
data alone.

## What chemistry each source allows at dist=1

- **Kelly (1,396 peps -> 3,307 dist=1).** Library design fixes residue
  identity per position, so only D/L flip and N-methylation vary at any
  one position. No `side_chain` (residues locked); no `family_swap`
  (vocabulary is alpha-AA only).
- **Townsend (2,960 -> 7,832).** Same alpha-AA pattern as Kelly (D/L
  flip + methyl) plus a single-axis beta <-> peptoid family swap that
  fires 295 times — see "Family swap" below.
- **Furukawa (670 -> 5,451).** Only source with substantial alpha-AA
  side-chain substitution (89 % of dist=1). No beta-AA in vocabulary;
  the one peptoid `Sar` never co-occurs with an alpha-AA at any variable
  position, so 0 family swaps.
- **Naylor (54 -> 99).** Scaffold families fix D/L and methyl state per
  position. The only residual axis is residue identity, hence 100 %
  `side_chain`.
- **Wang (62 -> 33).** Smallest set, but all three alpha-AA axes appear
  (methyl-dominant: 19 / side_chain 10 / D/L flip 4).

## Family swap

`family_swap` at `dis=1` requires the side chains to match — otherwise
the pair scores 2 (`family_swap + side_chain`) and lands at `dis=2`.

Across the five sources combined, **only one chemistry pair fires
`family_swap` at `dis=1`**: `bHph <-> Bn_Gly` (beta-AA <-> peptoid, both
with `side_chain_id = "benzyl"`), exclusively in Townsend, totalling
**295 edges**. Same atoms (a benzyl group), rearranged onto a different
backbone skeleton.

Why no other source contributes:

- Kelly, Naylor: alpha-AA-only vocabularies.
- Furukawa: `Sar` (peptoid, `methyl`) chemistry-matches `A`, `dA`, `meA`,
  `Me_dA` (alpha-AA, `methyl`), but `Sar` never occupies the same sequence
  position as any of them in the data.
- Wang: `Sar` does land at positions where alpha-AAs appear, but the
  alpha residues there carry side chains `none` (Gly) or `isobutyl`
  (Me_dL) — not `methyl` — so all 8 Wang `family_swap` events score
  `dis >= 2`.

In Townsend, `family_swap` also occurs at `dis >= 2` with mismatched
side chains:

| family pair       | side chain | events | example tokens                                    |
| ----------------- | ---------- | -----: | ------------------------------------------------- |
| alpha <-> peptoid | mismatch   | 34,978 | `Bn_Gly <-> L`, `Pr_Gly <-> meA`                  |
| alpha <-> beta    | mismatch   | 17,635 | `bHph <-> A`, `bHph <-> meL`                      |
| beta <-> peptoid  | match      |  9,395 | **`bHph <-> Bn_Gly`** (the dist=1 set lives here) |
| beta <-> peptoid  | mismatch   |  2,089 | `Pr_Gly <-> bHph`                                 |

The `match` row has 9,395 events but only 295 land at `dis=1`; the rest
co-occur with other axis changes at other positions and fall into
`dis = 2` or `dis = 3`.

## Example pairs (one per dist=1 axis)

CycPeptMPDB IDs for visual inspection:

| source   | axis        | ID_i | ID_j | position | from -> to                | what changes                              |
| -------- | ----------- | ---: | ---: | :------: | ------------------------- | ----------------------------------------- |
| Kelly    | D/L flip    | 7067 | 7066 |    7     | `Me_dA` -> `meA`          | D->L on N-Me-Ala                          |
| Kelly    | methyl      | 7060 | 7059 |    7     | `meA` -> `A`              | drop N-methyl on L-Ala                    |
| Townsend | family_swap | 5595 | 5590 |    3     | `bHph` -> `Bn_Gly`        | beta-AA(benzyl) <-> peptoid(benzyl)       |
| Furukawa | side_chain  | 1821 | 1820 |    1     | `Mono38` -> `cHexCH2_Gly` | peptoid Nsub swap                         |
| Naylor   | side_chain  | 2365 | 2363 |    1     | `Me_dA` -> `Me_dL`        | alpha-AA residue sub (methyl -> isobutyl) |
| Wang     | D/L flip    | 1090 | 1086 |    3     | `meL` -> `Me_dL`          | L->D on N-Me-Leu                          |
| Wang     | methyl      | 1106 | 1105 |    1     | `meT` -> `T`              | drop N-methyl on Thr                      |
| Wang     | side_chain  | 1102 | 1100 |    5     | `T` -> `A`                | alpha-AA residue sub (Thr -> Ala)         |

(Position is 0-indexed into the `Sequence` list as stored in the edge's
`events` field.)

### Anatomy of the family_swap pair (Townsend 5595 vs 5590)

Both are head-to-tail cyclic heptamers (HELM `1:R1-7:R2`). Six of seven
positions are alpha-AAs; only position 4 (1-indexed in the residue
list) differs:

```
pos:   1     2      3      4         5     6       7
5595:  P    meA    meL    bHph      dP    Me_dL    F     <- beta-AA at pos 4
5590:  P    meA    meL    Bn_Gly    dP    Me_dL    F     <- peptoid at pos 4
                          ^^^^^^
                          side chain stays "benzyl"
                          backbone family flips beta -> peptoid
```

At position 4:

- `bHph`   = `–NH–CH2–CH(CH2C6H5)–CO–`   (beta-AA: extra CH2 in the backbone, benzyl on the beta-Calpha)
- `Bn_Gly` = `–N(CH2C6H5)–CH2–CO–`        (peptoid: benzyl on the nitrogen)

Same five heavy atoms in the side group (a benzyl), rearranged onto a
different backbone skeleton — that's what `family_swap` with
side-chain match means.

## Cross-source observations

- **`family_swap` at `dis=1` is exclusively a Townsend phenomenon**
  (beta <-> peptoid, benzyl-matched).
- **The peptoid <-> peptoid Nsub-swap axis is enumerated in the rule
  but never fires at `dis=1`** in any source: in Townsend the two
  peptoids (`Bn_Gly`, `Pr_Gly`) never share a position; in Wang and
  Furukawa there is only one peptoid in the variable-position vocabulary
  (`Sar`); Kelly and Naylor have no peptoid at all.
- **Furukawa flagged the 2x rule at `dis=1`** (mean `|delta_pampa|`:
  side_chain 0.51 vs D/L flip 0.19 -> 2.65x). Decision per the design
  doc: noted, escalation deferred — re-examine if Furukawa per-source
  training shows imbalance attributable to side-chain effects.

## Files

| file                                                            | content                                                                |
| --------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/<source>_pair_graph.pkl` | per-source pair graph: pandas DataFrame of edges (`dis <= 3`)          |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/<source>_pair_graph.log` | per-source totals (by-dis, by-n_pos_changed, by-zone, by-library-pair) |
| `scripts/data_analysis/build_<source>_pair_graph.py`            | builds the graph from `CycPeptMPDB-4D.csv` per the distance rule       |
| `docs/design/peptide-pair-distance.md`                          | the distance rule (residue classification, axis definitions, examples) |

Edge schema (columns of `<source>_pair_graph.pkl`):

`id_i, id_j, dis, n_pos_changed, events, pampa_i, pampa_j, pampa_diff,
zone, helm_connectivity, library_i, library_j`. The `events` column is
a list of dicts `{"pos": i, "axes": [...], "from_token": ...,
"to_token": ...}` giving the per-position breakdown of axes that
changed (used to derive the `dis=1` axis tally above).

## See also

- [`../design/peptide-pair-distance.md`](../design/peptide-pair-distance.md) — distance rule and per-source dist=1 PAMPA-effect statistics
- [`matched-molecular-pair-data-summary.md`](matched-molecular-pair-data-summary.md) — legacy 7-category Hamming-1 view (`<source>_pairs.pkl`)
- Per-source data summaries (scaffold, monomer vocabulary, library structure):
  [`kelly-summary.md`](kelly-summary.md),
  [`townsend-summary.md`](townsend-summary.md),
  [`furukawa-summary.md`](furukawa-summary.md),
  [`wang-summary.md`](wang-summary.md),
  [`naylor-summary.md`](naylor-summary.md)
