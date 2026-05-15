# Length-6 sources in CycPeptMPDB — summary, duplicates, chemistry overlap

A consolidated reference for cyclic peptide sources at `Monomer_Length == 6`
in CycPeptMPDB, used by the cross-source bias-cancellation experimental
plan (`docs/design/cross-source-bias-cancellation-plan.md`). Covers
per-source peptide counts and assays, intra-source duplicate handling
(SUI-collapsed), the 9 length-6 cross-source duplicates that anchor the
lab-bias measurement, and the chemistry-overlap matrices needed to
disentangle lab bias from chemistry generalisation.

Last updated: 2026-05-12.

---

## 1. Data sources

Two snapshots of CycPeptMPDB are referenced in this doc:

- `data/CycPeptMPDB_Peptide_All.csv` -- Mar 25 2026 dump, all lengths,
  36 PAMPA-bearing sources, 6,941 PAMPA-bearing rows
- `data/CycPeptMPDB_Peptide_Length_6.csv` -- May 8 2026 dump, length-6
  only, adds 3 newer sources not in the Mar 25 file (Ghosh-2023,
  Bergeron-2024, Otani-2024 -- only Ghosh has length-6 mass: 19 peptides)

The counts below come from the **May 8 length-6 dump** unless noted
otherwise.

---

## 2. Length-6 source inventory

All 22 sources reporting at least one length-6 PAMPA value. "Co-assays"
column shows when PAMPA is co-measured with Caco2/RRCK/MDCK.

```
┌────────────────────────────────┬──────┬──────────────────────────────────┐
│ Source                         │   n  │ Assay tags                       │
├────────────────────────────────┼──────┼──────────────────────────────────┤
│ 2020_Townsend                  │ 1063 │ PAMPA                            │
│ 2016_Furukawa                  │  688 │ PAMPA (8 also Caco2)             │
│ 2015_Wang                      │   62 │ PAMPA + Caco2                    │
│ 2018_Naylor                    │   54 │ PAMPA + RRCK (9 RRCK-only)       │
│ 2022_Taechalertpaisarn         │   52 │ PAMPA (5 also Caco2)             │
│ 2023_Ghosh                     │   19 │ PAMPA (12 also Caco2)            │
│ 2021_Golosov                   │   19 │ PAMPA (7 also RRCK)              │
│ 2015_Bockus_2                  │   17 │ PAMPA + Caco2                    │
│ 2015_Bockus_1                  │   15 │ PAMPA (10 also RRCK)             │
│ 2015_Ahlbach                   │   13 │ PAMPA                            │
│ 2020_Hosono                    │   11 │ PAMPA                            │
│ 2015_Marelli                   │   10 │ PAMPA + Caco2                    │
│ 2022_Bhardwaj                  │   10 │ PAMPA                            │
│ 2006_Rezai_1                   │    9 │ PAMPA                            │
│ 2019_Ono                       │    8 │ PAMPA                            │
│ 2006_Rezai_2                   │    7 │ PAMPA                            │
│ 2022_Tamura                    │    7 │ PAMPA                            │
│ 2016_Frost                     │    5 │ PAMPA                            │
│ 2015_Nielsen                   │    3 │ PAMPA                            │
│ 2015_Lewis                     │    2 │ PAMPA + MDCK                     │
│ 2016_Hickey                    │    2 │ PAMPA                            │
│ 2022_Saunders                  │    1 │ PAMPA                            │
└────────────────────────────────┴──────┴──────────────────────────────────┘
Total: 2,077 PAMPA-bearing peptides
```

In addition, 7 length-6 sources report non-PAMPA assays only (Hewitt,
Rand, Boehm, Schwochert-2015, Schwochert-2016, White, Nielsen-2014;
total 90 peptides, all RRCK/Caco2/MDCK). These are excluded from the
PAMPA experimental pool.

---

## 3. Experimental pool (>= 10 PAMPA peptides at length-6)

The bias-cancellation experimental pool selects sources with at least
10 length-6 PAMPA peptides. This gives 12 sources / 2,014 peptides
(after SUI dedup, 1,994 -- see Section 4):

```
┌────────────────────────────────┬──────┬────────┬───────────────────────┐
│ Source                         │   n  │   %    │ Role                  │
├────────────────────────────────┼──────┼────────┼───────────────────────┤
│ 2020_Townsend                  │ 1063 │ 52.78  │ big training anchor   │
│ 2016_Furukawa                  │  688 │ 34.16  │ big training anchor   │
│ 2015_Wang                      │   62 │  3.08  │ target-lab candidate  │
│ 2018_Naylor                    │   54 │  2.68  │ target-lab candidate  │
│ 2022_Taechalertpaisarn         │   52 │  2.58  │ target-lab candidate  │
│ 2021_Golosov                   │   19 │  0.94  │ small lab             │
│ 2015_Bockus_2                  │   17 │  0.84  │ small lab             │
│ 2015_Bockus_1                  │   15 │  0.74  │ small lab             │
│ 2015_Ahlbach                   │   13 │  0.65  │ small lab             │
│ 2020_Hosono                    │   11 │  0.55  │ small lab             │
│ 2015_Marelli                   │   10 │  0.50  │ small lab             │
│ 2022_Bhardwaj                  │   10 │  0.50  │ small lab             │
└────────────────────────────────┴──────┴────────┴───────────────────────┘
Total: 2,014 peptides (pre-dedup)
```

Excluded from the pool (length-6 PAMPA but n < 10): Rezai_1 9,
Ono 8, Rezai_2 7, Tamura 7, Frost 5, Nielsen 3, Lewis 2, Hickey 2,
Saunders 1.

Ghosh-2023 (19 peptides) is **not yet** in the pool because it isn't
in the older Mar-25 All CSV the rest of the pipeline reads from. A
fresh CycPeptMPDB pull is needed to include it.

---

## 4. Intra-source duplicates (same Structurally_Unique_ID)

Within-source duplicate sequences exist where one peptide was tested
twice with slightly different PAMPA values (independent measurements
of identical chemistry). Handling rule across all sources:
**collapse to one row per SUI, PAMPA = mean of the group**, keep the
lowest CycPeptMPDB_ID as the canonical row identifier.

```
┌────────────────────────────────┬─────────┬──────┬───────────────────────┐
│ Source                         │ # SUIs  │ rows │ Effective n post-dedup│
├────────────────────────────────┼─────────┼──────┼───────────────────────┤
│ 2016_Furukawa                  │   18    │  36  │  688 - 18 = 670       │
│ 2022_Taechalertpaisarn         │    2    │   4  │   52 -  2 =  50       │
│ other 10 pool sources          │   TBD   │ TBD  │  TBD                  │
└────────────────────────────────┴─────────┴──────┴───────────────────────┘
```

**Furukawa**: 18 SUI groups, 36 rows total -- documented in
`docs/data-analysis/duplicated-peptides.md`. Origin: Library 1 -
Library 2 overlap in the original publication. Already collapsed in
the 5-source post-WuXi pipeline.

**Taechalertpaisarn**: 2 SUI groups, found 2026-05-11 when building
the length-6 pair graph:

```
┌────────┬─────────────┬─────────────────┬──────────┬──────────────────┐
│  SUI   │ Name        │ IDs             │ PAMPA    │ Mean (post-fix)  │
├────────┼─────────────┼─────────────────┼──────────┼──────────────────┤
│ 7401   │ ID.3-Pye2   │ 7401, 7411      │ -5.84,   │ -5.865           │
│        │             │                 │  -5.89   │                  │
│ 7402   │ ID.3-Pye3   │ 7402, 7426      │ -6.64,   │ -6.670           │
│        │             │                 │  -6.70   │                  │
└────────┴─────────────┴─────────────────┴──────────┴──────────────────┘
```

PAMPA spread ~0.05 log within each group -- well below the 0.55 log
inter-lab std (Section 6).

**Other 10 sources**: not yet audited at the SUI level. Will fill in as
each new pair graph is built (Wang exists; Naylor, Bockus_1/2, Ahlbach,
Bhardwaj, Hosono, Marelli, Golosov still to build).

---

## 5. Cross-source duplicates at length-6

9 peptides (Structurally_Unique_IDs) are measured by 2+ different
sources, giving 26 total peptide-lab observations across 11 distinct
labs. These are the held-out test set for the option-1 (real-data)
diagnostic in `cross-source-bias-cancellation-plan.md`.

```
┌──────┬─────────────┬────┬──────┬──────────────────────────────────────────────┐
│  SUI │ Name        │ N_L│ Range│ Lab measurements (lab=PAMPA)                 │
├──────┼─────────────┼────┼──────┼──────────────────────────────────────────────┤
│   25 │ 1NMe3       │  7 │ 2.00 │ Bockus_1=-5.52, Lewis=-4.50, Marelli=-4.40,  │
│      │             │    │      │ Nielsen=-6.00, Wang=-6.24, Hickey=-6.40,     │
│      │             │    │      │ Naylor=-5.52                                 │
│   10 │ compound.9  │  5 │ 2.46 │ Rezai_1=-8.10, Lewis=-6.55, Wang=-5.91,      │
│      │             │    │      │ Naylor=-5.64, Hosono=-6.52                   │
│    2 │ compound.1  │  2 │ 0.74 │ Rezai_1=-6.20, Wang=-5.46                    │
│    5 │ compound.4  │  2 │ 1.41 │ Rezai_1=-7.20, Wang=-5.79                    │
│    9 │ compound.8  │  2 │ 1.14 │ Rezai_1=-8.10, Wang=-6.96                    │
│ 1050 │ Compound.6  │  2 │ 0.11 │ Wang=-6.11, Hosono=-6.22                     │
│ 1051 │ Compound.7  │  2 │ 0.46 │ Wang=-6.12, Hosono=-5.66                     │
│ 1052 │ Compound.8  │  2 │ 0.11 │ Wang=-5.89, Hosono=-6.00                     │
│ 1129 │ Compound.28 │  2 │ 1.94 │ Frost=-5.81, Saunders=-7.75                  │
└──────┴─────────────┴────┴──────┴──────────────────────────────────────────────┘
N_L = number of labs reporting the peptide; Range = max PAMPA - min PAMPA in log units.
```

Lab participation across the 9 length-6 duplicates:

```
┌──────────────┬─────────────┐
│ Lab          │ # duplicates│
├──────────────┼─────────────┤
│ Wang         │      7      │
│ Hosono       │      4      │
│ Rezai_1      │      4      │
│ Naylor       │      2      │
│ Lewis        │      2      │
│ Bockus_1     │      1      │
│ Marelli      │      1      │
│ Nielsen      │      1      │
│ Hickey       │      1      │
│ Frost        │      1      │
│ Saunders     │      1      │
└──────────────┴─────────────┘
```

**Structural limitation for the bias-cancellation experiment**: neither
Furukawa-2016 nor Townsend-2020 (the two big training anchors) measure
any of these 9 peptides. The duplicate-based diagnostic tests
cross-small-lab consistency, not big-anchor dominance. Big-anchor
dominance is the job of the synthetic-bias ablation in
`cross-source-bias-cancellation-plan.md` Experiment B.

---

## 6. Pre-experiment lab-bias measurement

Computed on the broader 19 cross-source PAMPA duplicates in CycPeptMPDB
(both length-6 and other lengths -- length-11 contributes 8 peptides,
mostly Cyclosporine A and CSA variants; length-4 / length-5 contribute
1 each):

```
┌────────────────────────────────────────┬───────────────┐
│ Quantity                               │ value         │
├────────────────────────────────────────┼───────────────┤
│ # cross-source duplicates              │ 19            │
│ Median PAMPA std across labs           │ 0.55 log      │
│ Median PAMPA range across labs         │ 1.08 log      │
│ 90th-percentile std                    │ 1.08 log      │
│ Max range observed                     │ 2.46 log      │
│ Pair-graph R2_test/MAE (Kelly only)    │ ~0.18 log     │
│ Inter-lab std / model MAE ratio        │ ~3x           │
└────────────────────────────────────────┴───────────────┘
```

Headline: same peptide measured by 2-7 different labs differs by
median 0.55 log std, roughly 3x the prediction error of the pair-graph
model on Kelly. Lab bias dominates the noise floor for any
single-peptide approach.

For the length-6 subset alone (9 peptides), the same headline holds at
comparable magnitudes (1NMe3 spread 2.00 log across 7 labs;
compound.9 spread 2.46 log across 5 labs).

---

## 7. Chemistry overlap (atom types, monomers, Murcko scaffolds)

Three layers of chemistry comparison between Furukawa-2016 (the
specialty-chemistry training anchor) and the 10 small length-6 labs
in the experimental pool.

### 7.1 Atom-type compatibility

Furukawa-2016 SMILES alphabet at length-6: C, H, N, O, plus trace Cl
(40 occurrences across 688 SMILES). All 10 small labs use a subset
of this alphabet, with 2 exceptions:

```
┌────────────────────────────────┬──────────────────────────────┐
│ Source                         │ OOD atoms vs Furukawa        │
├────────────────────────────────┼──────────────────────────────┤
│ 2015_Bockus_2                  │ + S (17 SMILES) -- thio      │
│ 2021_Golosov                   │ + S (19 SMILES) -- thio      │
│ other 8 small labs             │ (compatible)                 │
└────────────────────────────────┴──────────────────────────────┘
```

So 8/10 small labs are atom-type compatible with Furukawa; Bockus_2
and Golosov introduce sulfur (likely thioether cyclisation or
cysteine/methionine bridges).

### 7.2 Monomer-name alphabet overlap

Monomer names are descriptive labels (e.g. `meL`, `Pye`, `dCha`) that
the chemprop2d backbone never sees -- chemprop encodes SMILES at the
atom-bond graph level. Monomer-name overlap is therefore a cosmetic
signal, not a transferability metric. Recorded for context:

```
┌────────────────────────────────┬───────┬─────────┬─────────────┐
│ Source                         │ |S|   │ shared  │ shared%     │
├────────────────────────────────┼───────┼─────────┼─────────────┤
│ 2015_Ahlbach                   │  17   │    3    │  17.6%      │
│ 2015_Bockus_1                  │  10   │    5    │  50.0%      │
│ 2015_Bockus_2                  │  14   │    4    │  28.6%      │
│ 2015_Marelli                   │  22   │   10    │  45.5%      │
│ 2015_Wang                      │  29   │   10    │  34.5%      │
│ 2018_Naylor                    │  22   │    8    │  36.4%      │
│ 2020_Hosono                    │  10   │    5    │  50.0%      │
│ 2021_Golosov                   │   8   │    4    │  50.0%      │
│ 2022_Bhardwaj                  │  13   │    7    │  53.8%      │
│ 2022_Taechalertpaisarn         │  17   │    6    │  35.3%      │
└────────────────────────────────┴───────┴─────────┴─────────────┘
|S| = small source alphabet size; shared = |source ∩ Furukawa|.
```

Furukawa has 32 unique monomers. Lowest overlap is Ahlbach
(17.6% -- most peptides have 1 of 6 monomers in Furukawa's alphabet,
i.e. ~5/6 OOD by name). Highest is Bhardwaj (53.8%).

### 7.3 Murcko scaffold overlap (macrocycle ring system)

The macrocycle ring system is the cyclisation motif. Scaffold-level
overlap measures whether the lab uses the same kind of macrocycle
geometry as Furukawa.

```
┌────────────────────────────────┬───────────────┬───────────────┐
│ Source                         │ # scaffolds   │ shared w/Furu │
├────────────────────────────────┼───────────────┼───────────────┤
│ Furukawa-2016 (reference)      │  213          │  --           │
│ 2015_Ahlbach                   │    3          │   0 (0%)      │
│ 2015_Bockus_1                  │    4          │   0 (0%)      │
│ 2015_Bockus_2                  │    1          │   0 (0%)      │
│ 2015_Marelli                   │    5          │   0 (0%)      │
│ 2015_Wang                      │   21          │   0 (0%)      │
│ 2018_Naylor                    │    8          │   1 (12%)     │
│ 2020_Hosono                    │    6          │   0 (0%)      │
│ 2021_Golosov                   │    7          │   0 (0%)      │
│ 2022_Bhardwaj                  │    5          │   0 (0%)      │
│ 2022_Taechalertpaisarn         │   23          │   1 (4%)      │
└────────────────────────────────┴───────────────┴───────────────┘
```

8 of 10 small labs share **zero** Murcko scaffolds with Furukawa.
Naylor and Taechalertpaisarn share 1 each (12% and 4% of their
respective scaffold counts). Each lab uses its own macrocyclisation
chemistry.

### 7.4 Townsend vs Furukawa

The two big anchors are themselves disjoint at the scaffold level:

```
┌────────────────────────────────────┬─────────────────┐
│ Furukawa-2016 unique scaffolds     │ 213             │
│ Townsend-2020 unique scaffolds     │  39             │
│ Shared scaffolds                   │   3  (1.4%)     │
│ Monomer-name overlap               │  11/32  (34%)   │
│ PAMPA mean Townsend - Furukawa     │ +0.43 log       │
│   (chemistry-confounded, NOT lab)  │                 │
└────────────────────────────────────┴─────────────────┘
```

**Important**: the 0.43 log PAMPA mean shift between Townsend and
Furukawa is **not a clean lab-bias measurement** -- the two labs have
disjoint chemistry (1.4% scaffold overlap), so the shift conflates
lab calibration with intrinsic chemistry-driven permeability. The only
clean lab-bias measurement is the 0.55 log std on cross-source
duplicates (Section 6).

---

## 8. Implications for the bias-cancellation experiment

1. The 12-source pool has two scale-distinct training anchors
   (Townsend + Furukawa) plus 10 small labs at 10-62 peptides each.
   This forces single-peptide models to reconcile two big-source
   scales, which pair-graph avoids by construction (within-source Delta_y
   supervision).
2. The 9 length-6 cross-source duplicates are a held-out diagnostic
   for the option-1 lab-invariance test, but they only cover small
   labs -- not the big-anchor dominance question.
3. Scaffold-level OOD is the dominant chemistry-generalisation issue
   (8/10 small labs share 0 scaffolds with Furukawa). This means
   single-peptide failure on small labs combines lab bias with
   genuine OOD chemistry, and the two effects must be disentangled
   via the source-as-feature ablation in
   `cross-source-bias-cancellation-plan.md` Experiment C.

---

## 9. Cross-references

- `docs/design/cross-source-bias-cancellation-plan.md` -- experimental
  plan that consumes this summary
- `docs/data-analysis/duplicated-peptides.md` -- the prior 5-source
  duplicate analysis (Furukawa within-source + Naylor-Wang cross-source)
- `docs/design/peptide-pair-distance.md` -- 4-axis distance rule used
  for per-source pair-graph construction
- `docs/data-analysis/peptide-pair-graph-summary.md` -- existing
  per-source edge statistics (5-source pool)
- `papers/jm2c00010_si_001.pdf` -- Taechalertpaisarn 2022 SI
  documenting the Pye / Asn(Pyr) specialty chemistry
- `scripts/data_analysis/build_taechalertpaisarn_pair_graph.py` --
  newest pair-graph builder following this dedup convention
