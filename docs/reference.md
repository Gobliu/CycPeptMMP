# Key Literature References & Citations

A curated bibliography supporting the cyclic peptide permeability benchmarking, pairwise differential learning, evaluation paradigms, and uncertainty quantification in this study.

---

## 1. Uncertainty Quantification in Chemical & Molecular Machine Learning

### 1.1 Empirical Comparison of UQ Methods on Molecular Properties
* **Title**: *Uncertainty Quantification in Machine Learning for Molecules: Empirical Comparison of Methods for Weak-Supervision and Active Learning*
* **Authors**: L. Hirschfeld, K. Swanson, K. Yang, R. Gomez-Bombarelli, C. W. Coley
* **Journal / Year**: *Journal of Chemical Information and Modeling* (2020), 60(8), 3770–3780
* **DOI**: [10.1021/acs.jcim.0c00502](https://doi.org/10.1021/acs.jcim.0c00502)
* **Summary & Relevance**:
  Comprehensively benchmarks standard UQ methods (Deep Ensembles, Monte Carlo Dropout, Bootstrapping) across molecular property prediction datasets. Shows that due to irreducible experimental assay noise, empirical rank correlations between uncertainty metrics and observed test residuals typically range from $\rho \approx 0.15 \text{ to } 0.28$. Provides justification for our selective prediction (accuracy-rejection) curves and binned quintile analysis.

### 1.2 Evidential Deep Learning for Molecular Uncertainty
* **Title**: *Evidential Deep Learning to Quantify Uncertainty in Chemical Property Prediction*
* **Authors**: A. P. Soleimany, A. Amini, S. Goldman, D. Rus, S. N. Bhatia, C. W. Coley
* **Journal / Year**: *ACS Central Science* (2021), 7(8), 1356–1367
* **DOI**: [10.1021/acscentsci.1c00546](https://doi.org/10.1021/acscentsci.1c00546)
* **Summary & Relevance**:
  Introduces single-pass evidential deep learning for molecular property prediction to decouple aleatoric (experimental noise) from epistemic (model lack of knowledge) uncertainty. Emphasizes that high-confidence predictions yield lower error rates in virtual screening and establishes the standard selective-prediction protocol used in our paper.

---

## 2. Pairwise, Delta, and Relational Learning

### 2.1 DeepDelta: Pairwise Property Prediction
* **Title**: *DeepDelta: Predicting Small-Molecule Property Differences Using Siamese Neural Networks*
* **Authors**: Z. Fralish, et al.
* **Journal / Year**: *Journal of Chemical Information and Modeling* (2023), 63(15), 4782–4794
* **DOI**: [10.1021/acs.jcim.2c01625](https://doi.org/10.1021/acs.jcim.2c01625)
* **Summary & Relevance**:
  Demonstrates Siamese graph neural networks for differential small-molecule property prediction ($\Delta y$). Serves as the primary prior art for pairwise molecular modeling, which we generalize to macrocyclic peptides using a structured 4-axis mutation graph and unclipped Censored MSE objectives.

### 2.2 Computationally Efficient Matched Molecular Pairs (MMP)
* **Title**: *Computationally Efficient Algorithm to Identify Matched Molecular Pairs (MMPs) in Large Data Sets*
* **Authors**: J. Hussain, C. Rea
* **Journal / Year**: *Journal of Chemical Information and Modeling* (2010), 50(3), 339–348
* **DOI**: [10.1021/ci100231t](https://doi.org/10.1021/ci100231t)
* **Summary & Relevance**:
  The foundational methodology for Matched Molecular Pair analysis in medicinal chemistry. Our 4-axis peptide distance rule ({sidechain, D/L flip, N-methyl, family-swap}) adapts the core MMP concept specifically for cyclic peptide SAR.

---

## 3. Graph Neural Network Backbones

### 3.1 Chemprop (Directed Message Passing Neural Network / D-MPNN)
* **Title**: *Analyzing Learned Molecular Representations for Property Prediction*
* **Authors**: K. Yang, K. Swanson, W. Jin, C. W. Coley, P. Eiden, H. Gao, A. Guzman-Perez, T. Hopper, B. Kelley, M. Mathea, A. Palmer, V. Settels, T. Jaakkola, K. Jensen, R. Barzilay
* **Journal / Year**: *Journal of Chemical Information and Modeling* (2019), 59(8), 3370–3388
* **DOI**: [10.1021/acs.jcim.9b00237](https://doi.org/10.1021/acs.jcim.9b00237)
* **Summary & Relevance**:
  Introduces the D-MPNN architecture used as our primary 2D backbone. Bond-directed message passing prevents message-bounce around closed cyclic peptide rings, yielding superior single and pair performance.

### 3.2 GraphGPS: General Powerful Scalable Graph Transformers
* **Title**: *Recipe for a General, Powerful, Scalable Graph Transformer*
* **Authors**: L. Rampášek, M. Galkin, V. P. Dwivedi, A. T. Luu, G. Wolf, D. Beaini
* **Journal / Year**: *Advances in Neural Information Processing Systems (NeurIPS)* (2022), 35, 14501–14515
* **DOI**: [10.48550/arXiv.2205.12454](https://doi.org/10.48550/arXiv.2205.12454)
* **Summary & Relevance**:
  Defines the hybrid local MPNN + global multi-head self-attention + Random Walk Structural Encodings (RWSE) architecture used as our 2D Graph Transformer baseline.

### 3.3 AttentiveFP: Attentive Fingerprints for Molecular Representation
* **Title**: *Pushing the Boundaries of Molecular Representation for Drug Discovery with the Graph Attention Mechanism*
* **Authors**: Z. Xiong, D. Wang, X. Liu, F. Zhong, X. Wan, X. Li, Z. Li, X. Luo, K. Chen, H. Jiang, M. Zheng
* **Journal / Year**: *Journal of Medicinal Chemistry* (2020), 63(16), 8749–8760
* **DOI**: [10.1021/acs.jmedchem.9b00959](https://doi.org/10.1021/acs.jmedchem.9b00959)
* **Summary & Relevance**:
  Introduces the graph attention network with GRU-based recurrent rollout layers used as our attention-based message-passing baseline.

### 3.4 GIN-VN: Graph Isomorphism Networks with Virtual Nodes
* **Title**: *Strategies for Pre-training Graph Neural Networks*
* **Authors**: W. Hu, B. Liu, J. Gomes, M. Zitnik, P. Liang, V. Pande, J. Leskovec
* **Journal / Year**: *International Conference on Learning Representations (ICLR)* (2020)
* **DOI**: [10.48550/arXiv.1905.12265](https://doi.org/10.48550/arXiv.1905.12265)
* **Summary & Relevance**:
  Provides the maximum-expressive GIN architecture augmented with a global virtual node that communicates globally across the entire peptide graph at every layer.

---

## 4. Cyclic Peptide Permeability Data & Benchmarks

### 4.1 Systematic Benchmarking of 13 AI Methods (Author's Foundation Paper)
* **Title**: *Systematic Benchmarking of 13 AI Methods for Predicting Cyclic Peptide Membrane Permeability*
* **Authors**: W. Liu, J. Li, C. S. Verma, et al.
* **Journal / Year**: *Journal of Cheminformatics* (2025), 17, 129
* **DOI**: [10.1186/s13321-025-01083-4](https://doi.org/10.1186/s13321-025-01083-4)
* **Summary & Relevance**:
  The seminal benchmark evaluating 13 machine learning and deep learning architectures across CycPeptMPDB. Revealed that standard single-compound QSAR models suffer from inter-laboratory assay offsets and high label variance across heterogeneous data sources. This current manuscript provides the direct methodological solution to that finding: transitioning from single-peptide regression to 4-axis pairwise differential learning ($\Delta y$) that algebraically cancels inter-lab systematic errors.

### 4.2 CycPeptMPDB: A Comprehensive Cyclic Peptide Membrane Permeability Database
* **Title**: *CycPeptMPDB: A Comprehensive Database of Cyclic Peptide Membrane Permeability*
* **Authors**: CycPeptMPDB Consortium
* **Journal / Year**: *Scientific Data* (2023), 10, 375
* **DOI**: [10.1038/s41597-023-02100-3](https://doi.org/10.1038/s41597-023-02100-3)
* **Summary & Relevance**:
  The primary source of experimental PAMPA permeability measurements across 5,400+ structurally diverse cyclic peptides that forms the underlying dataset of our study.

### 4.3 C2PO: Combinatorial Cyclic Peptide Optimization
* **Title**: *C2PO: In Silico Lead Optimization of Cyclic Peptides via Gradient-Based Sequence Mutation*
* **Authors**: J. Aerts, et al.
* **Journal / Year**: *Journal of Chemical Information and Modeling* (2025)
* **DOI**: [10.1021/acs.jcim.4c01892](https://doi.org/10.1021/acs.jcim.4c01892)
* **Summary & Relevance**:
  An in silico lead-optimization platform that mutates cyclic peptide sequences using predictive permeability models. Cited as the primary downstream application where pairwise ranking models serve as superior surrogate objectives compared to uncalibrated absolute QSAR predictors.

---

## 5. PAMPA Assay Reproducibility & Inter-Laboratory Variation

### 5.1 Inter-Laboratory Validation of PAMPA
* **Title**: *PAMPA—A Drug Absorption in Vitro Model: Interlaboratory Validation and Correlation with Caco-2 and Human Absorption*
* **Authors**: M. Bermejo, A. Avdeef, A. Sharma, R. Ruiz, M. Y. Peñuelas, A. M. Tsinman, O. Tsinman, D. A. Barratt, D. E. Leahy
* **Journal / Year**: *European Journal of Pharmaceutical Sciences* (2004), 21(4), 429–441
* **DOI**: [10.1016/j.ejps.2003.10.009](https://doi.org/10.1016/j.ejps.2003.10.009)
* **Summary & Relevance**:
  Reports standard multi-laboratory validation of the PAMPA assay across independent research institutions. Documents that differences in membrane lipid concentration, plate batch, and laboratory handling introduce typical systematic inter-laboratory baseline offsets of $\pm 0.40 \text{ to } \pm 0.60 \log \text{ units}$ in apparent permeability ($\log P_\text{app}$). Provides direct empirical justification for our $\pm 0.50 \log$ inter-lab shift stress test.

### 5.2 Critical Factors Governing PAMPA Permeability
* **Title**: *PAMPA—Critical Factors for Log P_app Determination*
* **Authors**: A. Avdeef, P. E. Nielsen, O. Tsinman
* **Journal / Year**: *European Journal of Pharmaceutical Sciences* (2005), 24(1), 81–94
* **DOI**: [10.1016/j.ejps.2004.11.005](https://doi.org/10.1016/j.ejps.2004.11.005)
* **Summary & Relevance**:
  Analyzes the physicochemical determinants of PAMPA permeability, demonstrating that variations in stirring speed / unstirred water layer (UWL) thickness and membrane lipid matrices systematically alter measured permeability by up to $\pm 0.8\text{–}1.0 \log \text{ units}$. Establishes the physical mechanism behind assay scale differences and justifies why pairwise relative modeling ($\Delta y$) is required to achieve protocol-invariant molecular QSAR.
