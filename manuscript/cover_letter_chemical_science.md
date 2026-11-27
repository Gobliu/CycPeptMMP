Dear Executive Editor,

We are pleased to submit our manuscript entitled “Pairwise learning of cyclic peptide membrane permeability on a matched-molecular-pair graph” for consideration as an Edge Article in Chemical Science.

Cyclic peptides can target intracellular protein–protein interactions that are difficult to engage with small molecules, but poor membrane permeability often limits their therapeutic use. Many deep learning models for cyclic peptide permeability use CycPeptMPDB, a curated dataset of permeability measurements from 56 publications.

Most models predict the permeability of individual peptides (single mode) without accounting for systematic differences between laboratories. Pair mode predicts the permeability difference between two matched peptides from the same publication. If a laboratory’s calibration shifts both log permeability values by the same amount, their difference is unchanged. Constructing matched molecular pairs (MMPs) for cyclic peptides remains challenging because conventional matching rules do not capture modifications within the macrocyclic backbone.

We constructed an MMP graph of 5,674 peptides from seven publication sources using four types of modification common in peptide chemistry (N-methylation, D/L stereochemical flips, sidechain swaps, and mainchain swaps). We compared single mode and pair mode on five graph neural network backbones across ten random splits. For pair training, we sampled peptides uniformly before selecting a matched partner so that each source contributed in proportion to its peptide count. Both modes used a leaky censored loss to retain measurements outside our predefined permeability bounds.

Pair mode predicted permeability changes more accurately in four of the five sources with fewer than 1,000 peptides. Wang was the exception. In that source, 39% of peptides had no analogue differing by a single modification. Across the smaller sources, pair mode’s advantage was greatest when the two peptides differed by just one modification. Single mode predicted permeability changes more accurately on the two largest sources. For one of these (Kelly), averaging estimates from several matched peptides of known permeability gave pair mode more accurate predictions of individual peptide permeability across all five backbones.

We believe this work will interest Chemical Science readers working in medicinal chemistry, peptide therapeutics, and AI for drug discovery. When chemists choose the next analogue to synthesise, they often want to know how one modification will change a lead peptide’s permeability. Our comparison shows when pairwise predictions can guide that decision across peptide series drawn from different publications.

A preprint of this work is available on ChemRxiv. We confirm that the manuscript has not been published in a peer-reviewed journal and is not under consideration elsewhere, that all authors have read and approved it, and that there are no competing interests to declare.

We thank you for considering our work and look forward to your feedback.

Sincerely,
Wei Liu, on behalf of all authors
Bioinformatics Institute, Agency for Science, Technology and Research
30 Biopolis Street, Singapore 138671
