"""HELM string parsing, shared by the pair-graph build and the all-pairs sampler.

``scripts/preprocessing/pair_graph_builder.py`` uses the ring closure to decide
which peptides may be paired at all, and ``src/loaders/all_pairs_dataset.py``
uses it to group the training peptides the same way. Both import it from here,
so the two can never disagree on what counts as the same ring closure.
"""


def parse_helm_connectivity(helm: str) -> str:
    """Extract the bare ring closure from a HELM string.

    In ``PEPTIDE7067{...}$PEPTIDE7067,PEPTIDE7067,2:R3-10:R2$$$`` the block
    between the first and second ``$`` lists the connections, and its last
    comma-separated field, ``2:R3-10:R2``, is the closure. Each end reads
    ``position:attachment point``, with positions counted from 1 including
    any cap, and R1 = N-terminus, R2 = C-terminus, R3 = side chain. So
    ``1:R1-6:R2`` is a head-to-tail ring of six, and ``2:R3-10:R2`` is a
    lariat whose position-2 side chain closes onto the C-terminus of
    position 10.

    Assumes a single connection per peptide, which holds for every peptide
    in the 7-sources CSV.

    Raises:
        ValueError: The string has no connection block.
    """
    parts = helm.split("$")
    if len(parts) < 2:
        raise ValueError(f"no connectivity block in HELM: {helm}")
    return parts[1].split(",")[-1]
