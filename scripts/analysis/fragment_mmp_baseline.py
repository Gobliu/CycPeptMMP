"""Fragment-based matched molecular pairs on the cyclic peptide benchmark.

The standard way to find matched pairs at scale (Hussain and Rees) cuts each
molecule at acyclic single bonds, indexes the result as core plus the removed
fragment, and calls two molecules a matched pair when they share a core and
differ in one fragment. This script runs that procedure over the 7-source
benchmark with RDKit's MMPA fragmenter and answers two questions:

  coverage    how many pairs it finds, and how many of the 4-axis mutation
              graph's pairs it recovers
  stereo      how many D/L-flip pairs survive, with stereochemistry kept and
              with it stripped, as the common pipelines do before fragmenting

Both numbers are descriptive: no model is trained.
"""

import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMMPA

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SPLIT_CSV = _REPO_ROOT / "data" / "CycPeptMPDB-4D_7sources.csv"
GRAPH_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")


def compare_fragment_mmp(max_cuts: int, max_variable_ratio: float, keep_stereo: bool) -> None:
    """Fragment every peptide, pair by shared core, and score against the graph."""
    RDLogger.DisableLog("rdApp.*")
    peptides = pd.read_csv(SPLIT_CSV)
    source_of = dict(zip(peptides["CycPeptMPDB_ID"], peptides["Source"]))

    started = time.time()
    core_index = build_core_index(peptides, max_cuts, max_variable_ratio, keep_stereo)
    fragment_pairs = pairs_from_index(core_index, source_of)
    graph_pairs, stereo_pairs = load_graph_pairs()

    recovered = fragment_pairs & graph_pairs
    print(f"\n=== max_cuts={max_cuts}, variable fragment <= {max_variable_ratio:.0%} of atoms, "
          f"stereochemistry {'kept' if keep_stereo else 'stripped'}  ({time.time() - started:.0f}s)")
    print(f"  cores indexed                  {len(core_index):>9,}")
    print(f"  fragment pairs, same source    {len(fragment_pairs):>9,}")
    print(f"  4-axis graph pairs             {len(graph_pairs):>9,}")
    print(f"  recovered by fragmentation     {len(recovered):>9,}  ({100 * len(recovered) / len(graph_pairs):.1f}% of the graph)")
    print(f"  proposed but not in the graph   {len(fragment_pairs - graph_pairs):>9,}")
    if stereo_pairs:
        hit = len(fragment_pairs & stereo_pairs)
        print(f"  single D/L-flip pairs recovered {hit:>9,} of {len(stereo_pairs):,} "
              f"({100 * hit / len(stereo_pairs):.1f}%)")


def build_core_index(peptides: pd.DataFrame, max_cuts: int, max_variable_ratio: float,
                     keep_stereo: bool) -> dict:
    """Map each core SMILES to {peptide id -> variable fragment}."""
    index: dict[str, dict[int, str]] = defaultdict(dict)
    for pid, smiles in zip(peptides["CycPeptMPDB_ID"], peptides["SMILES"]):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"peptide {pid} has an unparsable SMILES")
        if not keep_stereo:
            Chem.RemoveStereochemistry(mol)
        n_atoms = mol.GetNumHeavyAtoms()
        for core, chains in rdMMPA.FragmentMol(mol, maxCuts=max_cuts, resultsAsMols=False):
            # A single-cut fragmentation returns ('', 'A.B'); the core is then empty
            # and the pair of chains is the split, so skip those: a matched pair needs
            # one constant core and one variable part.
            if not core or not chains:
                continue
            variable = chains
            if variable.count("*") > max_cuts:
                continue
            if fragment_atom_count(variable) > max_variable_ratio * n_atoms:
                continue
            index[core][int(pid)] = variable
    return index


def pairs_from_index(core_index: dict, source_of: dict) -> set:
    """Unordered peptide pairs that share a core, differ in the variable part, same source."""
    pairs: set = set()
    for members in core_index.values():
        if len(members) < 2:
            continue
        for a, b in combinations(sorted(members), 2):
            if members[a] == members[b]:
                continue
            if source_of[a] != source_of[b]:
                continue
            pairs.add((a, b))
    return pairs


def load_graph_pairs() -> tuple:
    """All 4-axis graph pairs, and the subset that is a single D/L flip."""
    all_pairs: set = set()
    stereo: set = set()
    for pkl in sorted(GRAPH_DIR.glob("*_pair_graph.pkl")):
        edges = pd.read_pickle(pkl)
        for i, j, dis, events in zip(edges.id_i, edges.id_j, edges.dis, edges.events):
            key = (int(min(i, j)), int(max(i, j)))
            all_pairs.add(key)
            if dis == 1 and len(events) == 1 and events[0]["axes"] == ["stereo"]:
                stereo.add(key)
    return all_pairs, stereo


def fragment_atom_count(fragment_smiles: str) -> int:
    """Heavy atoms in a fragment SMILES, attachment points excluded."""
    mol = Chem.MolFromSmiles(fragment_smiles, sanitize=False)
    if mol is None:
        return 0
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)


if __name__ == "__main__":
    MAX_CUTS = 2
    MAX_VARIABLE_RATIO = 0.4
    KEEP_STEREO = True

    compare_fragment_mmp(MAX_CUTS, MAX_VARIABLE_RATIO, KEEP_STEREO)
