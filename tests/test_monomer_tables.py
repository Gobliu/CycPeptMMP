"""Validate the seven monomer tables behind scripts/preprocessing/build_*_pair_graph.py.

Fast tests need no data: the tables must agree with each other on every
shared token, follow the token naming convention, and have well-formed axes.

The slow test derives every token's chemistry from the peptides' own SMILES
in the seven-source CSV and checks it against the tables, per token and per
source. It catches a wrong table entry and a token that means different
chemistry in different sources. It fails, rather than skips, when the CSV
is missing, the same way conftest.py treats a missing GPU.

How the derivation reads one cyclic peptide:
  * the backbone is the largest ring, oriented N-to-C by which neighbour
    follows each ring carbonyl carbon, then cut after every carbonyl into
    residue segments that start at the linkage heteroatom;
  * an amide-linked segment with one carbon between N and C=O is an alpha
    residue, with two a beta residue; a longer path whose N-adjacent carbon
    carries an exocyclic acyl group is an alpha residue whose side chain
    carries the ring on (the Faris thioether bridge); an ester-linked
    segment is the Kelly lactone threonine, whose N sits outside the ring;
  * residues hanging off such an exocyclic N are walked as a linear tail,
    ending at an acetyl cap;
  * per residue: side chain on the alpha carbon or, for an N-substituted
    glycine, on N; N-methyl from the N substituent; the side chain as the
    canonical SMILES of its atoms rooted at the attachment atom, tagged
    when it closes back onto its own N (proline); L/D from the CIP label
    together with whether the carboxyl or the side chain ranks higher, so
    cysteine-like residues are read correctly;
  * the residues are matched to the Sequence tokens using only the tokens
    themselves: equal tokens must get equal chemistry and different tokens
    different chemistry, plus the naming prefixes (d, me/Me_, _Gly, Sar,
    P, G, ac-). A tail fixes the order; otherwise every ring rotation is
    tried. A peptide left with several fitting rotations is resolved
    against the token chemistry established by all unambiguous peptides.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler

from src.data_paths import SPLIT_CSV

_BUILDERS_DIR = Path(__file__).resolve().parent.parent / "scripts" / "preprocessing"
sys.path.insert(0, str(_BUILDERS_DIR))
from pair_graph_builder import Residue  # noqa: E402

SOURCES = ("kelly", "townsend", "furukawa", "naylor", "wang", "faris", "taechalertpaisarn")
FAMILIES = ("alpha_aa", "peptoid", "beta_aa", "capping")
RING_TO_N_TAG = "|ring-to-N"


def load_builder_modules() -> dict[str, object]:
    """Import each build_<source>_pair_graph.py; the __main__ guard keeps them from building."""
    modules = {}
    for source in SOURCES:
        path = _BUILDERS_DIR / f"build_{source}_pair_graph.py"
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)
        modules[source] = module
    return modules


BUILDERS = load_builder_modules()
TABLES: dict[str, dict[str, Residue]] = {s: m.MONOMER_TABLE for s, m in BUILDERS.items()}
SOURCE_OF_LABEL = {m.SPEC.source_label: s for s, m in BUILDERS.items()}


# ---------------------------------------------------------------------------
# Fast tests: the tables against each other and against the naming convention
# ---------------------------------------------------------------------------
def test_shared_tokens_have_one_definition():
    definitions: dict[str, dict[str, Residue]] = defaultdict(dict)
    for source, table in TABLES.items():
        for token, residue in table.items():
            definitions[token][source] = residue
    conflicts = {
        token: by_source for token, by_source in definitions.items()
        if len(set(by_source.values())) > 1
    }
    assert conflicts == {}, f"tokens defined differently across tables: {conflicts}"


def test_token_names_match_their_axes():
    violations = []
    for source, table in TABLES.items():
        for token, r in table.items():
            if (token.startswith("d") or token.startswith("Me_d")) and r.stereo != "D":
                violations.append(f"{source}:{token} has a d prefix but stereo={r.stereo}")
            if (token.startswith("me") or token.startswith("Me_")) and r.n_methyl is not True:
                violations.append(f"{source}:{token} has an N-methyl prefix but n_methyl={r.n_methyl}")
            if (token.endswith("_Gly") or token == "Sar") and r.family != "peptoid":
                violations.append(f"{source}:{token} is an N-substituted glycine but family={r.family}")
            if token == "ac-" and r.family != "capping":
                violations.append(f"{source}:{token} is a cap but family={r.family}")
    assert violations == []


def test_axes_are_well_formed():
    violations = []
    for source, table in TABLES.items():
        for token, r in table.items():
            if r.family not in FAMILIES:
                violations.append(f"{source}:{token} family={r.family!r}")
            if r.stereo not in ("L", "D", None):
                violations.append(f"{source}:{token} stereo={r.stereo!r}")
            if r.n_methyl not in (True, False, None):
                violations.append(f"{source}:{token} n_methyl={r.n_methyl!r}")
            if r.family in ("peptoid", "capping") and (r.stereo is not None or r.n_methyl is not None):
                violations.append(f"{source}:{token} is {r.family} but carries stereo/N-methyl axes")
            if r.family == "alpha_aa" and r.n_methyl is None:
                violations.append(f"{source}:{token} is alpha_aa but the N-methyl axis is absent")
    assert violations == []


# ---------------------------------------------------------------------------
# Slow test: the tables against the peptides' own structures
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_tables_match_peptide_structures():
    assert SPLIT_CSV.name == "CycPeptMPDB-4D_7sources.csv" and SPLIT_CSV.exists(), (
        f"seven-source CSV not found; data_paths resolved SPLIT_CSV to {SPLIT_CSV}"
    )
    peptides = pd.read_csv(SPLIT_CSV)

    # token -> source -> Counter of derived signatures
    observed: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    ambiguous = []
    for row in peptides.itertuples(index=False):
        source = SOURCE_OF_LABEL[row.Source]
        tokens = ast.literal_eval(row.Sequence)
        candidates = derive_residues(row.SMILES, tokens)
        if len(candidates) > 1:
            ambiguous.append((row.CycPeptMPDB_ID, source, tokens, candidates))
            continue
        for token, residue in zip(tokens, candidates[0]):
            observed[token][source][residue] += 1

    # 1. one token, one chemistry, in every source that uses it
    inconsistent = {
        token: {source: dict(counts) for source, counts in by_source.items()}
        for token, by_source in observed.items()
        if len({sig for counts in by_source.values() for sig in counts}) > 1
    }
    assert inconsistent == {}, f"tokens whose derived chemistry varies: {inconsistent}"
    derived_of = {token: next(iter(next(iter(by_source.values())))) for token, by_source in observed.items()}

    # Rotationally ambiguous peptides: exactly one candidate must agree with
    # the chemistry every other peptide has pinned to those tokens.
    unresolved = []
    for peptide_id, source, tokens, candidates in ambiguous:
        fits = [c for c in candidates if all(derived_of[t] == r for t, r in zip(tokens, c))]
        if len(fits) != 1:
            unresolved.append((peptide_id, tokens, len(fits)))
        else:
            for token, residue in zip(tokens, fits[0]):
                observed[token][source][residue] += 1
    assert unresolved == [], f"(id, tokens, n_fitting_rotations) still ambiguous: {unresolved}"

    # 2. the derived chemistry matches the table
    mismatches = []
    for token, by_source in observed.items():
        for source in by_source:
            problems = table_vs_derived(TABLES[source][token], derived_of[token])
            if problems:
                mismatches.append(f"{source}:{token}: {'; '.join(problems)}")
    assert mismatches == [], "\n".join(mismatches)

    # 3. side_chain_id and derived side-chain atoms are one-to-one across all tables
    atoms_of_id: dict[str, set[str]] = defaultdict(set)
    ids_of_atoms: dict[str, set[str]] = defaultdict(set)
    for token, by_source in observed.items():
        for source in by_source:
            side_chain_id = TABLES[source][token].side_chain_id
            atoms_of_id[side_chain_id].add(derived_of[token].side_chain)
            ids_of_atoms[derived_of[token].side_chain].add(side_chain_id)
    one_id_many_atoms = {k: v for k, v in atoms_of_id.items() if len(v) > 1}
    one_atoms_many_ids = {k: v for k, v in ids_of_atoms.items() if len(v) > 1}
    assert one_id_many_atoms == {}, f"side_chain_id used for different atoms: {one_id_many_atoms}"
    assert one_atoms_many_ids == {}, f"same atoms under different side_chain_ids: {one_atoms_many_ids}"


@dataclass(frozen=True)
class DerivedResidue:
    family:     str
    side_chain: str             # canonical SMILES of the side-chain atoms, rooted at the attachment atom; "" for glycine
    n_methyl:   Optional[bool]  # None for peptoids and caps, where the axis does not apply
    stereo:     Optional[str]   # L / D at the alpha carbon, None when it is not a stereocentre
    cip:        Optional[str]   # the raw CIP label the stereo call was made from


def table_vs_derived(table: Residue, derived: DerivedResidue) -> list[str]:
    """Differences between a table entry and the chemistry read from the structures.

    Side chains are compared at the table level (one-to-one with the ids).
    For beta residues the table treats stereo and N-methyl as absent axes,
    so only the family is compared there.
    """
    problems = []
    if table.family != derived.family:
        problems.append(f"family table={table.family} derived={derived.family}")
    if table.family == "alpha_aa":
        if table.n_methyl != derived.n_methyl:
            problems.append(f"n_methyl table={table.n_methyl} derived={derived.n_methyl}")
        if table.stereo != derived.stereo:
            problems.append(f"stereo table={table.stereo} derived={derived.stereo} (CIP {derived.cip})")
    if table.family in ("peptoid", "capping") and (derived.n_methyl is not None or derived.stereo is not None):
        problems.append(f"{table.family} derived with n_methyl={derived.n_methyl} stereo={derived.stereo}")
    return problems


def derive_residues(smiles: str, tokens: list[str]) -> list[list[DerivedResidue]]:
    """Residue alignments of one cyclic peptide that fit ``tokens``; normally exactly one."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse SMILES {smiles!r}")
    rdCIPLabeler.AssignCIPLabels(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)  # sets _CIPRank

    ring = _backbone_ring_n_to_c(mol, smiles)
    ring_atoms = set(ring)
    ring_residues = [_residue_atoms(mol, seg, ring_atoms, smiles) for seg in _residue_segments(mol, ring)]
    tails = {k: _tail_units(mol, r, ring_atoms, smiles) for k, r in enumerate(ring_residues)}

    backbone: set[int] = set()
    for r in ring_residues:
        backbone |= r.backbone_atoms()
    for units in tails.values():
        for unit in units:
            backbone |= unit.backbone_atoms()

    derived_ring = [_classify(mol, r, backbone, smiles) for r in ring_residues]
    anchors = [k for k, units in tails.items() if units]
    if len(anchors) > 1:
        raise ValueError(f"more than one exocyclic tail in {smiles!r}")
    if anchors:
        k = anchors[0]
        derived_tail = [_classify_unit(mol, unit, backbone, smiles) for unit in tails[k]]
        ordered = derived_tail + derived_ring[k:] + derived_ring[:k]
        if len(ordered) != len(tokens) or not _consistent(tokens, ordered):
            raise ValueError(f"tail-anchored order does not fit tokens {tokens} for {smiles!r}")
        return [ordered]

    n = len(derived_ring)
    if n != len(tokens):
        raise ValueError(f"{len(tokens)} tokens but {n} ring residues in {smiles!r}")
    fits = {
        tuple(derived_ring[k:] + derived_ring[:k]) for k in range(n)
        if _consistent(tokens, derived_ring[k:] + derived_ring[:k])
    }
    if not fits:
        raise ValueError(f"no ring rotation fits tokens {tokens} for {smiles!r}")
    return [list(f) for f in fits]


def _consistent(tokens: list[str], residues: list[DerivedResidue]) -> bool:
    """Token identity and token naming agree with the derived chemistry, position by position."""
    by_token: dict[str, DerivedResidue] = {}
    by_residue: dict[DerivedResidue, str] = {}
    for token, r in zip(tokens, residues):
        if by_token.setdefault(token, r) != r or by_residue.setdefault(r, token) != token:
            return False
        if token == "ac-" and r.family != "capping":
            return False
        if (token.endswith("_Gly") or token == "Sar") and r.family != "peptoid":
            return False
        if (token.startswith("me") or token.startswith("Me_")) and r.family == "alpha_aa" and r.n_methyl is not True:
            return False
        if (token.startswith("d") or token.startswith("Me_d")) and r.family == "alpha_aa" and r.stereo != "D":
            return False
        if token in ("P", "dP") and not r.side_chain.endswith(RING_TO_N_TAG):
            return False
        if token == "G" and r.side_chain != "":
            return False
    return True


@dataclass(frozen=True)
class _ResidueAtoms:
    n:          int
    alpha:      int
    beta:       Optional[int]   # the N-adjacent backbone carbon of a beta residue
    carbonyl:   int
    carbonyl_o: int

    def backbone_atoms(self) -> set[int]:
        atoms = {self.n, self.alpha, self.carbonyl, self.carbonyl_o}
        if self.beta is not None:
            atoms.add(self.beta)
        return atoms


@dataclass(frozen=True)
class _CapAtoms:
    carbonyl:   int
    carbonyl_o: int
    methyl:     int

    def backbone_atoms(self) -> set[int]:
        return {self.carbonyl, self.carbonyl_o, self.methyl}


def _backbone_ring_n_to_c(mol: Chem.Mol, smiles: str) -> list[int]:
    ring = list(max(mol.GetRingInfo().AtomRings(), key=len))
    n = len(ring)
    forward = backward = 0
    for i, idx in enumerate(ring):
        if _is_carbonyl_carbon(mol, idx):
            if mol.GetAtomWithIdx(ring[(i + 1) % n]).GetSymbol() in ("N", "O"):
                forward += 1
            if mol.GetAtomWithIdx(ring[(i - 1) % n]).GetSymbol() in ("N", "O"):
                backward += 1
    if forward == backward:
        raise ValueError(f"cannot orient the backbone ring of {smiles!r}")
    if backward > forward:
        ring.reverse()
    return ring


def _residue_segments(mol: Chem.Mol, ring: list[int]) -> list[list[int]]:
    """Cut the oriented ring after every carbonyl carbon: [linkage atom, ..., carbonyl C]."""
    first = next(i for i, idx in enumerate(ring) if _is_carbonyl_carbon(mol, idx))
    rotated = ring[first + 1:] + ring[:first + 1]
    segments: list[list[int]] = []
    current: list[int] = []
    for idx in rotated:
        current.append(idx)
        if _is_carbonyl_carbon(mol, idx):
            segments.append(current)
            current = []
    return segments


def _residue_atoms(mol: Chem.Mol, segment: list[int], ring_atoms: set[int], smiles: str) -> _ResidueAtoms:
    linkage, carbonyl = segment[0], segment[-1]
    carbonyl_o = _exocyclic_double_o(mol, carbonyl)
    symbol = mol.GetAtomWithIdx(linkage).GetSymbol()
    if symbol == "N":
        inner = segment[1:-1]
        if len(inner) == 1:
            return _ResidueAtoms(linkage, inner[0], None, carbonyl, carbonyl_o)
        if len(inner) == 2:
            return _ResidueAtoms(linkage, inner[1], inner[0], carbonyl, carbonyl_o)
        # Longer path: an alpha residue whose own carboxyl is exocyclic and
        # whose side chain carries the ring on to the next residue.
        if _exocyclic_acyl(mol, inner[0], ring_atoms) is not None:
            return _ResidueAtoms(linkage, inner[0], None, carbonyl, carbonyl_o)
        raise ValueError(f"{len(inner)} backbone atoms between N and C=O in {smiles!r}")
    if symbol == "O":
        # Ester-linked residue (Kelly lactone): the ring runs through its side
        # chain and its own N sits outside the ring, on the alpha carbon.
        alpha = segment[-2]
        ns = [nb.GetIdx() for nb in mol.GetAtomWithIdx(alpha).GetNeighbors()
              if nb.GetSymbol() == "N" and nb.GetIdx() not in ring_atoms]
        if len(ns) != 1:
            raise ValueError(f"ester-linked residue without one exocyclic N in {smiles!r}")
        return _ResidueAtoms(ns[0], alpha, None, carbonyl, carbonyl_o)
    raise ValueError(f"backbone linkage through {symbol} in {smiles!r}")


def _tail_units(
    mol: Chem.Mol, anchor: _ResidueAtoms, ring_atoms: set[int], smiles: str,
) -> list[Union[_ResidueAtoms, _CapAtoms]]:
    """Residues hanging off ``anchor``'s N outside the ring, N-to-C order, ending at an acetyl cap."""
    units: list[Union[_ResidueAtoms, _CapAtoms]] = []
    current_n = anchor.n
    while True:
        acyls = [
            nb.GetIdx() for nb in mol.GetAtomWithIdx(current_n).GetNeighbors()
            if nb.GetIdx() not in ring_atoms and _is_carbonyl_carbon(mol, nb.GetIdx())
        ]
        if not acyls:
            return units
        if len(acyls) > 1:
            raise ValueError(f"two acyl groups on one backbone N in {smiles!r}")
        carbonyl = acyls[0]
        carbonyl_o = _exocyclic_double_o(mol, carbonyl)
        rest = [nb.GetIdx() for nb in mol.GetAtomWithIdx(carbonyl).GetNeighbors()
                if nb.GetIdx() not in (current_n, carbonyl_o)]
        if len(rest) != 1:
            raise ValueError(f"acyl carbon with {len(rest)} further neighbours in {smiles!r}")
        if _is_methyl(mol, rest[0]):
            units.insert(0, _CapAtoms(carbonyl, carbonyl_o, rest[0]))
            return units
        alpha = rest[0]
        ns = [nb.GetIdx() for nb in mol.GetAtomWithIdx(alpha).GetNeighbors() if nb.GetSymbol() == "N"]
        if len(ns) != 1:
            raise ValueError(f"tail residue whose alpha carbon has {len(ns)} N neighbours in {smiles!r}")
        units.insert(0, _ResidueAtoms(ns[0], alpha, None, carbonyl, carbonyl_o))
        current_n = ns[0]


def _classify_unit(
    mol: Chem.Mol, unit: Union[_ResidueAtoms, _CapAtoms], backbone: set[int], smiles: str,
) -> DerivedResidue:
    if isinstance(unit, _CapAtoms):
        return DerivedResidue("capping", _fragment_smiles(mol, unit.backbone_atoms(), unit.carbonyl), None, None, None)
    return _classify(mol, unit, backbone, smiles)


def _classify(mol: Chem.Mol, r: _ResidueAtoms, backbone: set[int], smiles: str) -> DerivedResidue:
    attachments: list[int] = []
    for carbon in (r.alpha, r.beta):
        if carbon is None:
            continue
        attachments += [nb.GetIdx() for nb in mol.GetAtomWithIdx(carbon).GetNeighbors() if nb.GetIdx() not in backbone]
    side_atoms: set[int] = set()
    for a in attachments:
        side_atoms |= _component(mol, a, backbone)

    n_substituents = [
        nb.GetIdx() for nb in mol.GetAtomWithIdx(r.n).GetNeighbors()
        if nb.GetIdx() not in backbone and not _is_carbonyl_carbon(mol, nb.GetIdx())
    ]
    ring_to_n = any(s in side_atoms for s in n_substituents)
    n_side = [s for s in n_substituents if s not in side_atoms]

    if r.beta is None and not side_atoms and n_side:
        return DerivedResidue("peptoid", _side_chain_smiles(mol, n_side, backbone), None, None, None)

    bigger = [s for s in n_side if not _is_methyl(mol, s)]
    if bigger:
        raise ValueError(f"N substituent that is neither methyl nor acyl nor a peptoid side chain in {smiles!r}")
    n_methyl = bool(n_side)
    side_chain = _side_chain_smiles(mol, attachments, backbone) + (RING_TO_N_TAG if ring_to_n else "")
    if r.beta is not None:
        return DerivedResidue("beta_aa", side_chain, n_methyl, None, _cip(mol, r.beta))
    stereo, cip = _alpha_stereo(mol, r, attachments)
    return DerivedResidue("alpha_aa", side_chain, n_methyl, stereo, cip)


def _alpha_stereo(mol: Chem.Mol, r: _ResidueAtoms, attachments: list[int]) -> tuple[Optional[str], Optional[str]]:
    """L/D of the alpha carbon from its CIP label and the carboxyl-vs-side-chain priority.

    L is S when the carboxyl carbon outranks the side chain (the usual case)
    and R when the side chain outranks it (sulfur next to the alpha carbon).
    """
    cip = _cip(mol, r.alpha)
    if cip is None or not attachments:
        return None, cip
    alpha = mol.GetAtomWithIdx(r.alpha)
    carboxyl = r.carbonyl if mol.GetBondBetweenAtoms(r.alpha, r.carbonyl) is not None else _exocyclic_acyl(mol, r.alpha, set())
    ranks = {nb.GetIdx(): int(nb.GetProp("_CIPRank")) for nb in alpha.GetNeighbors()}
    side_rank = max(ranks[a] for a in attachments if a != carboxyl)
    carboxyl_first = ranks[carboxyl] > side_rank
    stereo = "L" if (cip == "S") == carboxyl_first else "D"
    return stereo, cip


def _side_chain_smiles(mol: Chem.Mol, attachments: list[int], backbone: set[int]) -> str:
    """One rooted canonical SMILES per attached fragment, joined in sorted order."""
    fragments = sorted(_fragment_smiles(mol, _component(mol, a, backbone), a) for a in attachments)
    return ".".join(fragments)


def _component(mol: Chem.Mol, start: int, blocked: set[int]) -> set[int]:
    """Atoms reachable from ``start`` without passing through ``blocked``."""
    seen, stack = {start}, [start]
    while stack:
        for nb in mol.GetAtomWithIdx(stack.pop()).GetNeighbors():
            idx = nb.GetIdx()
            if idx not in seen and idx not in blocked:
                seen.add(idx)
                stack.append(idx)
    return seen


def _fragment_smiles(mol: Chem.Mol, atoms: set[int], root: int) -> str:
    return Chem.MolFragmentToSmiles(
        mol, atomsToUse=sorted(atoms), rootedAtAtom=root, isomericSmiles=False, canonical=True,
    )


def _exocyclic_acyl(mol: Chem.Mol, idx: int, ring_atoms: set[int]) -> Optional[int]:
    for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
        if nb.GetIdx() not in ring_atoms and _is_carbonyl_carbon(mol, nb.GetIdx()):
            return nb.GetIdx()
    return None


def _is_carbonyl_carbon(mol: Chem.Mol, idx: int) -> bool:
    atom = mol.GetAtomWithIdx(idx)
    return atom.GetSymbol() == "C" and _exocyclic_double_o(mol, idx) is not None


def _exocyclic_double_o(mol: Chem.Mol, idx: int) -> Optional[int]:
    for bond in mol.GetAtomWithIdx(idx).GetBonds():
        other = bond.GetOtherAtom(mol.GetAtomWithIdx(idx))
        if other.GetSymbol() == "O" and bond.GetBondType() == Chem.BondType.DOUBLE and not other.IsInRing():
            return other.GetIdx()
    return None


def _is_methyl(mol: Chem.Mol, idx: int) -> bool:
    atom = mol.GetAtomWithIdx(idx)
    return atom.GetSymbol() == "C" and atom.GetDegree() == 1


def _cip(mol: Chem.Mol, idx: int) -> Optional[str]:
    atom = mol.GetAtomWithIdx(idx)
    return atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else None
