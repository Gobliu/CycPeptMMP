"""Extract per-residue side-chain SMILES for every Furukawa monomer token.

Furukawa tokens used in the pair graph (from `build_furukawa_pair_graph.py`'s
MONOMER_TABLE) include canonical alpha-amino acids (PHE, LEU, ALA, NLE, PRO,
NAL, MLE), N-methyl variants, and 20 "peptoid" SI codes (A01..A20). The
canonical residues have known side-chain chemistry; the 10 SI-coded peptoids
referenced as "Mono*" tokens are opaque without a SMILES lookup.

This script derives the lookup by:

  1. Building token -> PDB-resname mapping by aligning the per-peptide
     Sequence column from the canonical CSV with the residue list of the
     same peptide's water-environment PDB (Water/Structures/2016_Furukawa_*).
  2. For every unique token, picking one example peptide containing it,
     loading its PDB with RDKit's proximity-bonding parser, running
     rdDetermineBonds.DetermineBondOrders to assign bond orders + aromaticity
     from 3D geometry (PDBs lack CONECT records, so this step is required to
     pick up aromatic rings in non-canonical residues like A13 = Bn_Gly).
  3. Stripping backbone atoms (N, CA, C, O, plus their hydrogens) by atom
     name and returning the largest remaining fragment as the side chain.

Output: JSON at experiments/furukawa_token_sidechain_smiles.json with
both the token -> resname mapping and the token -> side-chain SMILES dict.

Limitations: Pro's side chain wraps to backbone N, so its extracted side
chain is the open-chain n-propyl part; this is intentional (we only want
the side-chain atoms, not the cyclic ring closure to N). The opaque
Mono* SMILES are derived from one example PDB each and have not been
cross-checked against the CycPeptMPDB SI tables.
"""

import ast
import json
import logging
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds


_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DATA_DIR  = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
_PDB_DIR   = _DATA_DIR / "Water" / "Structures"
_CSV_PATH  = _REPO_ROOT / "data" / "CycPeptMPDB-4D_7sources.csv"
_OUT_JSON  = _REPO_ROOT / "experiments" / "furukawa_token_sidechain_smiles.json"

# Atom names treated as backbone for both alpha-AAs and peptoids.
_BACKBONE_NAMES = {
    "N", "CA", "C", "O", "OXT",
    "H", "HA", "HA2", "HA3",
    "HN", "H1", "H2", "H3", "HT1", "HT2", "HT3",
}


def parse_residues(pdb_text: str) -> list[tuple[int, str]]:
    """Return [(resseq, resname), ...] in atom-line order, dedup-adjacent."""
    seen: list[tuple[int, str]] = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        resname = line[17:20].strip()
        resseq  = int(line[22:26])
        if not seen or seen[-1] != (resseq, resname):
            seen.append((resseq, resname))
    return seen


def build_token_to_resname(furu: pd.DataFrame) -> dict[str, str]:
    """Vote token->resname from CSV/PDB alignment across all peptides."""
    from collections import defaultdict, Counter
    votes: dict[str, Counter] = defaultdict(Counter)
    for _, row in furu.iterrows():
        pid = int(row.CycPeptMPDB_ID)
        pdb = _PDB_DIR / f"2016_Furukawa_{pid}_H2O_Str.pdb"
        if not pdb.exists():
            continue
        residues = parse_residues(pdb.read_text())
        if len(row.seq) != len(residues):
            continue
        for tok, (_, rn) in zip(row.seq, residues):
            votes[tok][rn] += 1
    out: dict[str, str] = {}
    for tok, c in votes.items():
        rn, n = c.most_common(1)[0]
        out[tok] = rn
        if n != sum(c.values()):
            raise ValueError(f"token {tok!r} has inconsistent resnames: {dict(c)}")
    return out


def extract_side_chain_smiles(pdb_path: Path,
                              target_resname: str,
                              target_resseq:  int) -> str | None:
    """Load PDB, rebuild bond orders from geometry, strip backbone, return SMILES."""
    mol = Chem.MolFromPDBFile(
        str(pdb_path), removeHs=False, sanitize=False, proximityBonding=True,
    )
    if mol is None:
        return None
    rdDetermineBonds.DetermineBondOrders(mol)
    Chem.SanitizeMol(mol)

    sidechain: list[int] = []
    for atom in mol.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if info is None:
            continue
        if info.GetResidueName().strip() != target_resname:
            continue
        if info.GetResidueNumber() != target_resseq:
            continue
        if info.GetName().strip() in _BACKBONE_NAMES:
            continue
        sidechain.append(atom.GetIdx())
    if not sidechain:
        return None

    keep = set(sidechain)
    rw = Chem.RWMol(mol)
    for idx in sorted(
        (a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in keep),
        reverse=True,
    ):
        rw.RemoveAtom(idx)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    out = Chem.RemoveHs(out)

    frags = Chem.GetMolFrags(out, asMols=True)
    if not frags:
        return None
    biggest = max(frags, key=lambda m: m.GetNumAtoms())
    return Chem.MolToSmiles(biggest)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    logging.info("Loading Furukawa peptides from %s", _CSV_PATH)
    csv = pd.read_csv(
        _CSV_PATH, usecols=["CycPeptMPDB_ID", "Source", "Sequence"],
    )
    furu = csv[csv["Source"] == "2016_Furukawa"].copy()
    furu["seq"] = furu["Sequence"].apply(ast.literal_eval)
    logging.info("  %d Furukawa peptides", len(furu))

    logging.info("Building token -> PDB-resname mapping (vote across peptides)...")
    token_to_resname = build_token_to_resname(furu)
    logging.info("  %d unique tokens", len(token_to_resname))

    logging.info("Extracting side-chain SMILES per token...")
    token_to_smiles: dict[str, str | None] = {}
    for tok, target_rn in sorted(token_to_resname.items()):
        rows = furu[furu["seq"].apply(lambda s, t=tok: t in s)]
        if rows.empty:
            token_to_smiles[tok] = None
            continue
        pid = int(rows.iloc[0].CycPeptMPDB_ID)
        pdb = _PDB_DIR / f"2016_Furukawa_{pid}_H2O_Str.pdb"
        residues = parse_residues(pdb.read_text())
        seq = rows.iloc[0].seq
        pos = seq.index(tok)
        if pos >= len(residues) or residues[pos][1] != target_rn:
            raise ValueError(
                f"alignment failed for token {tok!r} in peptide {pid}: "
                f"sequence pos {pos} -> {residues[pos] if pos < len(residues) else 'OOB'}, "
                f"expected resname {target_rn!r}"
            )
        smi = extract_side_chain_smiles(pdb, target_rn, residues[pos][0])
        token_to_smiles[tok] = smi
        logging.info("  %-20s %-5s %s", tok, target_rn, smi)

    _OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(_OUT_JSON, "w") as f:
        json.dump(
            {
                "TOKEN_TO_RESNAME":         token_to_resname,
                "TOKEN_TO_SIDECHAIN_SMILES": token_to_smiles,
            },
            f,
            indent=2,
            sort_keys=True,
        )
    logging.info("Wrote %s", _OUT_JSON)


if __name__ == "__main__":
    main()
