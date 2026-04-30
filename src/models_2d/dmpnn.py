"""Dense Directed Message Passing Neural Network (D-MPNN) for 2D molecular graphs.

Adapted from Yang et al., 2019 — "Analyzing Learned Molecular Representations
for Property Prediction" (https://arxiv.org/pdf/1904.01561). The standard
implementation (chemprop / deepchem) uses sparse scatter operations on
directed bond lists; this version uses dense (B, N, N) tensors for
straightforward batching over the existing MolLoader cache.

Input comes directly from ``src.mol_dataset.conformer_collate_fn``:
    node_feat      : (B, N_atoms, d_atom)            — per-atom features
    bond_features  : (B, N_atoms, N_atoms, d_bond)   — multi-hot bond features
                     (chemprop 2.x layout, default 14-dim; null flag at slot 0)
    atom_mask      : (B, N_atoms)                    — True for real atoms

No global / fingerprint features (Morgan etc.) are used.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DMPNN(nn.Module):
    """Directed message-passing over bonds, followed by atom-level readout.

    Message passing (depth T):
        h^0_{i->j} = ReLU(W_i · concat(atom_i, bond_ij))
        m^t_{i->j} = sum_{k : (k,i) in E, k != j} h^t_{k->i}        # "directed"
        h^{t+1}_{i->j} = ReLU(h^0_{i->j} + W_h · m^t_{i->j})

    Atom readout:
        a_i = ReLU(W_o · concat(atom_i, sum_k h^T_{k->i}))

    Molecule readout: sum over real atoms.

    Parameters
    ----------
    d_atom : int
        Input atom feature dim (25 for our cache).
    d_bond_feat : int
        Bond-feature dim from ``conformer_collate_fn['bond_features']``.
        Chemprop 2.x default is 14 (slot 0 is the null flag, slots 1-13
        encode bond type / conjugation / ring / stereo).
    d_hidden : int
        Internal hidden dim used through message passing.
    depth : int
        Number of message-passing iterations T.
    dropout : float
        Applied to the message update and the readout MLP.
    d_out : int
        Output dim after atom-level readout and sum-pool to molecule.
    aggregation_norm : float
        Divisor for the molecule-level readout: ``sum(atom_emb) /
        aggregation_norm``. ``1.0`` reproduces plain sum aggregation;
        ``100.0`` matches chemprop 2.x's default ``NormAggregation`` (which
        is ``sum/100``). For mean-style aggregation set to a float
        approximating typical atom count (e.g. ``60.0`` for cyclic
        peptides).
    """

    def __init__(
        self,
        d_atom: int,
        d_bond_feat: int,
        d_hidden: int,
        depth: int,
        dropout: float,
        d_out: int,
        aggregation_norm: float,
    ):
        super().__init__()
        self.depth = depth
        self.d_bond_feat = d_bond_feat
        self.aggregation_norm = float(aggregation_norm)
        self.W_i = nn.Linear(d_atom + d_bond_feat, d_hidden, bias=False)
        self.W_h = nn.Linear(d_hidden, d_hidden, bias=False)
        self.W_o = nn.Linear(d_atom + d_hidden, d_out)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_feat: torch.Tensor,         # (B, N, d_atom)
        bond_features: torch.Tensor,     # (B, N, N, d_bond_feat) float
        atom_mask: torch.Tensor,         # (B, N) bool
    ) -> torch.Tensor:
        B, N, _ = node_feat.shape

        # Edge mask: a directed bond is valid if the null-flag is 0 (real bond)
        # AND both endpoints are real atoms.
        is_bond = bond_features[..., 0] == 0
        edge_mask = is_bond & atom_mask.unsqueeze(-1) & atom_mask.unsqueeze(-2)
        em = edge_mask.unsqueeze(-1).to(node_feat.dtype)  # (B, N, N, 1)

        bond_feat = bond_features.to(node_feat.dtype)

        # Initial directed-bond hidden: h^0_{i->j} = ReLU(W_i([atom_i, bond_ij])).
        atom_i = node_feat.unsqueeze(2).expand(-1, -1, N, -1)       # (B, N, N, d_atom)
        f_ij = torch.cat([atom_i, bond_feat], dim=-1)                # (B, N, N, d_atom + d_bond_feat)
        h0 = F.relu(self.W_i(f_ij)) * em                             # (B, N, N, d_hidden)

        # Message-passing loop.
        h = h0
        for _ in range(self.depth):
            # Per-atom sum of INCOMING directed bond hidden states:
            #   atom_msg[i] = sum_{k : (k,i) in E} h_{k->i}
            # In our tensor layout h[b, k, i, :] is the (k->i) bond, so sum over dim=1.
            atom_msg = h.sum(dim=1)                                  # (B, N, d_hidden)

            # For edge (i, j), message excludes the reverse bond (j->i):
            #   m_{i->j} = atom_msg[i] - h_{j->i}
            rev_h = h.transpose(1, 2)                                 # rev_h[b, i, j] = h[b, j, i]
            m = atom_msg.unsqueeze(2).expand(-1, -1, N, -1) - rev_h   # (B, N, N, d_hidden)

            # Update: h^{t+1}_{i->j} = ReLU(h^0_{i->j} + W_h · m_{i->j}).
            h = F.relu(h0 + self.W_h(self.dropout(m))) * em

        # Atom-level readout: a_i = ReLU(W_o([atom_i, sum_k h^T_{k->i}])).
        incoming = h.sum(dim=1)                                       # (B, N, d_hidden)
        a = F.relu(self.W_o(torch.cat([node_feat, incoming], dim=-1)))  # (B, N, d_out)
        a = self.dropout(a)
        a = a * atom_mask.unsqueeze(-1).to(a.dtype)                    # zero padded atoms

        # Molecule-level readout: sum over real atoms, divided by aggregation_norm.
        # aggregation_norm = 1.0  ->  plain sum
        # aggregation_norm = 100  ->  chemprop's NormAggregation default
        return a.sum(dim=1) / self.aggregation_norm                    # (B, d_out)


class DMPNNHead(nn.Module):
    """Small MLP head to predict a scalar from the DMPNN molecule embedding."""

    def __init__(self, d_in: int, d_hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
