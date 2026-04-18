"""Dense Directed Message Passing Neural Network (D-MPNN) for 2D molecular graphs.

Adapted from Yang et al., 2019 — "Analyzing Learned Molecular Representations
for Property Prediction" (https://arxiv.org/pdf/1904.01561). The standard
implementation (chemprop / deepchem) uses sparse scatter operations on
directed bond lists; this version uses dense (B, N, N) tensors for
straightforward batching over the existing MolLoader cache.

Input comes directly from ``src.mol_dataset.conformer_collate_fn``:
    node_feat  : (B, N_atoms, d_atom)   — per-atom features (topology-level slice)
    bond_type  : (B, N_atoms, N_atoms)  — int64, 0 = no bond, >0 = bond type
    atom_mask  : (B, N_atoms)           — True for real atoms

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
    n_bond_types : int
        Number of bond-type values to one-hot encode. Our cache has values
        in {0, 1, 2, 4}; pass 5 to cover 0..4 inclusive.
    d_hidden : int
        Internal hidden dim used through message passing.
    depth : int
        Number of message-passing iterations T.
    dropout : float
        Applied to the message update and the readout MLP.
    d_out : int
        Output dim after atom-level readout and sum-pool to molecule.
    """

    def __init__(
        self,
        d_atom: int,
        n_bond_types: int,
        d_hidden: int,
        depth: int,
        dropout: float,
        d_out: int,
    ):
        super().__init__()
        self.depth = depth
        self.n_bond_types = n_bond_types
        self.W_i = nn.Linear(d_atom + n_bond_types, d_hidden, bias=False)
        self.W_h = nn.Linear(d_hidden, d_hidden, bias=False)
        self.W_o = nn.Linear(d_atom + d_hidden, d_out)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_feat: torch.Tensor,     # (B, N, d_atom)
        bond_type: torch.Tensor,     # (B, N, N) long
        atom_mask: torch.Tensor,     # (B, N) bool
    ) -> torch.Tensor:
        B, N, _ = node_feat.shape

        # Edge mask: a directed bond is valid if bond_type > 0 AND both endpoints are real.
        edge_mask = (bond_type > 0) & atom_mask.unsqueeze(-1) & atom_mask.unsqueeze(-2)
        em = edge_mask.unsqueeze(-1).to(node_feat.dtype)  # (B, N, N, 1)

        # One-hot bond features.
        bond_oh = F.one_hot(bond_type, num_classes=self.n_bond_types).to(node_feat.dtype)

        # Initial directed-bond hidden: h^0_{i->j} = ReLU(W_i([atom_i, bond_ij])).
        atom_i = node_feat.unsqueeze(2).expand(-1, -1, N, -1)       # (B, N, N, d_atom)
        f_ij = torch.cat([atom_i, bond_oh], dim=-1)                  # (B, N, N, d_atom + n_bond)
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

        # Molecule-level readout: sum over real atoms.
        return a.sum(dim=1)                                            # (B, d_out)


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
