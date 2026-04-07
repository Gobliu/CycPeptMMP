"""PaiNN backbone for conformer encoding.

Self-contained implementation adapted from SchNetPack (Apache-2.0 license).
Reference: Schütt, Unke, Gastegger. "Equivariant message passing for the
prediction of tensorial properties and molecular spectra." ICML 2021.

The backbone takes per-atom features and 3D coordinates, and returns
per-atom scalar embeddings. Graph-level pooling is handled by the caller
(CycloFormerCore._encode_conformers_painn).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, zeros_


# ---------------------------------------------------------------------------
# Utility modules (from SchNetPack snn)
# ---------------------------------------------------------------------------

class Dense(nn.Linear):
    """Linear layer with activation and custom init."""

    def __init__(self, in_features, out_features, bias=True, activation=None):
        self.weight_init = xavier_uniform_
        self.bias_init = zeros_
        super().__init__(in_features, out_features, bias)
        self.activation = activation if activation is not None else nn.Identity()

    def reset_parameters(self):
        self.weight_init(self.weight)
        if self.bias is not None:
            self.bias_init(self.bias)

    def forward(self, x):
        return self.activation(F.linear(x, self.weight, self.bias))


def scatter_add(x, idx_i, dim_size, dim=0):
    """Sum over values with the same indices."""
    shape = list(x.shape)
    shape[dim] = dim_size
    out = torch.zeros(shape, dtype=x.dtype, device=x.device)
    return out.index_add(dim, idx_i, x)


class GaussianRBF(nn.Module):
    """Gaussian radial basis functions."""

    def __init__(self, n_rbf, cutoff, start=0.0):
        super().__init__()
        self.n_rbf = n_rbf
        offset = torch.linspace(start, cutoff, n_rbf)
        widths = torch.abs(offset[1] - offset[0]) * torch.ones_like(offset)
        self.register_buffer("widths", widths)
        self.register_buffer("offsets", offset)

    def forward(self, inputs):
        coeff = -0.5 / torch.pow(self.widths, 2)
        diff = inputs[..., None] - self.offsets
        return torch.exp(coeff * torch.pow(diff, 2))


class CosineCutoff(nn.Module):
    """Behler-style cosine cutoff."""

    def __init__(self, cutoff):
        super().__init__()
        self.register_buffer("cutoff", torch.FloatTensor([cutoff]))

    def forward(self, inputs):
        out = 0.5 * (torch.cos(inputs * math.pi / self.cutoff) + 1.0)
        return out * (inputs < self.cutoff).float()


# ---------------------------------------------------------------------------
# PaiNN interaction and mixing blocks
# ---------------------------------------------------------------------------

class PaiNNInteraction(nn.Module):
    """PaiNN message block: inter-atomic scalar + vector updates."""

    def __init__(self, n_atom_basis, activation):
        super().__init__()
        self.n_atom_basis = n_atom_basis
        self.interatomic_context_net = nn.Sequential(
            Dense(n_atom_basis, n_atom_basis, activation=activation),
            Dense(n_atom_basis, 3 * n_atom_basis, activation=None),
        )

    def forward(self, q, mu, Wij, dir_ij, idx_i, idx_j, n_atoms):
        x = self.interatomic_context_net(q)
        xj = x[idx_j]
        muj = mu[idx_j]
        x = Wij * xj

        dq, dmuR, dmumu = torch.split(x, self.n_atom_basis, dim=-1)
        dq = scatter_add(dq, idx_i, dim_size=n_atoms)
        dmu = dmuR * dir_ij[..., None] + dmumu * muj
        dmu = scatter_add(dmu, idx_i, dim_size=n_atoms)

        return q + dq, mu + dmu


class PaiNNMixing(nn.Module):
    """PaiNN update block: intra-atomic scalar-vector mixing."""

    def __init__(self, n_atom_basis, activation, epsilon=1e-8):
        super().__init__()
        self.n_atom_basis = n_atom_basis
        self.epsilon = epsilon
        self.intraatomic_context_net = nn.Sequential(
            Dense(2 * n_atom_basis, n_atom_basis, activation=activation),
            Dense(n_atom_basis, 3 * n_atom_basis, activation=None),
        )
        self.mu_channel_mix = Dense(
            n_atom_basis, 2 * n_atom_basis, activation=None, bias=False,
        )

    def forward(self, q, mu):
        mu_mix = self.mu_channel_mix(mu)
        mu_V, mu_W = torch.split(mu_mix, self.n_atom_basis, dim=-1)
        mu_Vn = torch.sqrt(torch.sum(mu_V ** 2, dim=-2, keepdim=True) + self.epsilon)

        ctx = torch.cat([q, mu_Vn], dim=-1)
        x = self.intraatomic_context_net(ctx)
        dq_intra, dmu_intra, dqmu_intra = torch.split(x, self.n_atom_basis, dim=-1)

        dmu_intra = dmu_intra * mu_W
        dqmu_intra = dqmu_intra * torch.sum(mu_V * mu_W, dim=1, keepdim=True)

        return q + dq_intra + dqmu_intra, mu + dmu_intra


# ---------------------------------------------------------------------------
# PaiNN backbone
# ---------------------------------------------------------------------------

class PaiNNBackbone(nn.Module):
    """PaiNN backbone returning per-atom scalar embeddings.

    Unlike SchNetPack's PaiNN which expects atomic numbers, this backbone
    accepts pre-computed atom feature vectors and projects them to the
    internal dimension via a linear embedding layer.

    Parameters
    ----------
    d_atom : int
        Input atom feature dimension (e.g. 25 for our one-hot encoding).
    hidden_nf : int
        Internal feature dimension (n_atom_basis).
    n_layers : int
        Number of interaction + mixing block pairs.
    n_rbf : int
        Number of Gaussian radial basis functions.
    cutoff : float
        Neighbor cutoff distance in the same units as input coordinates.
    """

    def __init__(
        self,
        d_atom,
        hidden_nf,
        n_layers,
        n_rbf=20,
        cutoff=5.0,
    ):
        super().__init__()
        self.hidden_nf = hidden_nf
        self.n_layers = n_layers
        self.cutoff = cutoff

        # Atom feature embedding (replaces SchNetPack's nn.Embedding(100, ...))
        self.embedding_in = nn.Linear(d_atom, hidden_nf)

        # Radial basis and cutoff
        self.radial_basis = GaussianRBF(n_rbf, cutoff)
        self.cutoff_fn = CosineCutoff(cutoff)

        # Filter network: produces 3 * hidden_nf per interaction layer
        self.filter_net = Dense(
            n_rbf, n_layers * hidden_nf * 3, activation=None,
        )

        # Interaction and mixing blocks
        activation = F.silu
        self.interactions = nn.ModuleList([
            PaiNNInteraction(hidden_nf, activation) for _ in range(n_layers)
        ])
        self.mixing = nn.ModuleList([
            PaiNNMixing(hidden_nf, activation) for _ in range(n_layers)
        ])

    def forward(self, h, x, edges, edge_attr=None):
        """Forward pass.

        Parameters
        ----------
        h : Tensor (N_total_atoms, d_atom)
            Flat atom features for all graphs in the batch.
        x : Tensor (N_total_atoms, 3)
            Flat atom coordinates.
        edges : list[Tensor, Tensor]
            [row_indices, col_indices] edge list.
        edge_attr : ignored (kept for interface compatibility with EGNN).

        Returns
        -------
        Tensor (N_total_atoms, hidden_nf)
            Per-atom scalar embeddings.
        """
        idx_i, idx_j = edges
        n_atoms = h.shape[0]

        # Compute pairwise displacement vectors and distances
        r_ij = x[idx_j] - x[idx_i]  # (n_edges, 3)
        d_ij = torch.norm(r_ij, dim=1, keepdim=True)  # (n_edges, 1)
        dir_ij = r_ij / (d_ij + 1e-8)  # (n_edges, 3)

        # Apply cutoff: mask out edges beyond cutoff
        within_cutoff = (d_ij.squeeze(-1) < self.cutoff)
        if not within_cutoff.all():
            idx_i = idx_i[within_cutoff]
            idx_j = idx_j[within_cutoff]
            r_ij = r_ij[within_cutoff]
            d_ij = d_ij[within_cutoff]
            dir_ij = dir_ij[within_cutoff]

        # Radial basis expansion and cutoff
        phi_ij = self.radial_basis(d_ij)  # (n_edges, 1, n_rbf)
        fcut = self.cutoff_fn(d_ij)  # (n_edges, 1)
        filters = self.filter_net(phi_ij) * fcut[..., None]  # (n_edges, 1, n_layers*3*hidden)
        filter_list = torch.split(filters, 3 * self.hidden_nf, dim=-1)

        # Initial embeddings
        q = self.embedding_in(h).unsqueeze(1)  # (N_atoms, 1, hidden_nf)
        mu = torch.zeros((n_atoms, 3, self.hidden_nf), device=h.device, dtype=h.dtype)

        # Message passing
        for i, (interaction, mixing) in enumerate(zip(self.interactions, self.mixing)):
            q, mu = interaction(q, mu, filter_list[i], dir_ij, idx_i, idx_j, n_atoms)
            q, mu = mixing(q, mu)

        return q.squeeze(1)  # (N_atoms, hidden_nf)
