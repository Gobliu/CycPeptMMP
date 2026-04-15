"""GemNet-T backbone adapted for EnsemFormer.

Adapted from MARCEL (ICLR 2024) GemNet-T implementation.
Key changes from original:
- nn.Linear replaces nn.Embedding for float atom features
- Accepts pre-built edges from caller instead of radius_graph
- Returns per-atom embeddings instead of graph-level aggregation
- Simplified for non-periodic (molecular) systems
"""

import numpy as np
import torch
from functools import wraps
from torch import nn
from torch_geometric.nn import radius_graph
from torch_scatter import scatter, segment_coo, segment_csr
from torch_sparse import SparseTensor

from src.networks.gemnet_layers.atom_update_block import OutputBlock
from src.networks.gemnet_layers.base_layers import Dense
from src.networks.gemnet_layers.efficient import EfficientInteractionDownProjection
from src.networks.gemnet_layers.embedding_block import EdgeEmbedding
from src.networks.gemnet_layers.interaction_block_gemnet import InteractionBlockTripletsOnly
from src.networks.gemnet_layers.radial_basis import RadialBasis
from src.networks.gemnet_layers.spherical_basis import CircularBasisLayer


# ---------------------------------------------------------------------------
# Utility functions (from MARCEL utils/utils.py)
# ---------------------------------------------------------------------------

def inner_product_normalized(x, y):
    return torch.sum(x * y, dim=-1).clamp(min=-1, max=1)


def get_natoms(batch):
    _, natoms = torch.unique(batch, return_counts=True)
    return natoms


def ragged_range(sizes):
    """Multiple concatenated ranges. E.g. sizes=[1,4,2] -> [0, 0,1,2,3, 0,1]."""
    assert sizes.dim() == 1
    if sizes.sum() == 0:
        return sizes.new_empty(0)
    sizes_nonzero = sizes > 0
    if not torch.all(sizes_nonzero):
        sizes = torch.masked_select(sizes, sizes_nonzero)
    id_steps = torch.ones(sizes.sum(), dtype=torch.long, device=sizes.device)
    id_steps[0] = 0
    insert_index = sizes[:-1].cumsum(0)
    insert_val = (1 - sizes)[:-1]
    id_steps[insert_index] = insert_val
    return id_steps.cumsum(0)


def repeat_blocks(sizes, repeats, continuous_indexing=True, start_idx=0,
                  block_inc=0, repeat_inc=0):
    """Repeat blocks of indices. See MARCEL utils for full docstring."""
    assert sizes.dim() == 1
    assert all(sizes >= 0)

    sizes_nonzero = sizes > 0
    if not torch.all(sizes_nonzero):
        assert block_inc == 0
        sizes = torch.masked_select(sizes, sizes_nonzero)
        if isinstance(repeats, torch.Tensor):
            repeats = torch.masked_select(repeats, sizes_nonzero)
        if isinstance(repeat_inc, torch.Tensor):
            repeat_inc = torch.masked_select(repeat_inc, sizes_nonzero)

    if isinstance(repeats, torch.Tensor):
        assert all(repeats >= 0)
        insert_dummy = repeats[0] == 0
        if insert_dummy:
            one = sizes.new_ones(1)
            zero = sizes.new_zeros(1)
            sizes = torch.cat((one, sizes))
            repeats = torch.cat((one, repeats))
            if isinstance(block_inc, torch.Tensor):
                block_inc = torch.cat((zero, block_inc))
            if isinstance(repeat_inc, torch.Tensor):
                repeat_inc = torch.cat((zero, repeat_inc))
    else:
        assert repeats >= 0
        insert_dummy = False

    r1 = torch.repeat_interleave(
        torch.arange(len(sizes), device=sizes.device), repeats
    )
    N = (sizes * repeats).sum()
    id_ar = torch.ones(N, dtype=torch.long, device=sizes.device)
    id_ar[0] = 0
    insert_index = sizes[r1[:-1]].cumsum(0)
    insert_val = (1 - sizes)[r1[:-1]]

    if isinstance(repeats, torch.Tensor) and torch.any(repeats == 0):
        diffs = r1[1:] - r1[:-1]
        indptr = torch.cat((sizes.new_zeros(1), diffs.cumsum(0)))
        if continuous_indexing:
            insert_val += segment_csr(sizes[: r1[-1]], indptr, reduce="sum")
        if isinstance(block_inc, torch.Tensor):
            insert_val += segment_csr(block_inc[: r1[-1]], indptr, reduce="sum")
        else:
            insert_val += block_inc * (indptr[1:] - indptr[:-1])
            if insert_dummy:
                insert_val[0] -= block_inc
    else:
        idx = r1[1:] != r1[:-1]
        if continuous_indexing:
            insert_val[idx] = 1
        insert_val[idx] += block_inc

    if isinstance(repeat_inc, torch.Tensor):
        insert_val += repeat_inc[r1[:-1]]
        if isinstance(repeats, torch.Tensor):
            repeat_inc_inner = repeat_inc[repeats > 0][:-1]
        else:
            repeat_inc_inner = repeat_inc[:-1]
    else:
        insert_val += repeat_inc
        repeat_inc_inner = repeat_inc

    if isinstance(repeats, torch.Tensor):
        repeats_inner = repeats[repeats > 0][:-1]
    else:
        repeats_inner = repeats
    insert_val[r1[1:] != r1[:-1]] -= repeat_inc_inner * repeats_inner

    id_ar[insert_index] = insert_val
    if insert_dummy:
        id_ar = id_ar[1:]
        if continuous_indexing:
            id_ar[0] -= 1
    id_ar[0] += start_idx
    return id_ar.cumsum(0)


def compute_neighbors(pos, natoms, edge_index):
    ones = edge_index[1].new_ones(1).expand_as(edge_index[1])
    num_neighbors = segment_coo(ones, edge_index[1], dim_size=natoms.sum())
    image_indptr = torch.zeros(natoms.shape[0] + 1, device=pos.device, dtype=torch.long)
    image_indptr[1:] = torch.cumsum(natoms, dim=0)
    return segment_csr(num_neighbors, image_indptr)


def mask_neighbors(neighbors, edge_mask):
    neighbors_old_indptr = torch.cat([neighbors.new_zeros(1), neighbors])
    neighbors_old_indptr = torch.cumsum(neighbors_old_indptr, dim=0)
    return segment_csr(edge_mask.long(), neighbors_old_indptr)


# ---------------------------------------------------------------------------
# GemNet-T Backbone
# ---------------------------------------------------------------------------

class GemNetTBackbone(nn.Module):
    """GemNet-T backbone returning per-atom embeddings.

    Adapted from MARCEL's GemNetT for EnsemFormer integration.
    Accepts float atom features via nn.Linear projection.

    Parameters
    ----------
    d_atom : int
        Input atom feature dimension (e.g. 25).
    emb_size_atom : int
        Atom embedding dimension (also the output dimension).
    num_spherical : int
    num_radial : int
    num_blocks : int
    emb_size_edge : int
    emb_size_trip : int
    emb_size_rbf : int
    emb_size_cbf : int
    emb_size_bil_trip : int
    num_before_skip : int
    num_after_skip : int
    num_concat : int
    num_atom : int
    cutoff : float
    max_neighbors : int
    """

    def __init__(
        self,
        d_atom,
        emb_size_atom=128,
        num_spherical=7,
        num_radial=6,
        num_blocks=4,
        emb_size_edge=128,
        emb_size_trip=64,
        emb_size_rbf=16,
        emb_size_cbf=16,
        emb_size_bil_trip=64,
        num_before_skip=1,
        num_after_skip=1,
        num_concat=1,
        num_atom=2,
        cutoff=5.0,
        max_neighbors=50,
        rbf={"name": "gaussian"},
        envelope={"name": "polynomial", "exponent": 5},
        cbf={"name": "spherical_harmonics"},
        output_init="HeOrthogonal",
        activation="swish",
        shared_blocks=False,  ## NEW: weight sharing across all blocks
    ):
        super().__init__()
        self.num_blocks = num_blocks
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors
        self.shared_blocks = shared_blocks  ## NEW: store flag

        # Basis functions
        self.radial_basis = RadialBasis(
            num_radial=num_radial, cutoff=cutoff, rbf=rbf, envelope=envelope)
        radial_basis_cbf3 = RadialBasis(
            num_radial=num_radial, cutoff=cutoff, rbf=rbf, envelope=envelope)
        self.cbf_basis3 = CircularBasisLayer(
            num_spherical, radial_basis=radial_basis_cbf3, cbf=cbf, efficient=True)

        # Shared down projections
        self.mlp_rbf3 = Dense(num_radial, emb_size_rbf, activation=None, bias=False)
        self.mlp_cbf3 = EfficientInteractionDownProjection(
            num_spherical, num_radial, emb_size_cbf)
        self.mlp_rbf_h = Dense(num_radial, emb_size_rbf, activation=None, bias=False)
        self.mlp_rbf_out = Dense(num_radial, emb_size_rbf, activation=None, bias=False)

        # Atom embedding: nn.Linear for float features
        self.atom_emb = nn.Linear(d_atom, emb_size_atom)
        self.edge_emb = EdgeEmbedding(emb_size_atom, num_radial, emb_size_edge, activation=activation)

        # Interaction and output blocks
        ## CHANGED: when shared_blocks=True, create 1 of each and reuse
        if shared_blocks:
            shared_int = InteractionBlockTripletsOnly(
                emb_size_atom=emb_size_atom, emb_size_edge=emb_size_edge,
                emb_size_trip=emb_size_trip, emb_size_rbf=emb_size_rbf,
                emb_size_cbf=emb_size_cbf, emb_size_bil_trip=emb_size_bil_trip,
                num_before_skip=num_before_skip, num_after_skip=num_after_skip,
                num_concat=num_concat, num_atom=num_atom,
                activation=activation, name="IntBlock_shared")
            shared_out = OutputBlock(
                emb_size_atom=emb_size_atom, emb_size_edge=emb_size_edge,
                emb_size_rbf=emb_size_rbf, nHidden=num_atom,
                activation=activation, output_init=output_init,
                direct_forces=False, name="OutBlock_shared")
            self.int_blocks = nn.ModuleList([shared_int])
            self.out_blocks = nn.ModuleList([shared_out])
        else:
            int_blocks = []
            out_blocks = []
            for i in range(num_blocks):
                int_blocks.append(InteractionBlockTripletsOnly(
                    emb_size_atom=emb_size_atom, emb_size_edge=emb_size_edge,
                    emb_size_trip=emb_size_trip, emb_size_rbf=emb_size_rbf,
                    emb_size_cbf=emb_size_cbf, emb_size_bil_trip=emb_size_bil_trip,
                    num_before_skip=num_before_skip, num_after_skip=num_after_skip,
                    num_concat=num_concat, num_atom=num_atom,
                    activation=activation, name=f"IntBlock_{i+1}"))
            for i in range(num_blocks + 1):
                out_blocks.append(OutputBlock(
                    emb_size_atom=emb_size_atom, emb_size_edge=emb_size_edge,
                    emb_size_rbf=emb_size_rbf, nHidden=num_atom,
                    activation=activation, output_init=output_init,
                    direct_forces=False, name=f"OutBlock_{i}"))
            self.int_blocks = nn.ModuleList(int_blocks)
            self.out_blocks = nn.ModuleList(out_blocks)
        ## END CHANGED

        ## CHANGED: shared_parameters tracking not needed when blocks are shared
        if shared_blocks:
            self.shared_parameters = []
        else:
            self.shared_parameters = [
                (self.mlp_rbf3.linear.weight, self.num_blocks),
                (self.mlp_cbf3.weight, self.num_blocks),
                (self.mlp_rbf_h.linear.weight, self.num_blocks),
                (self.mlp_rbf_out.linear.weight, self.num_blocks + 1),
            ]
        ## END CHANGED

    def get_triplets(self, edge_index, num_atoms):
        idx_s, idx_t = edge_index
        value = torch.arange(idx_s.size(0), device=idx_s.device, dtype=idx_s.dtype)
        adj = SparseTensor(row=idx_t, col=idx_s, value=value,
                           sparse_sizes=(num_atoms, num_atoms))
        adj_edges = adj[idx_t]
        id3_ba = adj_edges.storage.value()
        id3_ca = adj_edges.storage.row()
        mask = id3_ba != id3_ca
        id3_ba = id3_ba[mask]
        id3_ca = id3_ca[mask]
        num_triplets = torch.bincount(id3_ca, minlength=idx_s.size(0))
        id3_ragged_idx = ragged_range(num_triplets)
        return id3_ba, id3_ca, id3_ragged_idx

    def select_symmetric_edges(self, tensor, mask, reorder_idx, inverse_neg):
        tensor_directed = tensor[mask]
        sign = 1 - 2 * inverse_neg
        tensor_cat = torch.cat([tensor_directed, sign * tensor_directed])
        return tensor_cat[reorder_idx]

    def reorder_symmetric_edges(self, edge_index, neighbors, edge_dist, edge_vector):
        """Simplified for non-periodic molecular systems (no cell offsets)."""
        mask = edge_index[0] < edge_index[1]
        edge_index_new = edge_index[mask[None, :].expand(2, -1)].view(2, -1)
        edge_index_cat = torch.cat([
            edge_index_new,
            torch.stack([edge_index_new[1], edge_index_new[0]], dim=0),
        ], dim=1)

        batch_edge = torch.repeat_interleave(
            torch.arange(neighbors.size(0), device=edge_index.device), neighbors)
        batch_edge = batch_edge[mask]
        neighbors_new = 2 * torch.bincount(batch_edge, minlength=neighbors.size(0))

        edge_reorder_idx = repeat_blocks(
            neighbors_new // 2, repeats=2, continuous_indexing=True,
            repeat_inc=edge_index_new.size(1))

        edge_index_new = edge_index_cat[:, edge_reorder_idx]
        edge_dist_new = self.select_symmetric_edges(edge_dist, mask, edge_reorder_idx, False)
        edge_vector_new = self.select_symmetric_edges(edge_vector, mask, edge_reorder_idx, True)
        return edge_index_new, neighbors_new, edge_dist_new, edge_vector_new

    def forward(self, h, x, edges=None, batch=None):
        """Forward pass returning per-atom embeddings.

        Parameters
        ----------
        h : Tensor (N_total_atoms, d_atom)
            Flat atom features.
        x : Tensor (N_total_atoms, 3)
            Flat atom coordinates.
        edges : ignored (GemNet builds edges internally via radius_graph)
        batch : Tensor (N_total_atoms,) or None
            Graph membership for each atom. None = all atoms in one graph.

        Returns
        -------
        Tensor (N_total_atoms, emb_size_atom)
        """
        num_atoms = h.size(0)
        if batch is None:
            batch = torch.zeros(num_atoms, dtype=torch.long, device=h.device)

        edge_index = radius_graph(x, r=self.cutoff, batch=batch, max_num_neighbors=self.max_neighbors)

        j, i = edge_index
        distance_vec = x[j] - x[i]
        D_st = distance_vec.norm(dim=-1)
        V_st = -distance_vec / D_st[:, None]

        natoms = get_natoms(batch)
        neighbors = compute_neighbors(x, natoms, edge_index)

        (edge_index, neighbors, D_st, V_st) = self.reorder_symmetric_edges(
            edge_index, neighbors, D_st, V_st)

        # Swap indices for symmetric message passing
        block_sizes = neighbors // 2
        id_swap = repeat_blocks(
            block_sizes, repeats=2, continuous_indexing=False,
            start_idx=block_sizes[0],
            block_inc=block_sizes[:-1] + block_sizes[1:],
            repeat_inc=-block_sizes)

        id3_ba, id3_ca, id3_ragged_idx = self.get_triplets(edge_index, num_atoms)
        idx_s, idx_t = edge_index

        # Triplet angles
        cosφ_cab = inner_product_normalized(V_st[id3_ca], V_st[id3_ba])
        rad_cbf3, cbf3 = self.cbf_basis3(D_st, cosφ_cab, id3_ca)
        rbf = self.radial_basis(D_st)

        # Embeddings
        h = self.atom_emb(h)
        m = self.edge_emb(h, rbf, idx_s, idx_t)

        rbf3 = self.mlp_rbf3(rbf)
        cbf3 = self.mlp_cbf3(rad_cbf3, cbf3, id3_ca, id3_ragged_idx)
        rbf_h = self.mlp_rbf_h(rbf)
        rbf_out = self.mlp_rbf_out(rbf)

        E_t, F_st = self.out_blocks[0](h, m, rbf_out, idx_t)

        for i in range(self.num_blocks):
            ## CHANGED: reuse block [0] when shared, else block [i] / [i+1]
            int_idx = 0 if self.shared_blocks else i
            out_idx = 0 if self.shared_blocks else i + 1
            h, m = self.int_blocks[int_idx](
                h=h, m=m, rbf3=rbf3, cbf3=cbf3,
                id3_ragged_idx=id3_ragged_idx, id_swap=id_swap,
                id3_ba=id3_ba, id3_ca=id3_ca,
                rbf_h=rbf_h, idx_s=idx_s, idx_t=idx_t)
            E, F = self.out_blocks[out_idx](h, m, rbf_out, idx_t)
            F_st += F
            E_t += E
        ## END CHANGED

        # Return per-atom embeddings (not graph-level aggregation)
        return E_t
