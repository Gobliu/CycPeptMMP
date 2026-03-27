"""CPMP graph-transformer backbone adapted as a per-conformer encoder.

The original CPMPGraphTransformer pools atom representations to a scalar via
a Generator head. Here we expose the pre-pooled node matrix and apply
sum pooling to produce a fixed-size conformer embedding suitable as a token
for CycloFormer's conformer Transformer.
"""

import torch
import torch.nn as nn

from src.networks.cpmp_layers import INITERS, Encoder, Embeddings


class CPMPBackbone(nn.Module):
    """CPMP graph-transformer backbone that returns a graph-level embedding.

    Runs the atom-level Encoder (N transformer layers) and then sum-pools
    the node matrix ``(B, N_atoms, d_model)`` -> ``(B, d_model)``.

    Parameters
    ----------
    d_atom : int
        Input atom feature dimension.
    d_model : int
        Transformer hidden dimension (also the output embedding size).
    N : int
        Number of encoder layers.
    h : int
        Number of attention heads.
    dropout : float
    lambda_attention : float
    lambda_distance : float
    trainable_lambda : bool
    N_dense : int
        FFN sub-layers per encoder block.
    leaky_relu_slope : float
    dense_output_nonlinearity : str
    distance_matrix_kernel : str
    use_edge_features : bool
    integrated_distances : bool
    d_edge : int or None
        Edge feature dimension. If None, uses the default (11 or 12).
    scale_norm : bool
    init_type : str
    """

    def __init__(
        self,
        d_atom: int,
        d_model: int = 128,
        N: int = 4,
        h: int = 8,
        dropout: float = 0.1,
        lambda_attention: float = 0.3,
        lambda_distance: float = 0.3,
        trainable_lambda: bool = False,
        N_dense: int = 2,
        leaky_relu_slope: float = 0.0,
        dense_output_nonlinearity: str = "relu",
        distance_matrix_kernel: str = "softmax",
        use_edge_features: bool = False,
        integrated_distances: bool = False,
        d_edge: int | None = None,
        scale_norm: bool = False,
        init_type: str = "uniform",
        one_hot_formal_charge: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self._one_hot_fc = one_hot_formal_charge

        # Formal charge: scalar (index 22) -> 3-dim one-hot expands d_atom by 2
        effective_d_atom = d_atom + 2 if one_hot_formal_charge else d_atom

        attention_kwargs = {
            "h": h,
            "d_model": d_model,
            "dropout": dropout,
            "lambda_attention": lambda_attention,
            "lambda_distance": lambda_distance,
            "trainable_lambda": trainable_lambda,
            "distance_matrix_kernel": distance_matrix_kernel,
            "use_edge_features": use_edge_features,
            "integrated_distances": integrated_distances,
            "d_edge": d_edge,
        }
        feedforward_kwargs = {
            "d_model": d_model,
            "N_dense": N_dense,
            "dropout": dropout,
            "leaky_relu_slope": leaky_relu_slope,
            "dense_output_nonlinearity": dense_output_nonlinearity,
        }
        self.src_embed = Embeddings(d_model, effective_d_atom, dropout)
        self.encoder = Encoder(N, d_model, dropout, scale_norm, attention_kwargs, feedforward_kwargs)

        def _init_fn(m):
            fn = INITERS[init_type]
            for p in m.parameters(recurse=False):
                if p.dim() > 1:
                    fn(p)

        self.apply(_init_fn)

    def _expand_formal_charge(self, src: torch.Tensor) -> torch.Tensor:
        """Expand scalar formal charge (index 22) to 3-dim one-hot in-place.

        Input  src : (B, N_atoms, 25)
        Output src : (B, N_atoms, 27)
        """
        charge = src[:, :, 22]  # (B, N_atoms)
        vals = torch.tensor([-1., 0., 1.], device=src.device, dtype=src.dtype)
        charge_oh = (charge.unsqueeze(-1) == vals).float()  # (B, N_atoms, 3)
        return torch.cat([src[:, :, :22], charge_oh, src[:, :, 23:]], dim=-1)

    def forward(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor,
        adj_matrix: torch.Tensor,
        distances_matrix: torch.Tensor,
        edges_att=None,
    ) -> torch.Tensor:
        """Encode atom features and return a graph-level embedding.

        Parameters
        ----------
        src : Tensor  (B, N_atoms, d_atom)
            Node feature matrix.
        src_mask : BoolTensor  (B, N_atoms)
            True for real atoms, False for padding.
        adj_matrix : Tensor  (B, N_atoms, N_atoms)
        distances_matrix : Tensor  (B, N_atoms, N_atoms)
        edges_att : Tensor or None

        Returns
        -------
        Tensor  (B, d_model)
            Graph-level conformer embedding.
        """
        if self._one_hot_fc:
            src = self._expand_formal_charge(src)

        out = self.encoder(
            self.src_embed(src), src_mask, adj_matrix, distances_matrix, edges_att
        )
        # out: (B, N_atoms, d_model)
        mask = src_mask.to(out.device).unsqueeze(-1).to(dtype=out.dtype)
        out_masked = out * mask

        return out_masked.sum(dim=1)
