"""CycloFormer: ensemble-of-conformers model for molecular property prediction.

Architecture:
    N conformers -> [shared GNN encoder] -> conformer embeddings (B, N_conf, d_gnn)
                                                     |
                                    [Transformer encoder over conformers]
                                                     |
                                      [CLS or mean-pool] -> [MLP head] -> scalar
"""

import torch
import torch.nn as nn

from src.networks.graph_utils import bond_type_to_one_hot
from src.networks.conformer_transformer import ConformerTransformerEncoder, MLPHead
from src.networks.egnn_backbone import get_edges_batch
from src.networks.cycloformer_training import CycloFormerTrainingMixin


class CensoredAsymL1Loss(nn.Module):
    """Censored asymmetric L1 loss for clipped regression targets.

    For interior labels (floor_val < target < ceil_val): standard L1.
    For floor-clipped (target == floor_val): asymmetric hinge centered at
        floor_val; steep penalty above (slope 1), gentle below (slope = ``slope``).
    For ceil-clipped (target == ceil_val): asymmetric hinge centered at
        ceil_val; steep penalty below (slope 1), gentle above (slope = ``slope``).
    """

    def __init__(self, slope: float, floor_val: float, ceil_val: float):
        super().__init__()
        if floor_val >= ceil_val:
            raise ValueError(f"floor_val ({floor_val}) must be < ceil_val ({ceil_val}).")
        if slope < 0.0:
            raise ValueError(f"slope must be non-negative, got {slope}.")
        self.slope = slope
        self.floor_val = floor_val
        self.ceil_val = ceil_val

    def forward(self, pred, target):
        tmin = target.min().item()
        tmax = target.max().item()
        if tmin < self.floor_val - 1e-6 or tmax > self.ceil_val + 1e-6:
            raise ValueError(
                f"target outside [{self.floor_val}, {self.ceil_val}]: "
                f"min={tmin}, max={tmax}"
            )
        floor_ref = target.new_tensor(self.floor_val)
        ceil_ref = target.new_tensor(self.ceil_val)
        floor_mask = torch.isclose(target, floor_ref, atol=1e-6).float()
        ceil_mask = torch.isclose(target, ceil_ref, atol=1e-6).float()
        interior_mask = 1.0 - floor_mask - ceil_mask

        l1_interior = (pred - target).abs()
        hinge_floor = torch.max(pred - self.floor_val, self.slope * (self.floor_val - pred))
        hinge_ceil = torch.max(self.ceil_val - pred, self.slope * (pred - self.ceil_val))

        loss = (
            interior_mask * l1_interior
            + floor_mask * hinge_floor
            + ceil_mask * hinge_ceil
        )
        return loss.mean()


class CycloFormerCore(nn.Module):
    """All trainable parameters and forward logic of CycloFormer in one nn.Module.

    Collecting every learnable component here means a single DDP wrap of this
    object synchronises all gradients during distributed training.

    Parameters
    ----------
    gnn_type : str
        'egnn', 'cpmp', or 'se3t'.
    d_atom : int
        Atom feature dimension from featurization.
    d_gnn : int
        GNN encoder output dimension.
    d_model : int
        Conformer Transformer width.
    n_tf_heads, n_tf_layers : int
        Conformer Transformer hyperparameters.
    dropout : float
    pooling : str
        'cls' or 'mean'.
    mode : str
        'ensemble' or 'standalone'.
    use_bond_type : bool
    gnn_kwargs : dict
        Forwarded to the selected GNN backbone.
    """

    def __init__(
        self,
        gnn_type: str,
        d_atom: int,
        d_gnn: int,
        d_model: int,
        n_tf_heads: int,
        n_tf_layers: int,
        dropout: float,
        pooling: str,
        head_output_activation: nn.Module,
        mode: str = "ensemble",
        use_bond_type: bool = False,
        head_d_hidden: int | None = None,
        head_dropout: float | None = None,
        post_pool_bn: bool = True,  ## NEW: toggle post-pool BatchNorm
        pre_transformer_bn: bool = True,  ## NEW: toggle pre-transformer BatchNorm
        aux_n_features: int = 0,
        aux_d_hidden: int = 128,
        aux_dropout: float = 0.1,
        **gnn_kwargs,
    ):
        super().__init__()
        self.gnn_type = gnn_type
        self.pooling = pooling
        self.mode = mode
        self.use_bond_type = use_bond_type
        self.aux_n_features = aux_n_features

        if gnn_type == "egnn":
            from src.networks.egnn_backbone import EGNNBackbone

            egnn_kwargs = {k: v for k, v in gnn_kwargs.items()
                          if k in ("n_layers", "in_edge_nf", "residual", "attention", "normalize")}
            if use_bond_type:
                egnn_kwargs["in_edge_nf"] = 4
            self.backbone = EGNNBackbone(
                in_node_nf=d_atom,
                hidden_nf=d_gnn,
                **egnn_kwargs,
            )
        elif gnn_type == "cpmp":
            from src.networks.cpmp_backbone import CPMPBackbone

            cpmp_kwargs = {k: v for k, v in gnn_kwargs.items()
                          if k in ("N", "h", "dropout", "lambda_attention", "lambda_distance",
                                    "trainable_lambda", "N_dense", "leaky_relu_slope",
                                    "aggregation_type", "dense_output_nonlinearity",
                                    "distance_matrix_kernel", "use_edge_features",
                                    "integrated_distances", "d_edge", "scale_norm", "init_type",
                                    "one_hot_formal_charge")}
            if use_bond_type:
                cpmp_kwargs["use_edge_features"] = True
                cpmp_kwargs["d_edge"] = 4
            self.backbone = CPMPBackbone(
                d_atom=d_atom,
                d_model=d_gnn,
                **cpmp_kwargs,
            )
        elif gnn_type == "se3t":
            from src.networks.se3t_backbone import SE3TBackbone

            se3t_kwargs = {k: v for k, v in gnn_kwargs.items()
                          if k in ("num_layers", "num_channels", "num_degrees",
                                    "num_heads", "channels_div", "norm",
                                    "use_layer_norm", "low_memory")}
            if use_bond_type:
                se3t_kwargs["edge_channels"] = 4
            self.backbone = SE3TBackbone(
                in_node_nf=d_atom,
                d_gnn=d_gnn,
                **se3t_kwargs,
            )
        elif gnn_type == "painn":
            from src.networks.painn_backbone import PaiNNBackbone

            painn_kwargs = {k: v for k, v in gnn_kwargs.items()
                           if k in ("n_layers", "n_rbf", "cutoff")}
            self.backbone = PaiNNBackbone(
                d_atom=d_atom,
                hidden_nf=d_gnn,
                **painn_kwargs,
            )
        elif gnn_type == "gemnet":
            from src.networks.gemnet_backbone import GemNetTBackbone

            gemnet_kwargs = {k: v for k, v in gnn_kwargs.items()
                            if k in ("num_spherical", "num_radial", "num_blocks",
                                     "emb_size_edge", "emb_size_trip", "emb_size_rbf",
                                     "emb_size_cbf", "emb_size_bil_trip",
                                     "num_before_skip", "num_after_skip",
                                     "num_concat", "num_atom", "cutoff", "max_neighbors",
                                     "shared_blocks")}  ## CHANGED: added shared_blocks
            self.backbone = GemNetTBackbone(
                d_atom=d_atom,
                emb_size_atom=d_gnn,
                **gemnet_kwargs,
            )
        elif gnn_type == "dimenet":
            from src.networks.dimenet_backbone import DimeNetPPBackbone

            dimenet_kwargs = {k: v for k, v in gnn_kwargs.items()
                             if k in ("hidden_channels", "out_channels", "num_blocks",
                                      "int_emb_size", "basis_emb_size", "out_emb_channels",
                                      "num_spherical", "num_radial", "cutoff",
                                      "max_num_neighbors", "num_before_skip",
                                      "num_after_skip", "num_output_layers")}
            self.backbone = DimeNetPPBackbone(
                d_atom=d_atom,
                **dimenet_kwargs,
            )
        else:
            raise ValueError(f"Unknown gnn_type: {gnn_type!r}. Choose 'egnn', 'cpmp', 'se3t', 'painn', 'gemnet', or 'dimenet'.")

        ## CHANGED: BN layers are now config-switchable
        self.post_pool_bn = nn.BatchNorm1d(d_gnn) if post_pool_bn else None
        self.proj = nn.Linear(d_gnn, d_model) if d_gnn != d_model else nn.Identity()
        self.pre_transformer_bn = nn.BatchNorm1d(d_model) if (pre_transformer_bn and mode == "ensemble") else None
        ## END CHANGED
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        self.conformer_encoder = ConformerTransformerEncoder(
            d_model=d_model,
            n_heads=n_tf_heads,
            n_layers=n_tf_layers,
            dropout=dropout,
        )
        self.head = MLPHead(
            d_model,
            head_d_hidden if head_d_hidden is not None else d_model // 2,
            head_dropout if head_dropout is not None else dropout,
            output_activation=head_output_activation,
        )

        # Auxiliary per-conformer prediction head (predicts per-frame descriptors)
        if aux_n_features > 0:
            self.aux_head = nn.Sequential(
                nn.Linear(d_model, aux_d_hidden),
                nn.GELU(),
                nn.Dropout(aux_dropout),
                nn.Linear(aux_d_hidden, aux_n_features),
            )
        else:
            self.aux_head = None

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------

    def _encode_conformers_egnn(self, batch: dict) -> torch.Tensor:
        """Encode all conformers with EGNN via a single batched GNN call.

        Expects batch to contain:
            'node_feat'  : Tensor (B, N_conf, N_atoms, F)
            'coords'     : Tensor (B, N_conf, N_atoms, 3)
            'atom_mask'  : BoolTensor (B, N_atoms) -- strongly recommended for padded batches
            'bond_type'  : LongTensor (B, N_conf, N_atoms, N_atoms) -- optional

        Returns
        -------
        Tensor  (B, N_conf, d_gnn)
        """
        node_feat = batch["node_feat"]       # (B, N_conf, N_atoms, F)
        coords = batch["coords"]             # (B, N_conf, N_atoms, 3)
        B, N_conf, N_atoms, F = node_feat.shape

        # Flatten: treat each (molecule, conformer) pair as one independent graph
        h = node_feat.view(B * N_conf, N_atoms, F)  # (B*N_conf, N_atoms, F)
        x = coords.view(B * N_conf, N_atoms, 3)     # (B*N_conf, N_atoms, 3)

        # Flat atom layout: (B*N_conf * N_atoms, ...)
        h_flat = h.view(B * N_conf * N_atoms, F)
        x_flat = x.view(B * N_conf * N_atoms, 3)

        edges, _ = get_edges_batch(N_atoms, B * N_conf, device=node_feat.device)

        # Strip edges that touch padded atoms so they cannot corrupt real-atom messages
        atom_mask = batch["atom_mask"]  # (B, N_atoms) BoolTensor
        node_valid = atom_mask.unsqueeze(1).expand(-1, N_conf, -1).reshape(B * N_conf * N_atoms)
        row_e, col_e = edges
        keep = node_valid[row_e] & node_valid[col_e]
        edges = [row_e[keep], col_e[keep]]

        # Build per-edge bond type features if enabled
        edge_attr = None
        if self.use_bond_type and "bond_type" in batch:
            bt = batch["bond_type"]  # (B, N_conf, N_atoms, N_atoms)
            bt_oh = bond_type_to_one_hot(bt)  # (B, N_conf, N_atoms, N_atoms, 4)
            bt_flat = bt_oh.view(B * N_conf, N_atoms, N_atoms, 4)
            row_e, col_e = edges
            graph_ids = row_e // N_atoms
            local_row = row_e % N_atoms
            local_col = col_e % N_atoms
            edge_attr = bt_flat[graph_ids, local_row, local_col]  # (n_edges, 4)

        h_flat = self.backbone(h_flat, x_flat, edges, edge_attr)  # (B*N_conf*N_atoms, hidden_nf)

        # Atom-level sum pool: sum over real atoms only
        h_graphs = h_flat.view(B * N_conf, N_atoms, -1)  # (B*N_conf, N_atoms, d)
        mask_bc = atom_mask.unsqueeze(1).expand(-1, N_conf, -1).reshape(B * N_conf, N_atoms, 1).to(dtype=h_graphs.dtype)
        atom_pooled = (h_graphs * mask_bc).sum(dim=1)
        return atom_pooled.view(B, N_conf, -1)  # (B, N_conf, d_gnn)

    def _encode_conformers_painn(self, batch: dict) -> torch.Tensor:
        """Encode all conformers with PaiNN via a single batched call.

        Same input format as EGNN. PaiNN ignores bond_type — geometry is
        captured through equivariant direction vectors, not edge features.

        Returns
        -------
        Tensor  (B, N_conf, d_gnn)
        """
        node_feat = batch["node_feat"]       # (B, N_conf, N_atoms, F)
        coords = batch["coords"]             # (B, N_conf, N_atoms, 3)
        B, N_conf, N_atoms, F = node_feat.shape

        h_flat = node_feat.view(B * N_conf * N_atoms, F)
        x_flat = coords.view(B * N_conf * N_atoms, 3)

        edges, _ = get_edges_batch(N_atoms, B * N_conf, device=node_feat.device)

        # Strip edges touching padded atoms
        atom_mask = batch["atom_mask"]  # (B, N_atoms)
        node_valid = atom_mask.unsqueeze(1).expand(-1, N_conf, -1).reshape(B * N_conf * N_atoms)
        row_e, col_e = edges
        keep = node_valid[row_e] & node_valid[col_e]
        edges = [row_e[keep], col_e[keep]]

        h_flat = self.backbone(h_flat, x_flat, edges)  # (B*N_conf*N_atoms, hidden_nf)

        # Atom-level sum pool over real atoms
        h_graphs = h_flat.view(B * N_conf, N_atoms, -1)
        mask_bc = atom_mask.unsqueeze(1).expand(-1, N_conf, -1).reshape(B * N_conf, N_atoms, 1).to(dtype=h_graphs.dtype)
        atom_pooled = (h_graphs * mask_bc).sum(dim=1)
        return atom_pooled.view(B, N_conf, -1)  # (B, N_conf, d_gnn)

    def _encode_conformers_cpmp(self, batch: dict) -> torch.Tensor:
        """Encode all conformers with CPMP via a single batched GNN call.

        Expects batch to contain:
            'node_feat'      : Tensor (B, N_conf, N_atoms, F)
            'adj'            : Tensor (B, N_conf, N_atoms, N_atoms)
            'dist'           : Tensor (B, N_conf, N_atoms, N_atoms)
            'atom_mask'      : BoolTensor (B, N_atoms)
            'bond_type'      : LongTensor (B, N_conf, N_atoms, N_atoms) -- optional

        Returns
        -------
        Tensor  (B, N_conf, d_gnn)
        """
        node_feat = batch["node_feat"]   # (B, N_conf, N_atoms, F)
        adj = batch["adj"]               # (B, N_conf, N_atoms, N_atoms)
        dist = batch["dist"]             # (B, N_conf, N_atoms, N_atoms)
        atom_mask = batch["atom_mask"]   # (B, N_atoms)
        B, N_conf, N_atoms, F = node_feat.shape

        # Flatten conformer dimension: (B*N_conf, N_atoms, ...)
        src = node_feat.view(B * N_conf, N_atoms, F)
        adj_flat = adj.view(B * N_conf, N_atoms, N_atoms)
        dist_flat = dist.view(B * N_conf, N_atoms, N_atoms)

        # Repeat atom mask for each conformer
        src_mask = atom_mask.unsqueeze(1).expand(-1, N_conf, -1).reshape(B * N_conf, N_atoms)

        # Build edge attention features from bond types if enabled
        edges_att = None
        if self.use_bond_type and "bond_type" in batch:
            bt = batch["bond_type"]  # (B, N_conf, N_atoms, N_atoms)
            bt_oh = bond_type_to_one_hot(bt)  # (B, N_conf, N_atoms, N_atoms, 4)
            bt_flat = bt_oh.view(B * N_conf, N_atoms, N_atoms, 4)
            edges_att = bt_flat.permute(0, 3, 1, 2)  # (B*N_conf, 4, N_atoms, N_atoms)

        graph_emb = self.backbone(src, src_mask, adj_flat, dist_flat, edges_att)  # (B*N_conf, d_gnn)
        return graph_emb.view(B, N_conf, -1)  # (B, N_conf, d_gnn)

    def _encode_conformers_se3t(self, batch: dict) -> torch.Tensor:
        """Encode all conformers with SE3-Transformer via batched calls.

        Expects batch to contain:
            'node_feat'      : Tensor (B, N_conf, N_atoms, F)
            'coords'         : Tensor (B, N_conf, N_atoms, 3)
            'atom_mask'      : BoolTensor (B, N_atoms) -- optional
            'bond_type'      : LongTensor (B, N_conf, N_atoms, N_atoms) -- optional

        Returns
        -------
        Tensor  (B, N_conf, d_gnn)
        """
        node_feat = batch["node_feat"]   # (B, N_conf, N_atoms, F)
        coords = batch["coords"]         # (B, N_conf, N_atoms, 3)
        atom_mask = batch["atom_mask"]  # (B, N_atoms) BoolTensor
        B, N_conf, N_atoms, F = node_feat.shape

        # Flatten: treat each (molecule, conformer) pair as one graph
        h = node_feat.view(B * N_conf, N_atoms, F)
        x = coords.view(B * N_conf, N_atoms, 3)

        # Expand atom_mask to cover all conformers
        mask = atom_mask.unsqueeze(1).expand(-1, N_conf, -1).reshape(B * N_conf, N_atoms)

        # Build bond type tensor if enabled
        bt_flat = None
        if self.use_bond_type and "bond_type" in batch:
            bt = batch["bond_type"]  # (B, N_conf, N_atoms, N_atoms)
            bt_flat = bt.view(B * N_conf, N_atoms, N_atoms)

        graph_emb = self.backbone(h, x, node_mask=mask, bond_type=bt_flat)  # (B*N_conf, d_gnn)
        return graph_emb.view(B, N_conf, -1)  # (B, N_conf, d_gnn)

    def _encode_conformers_gemnet(self, batch: dict) -> torch.Tensor:
        """Encode all conformers with GemNet-T.

        GemNet uses radius_graph internally, so we strip padded atoms and
        process each conformer-graph in a single batched call using PyG batch.

        Returns
        -------
        Tensor  (B, N_conf, d_gnn)
        """
        node_feat = batch["node_feat"]       # (B, N_conf, N_atoms, F)
        coords = batch["coords"]             # (B, N_conf, N_atoms, 3)
        atom_mask = batch["atom_mask"]        # (B, N_atoms)
        B, N_conf, N_atoms, F = node_feat.shape

        # Flatten all conformers
        h_flat = node_feat.view(B * N_conf * N_atoms, F)
        x_flat = coords.view(B * N_conf * N_atoms, 3)

        # Build per-graph batch index for radius_graph inside GemNet
        # Each conformer is a separate graph: graph_id = b * N_conf + c
        graph_id = torch.arange(B * N_conf, device=node_feat.device)
        batch_idx = graph_id.repeat_interleave(N_atoms)  # (B*N_conf*N_atoms,)

        # Mask out padded atoms
        node_valid = atom_mask.unsqueeze(1).expand(-1, N_conf, -1).reshape(B * N_conf * N_atoms)
        valid_indices = node_valid.nonzero(as_tuple=True)[0]

        h_valid = h_flat[valid_indices]
        x_valid = x_flat[valid_indices]
        batch_valid = batch_idx[valid_indices]

        # Renumber batch indices to be contiguous (required by radius_graph)
        # They should already be contiguous if padding is at the end of each graph
        h_out_valid = self.backbone(h_valid, x_valid, batch=batch_valid)  # GemNet uses radius_graph internally

        # Scatter valid atom embeddings back to padded positions
        h_out = torch.zeros(B * N_conf * N_atoms, h_out_valid.size(1),
                            device=h_out_valid.device, dtype=h_out_valid.dtype)
        h_out[valid_indices] = h_out_valid

        # Atom-level sum pool over real atoms
        h_graphs = h_out.view(B * N_conf, N_atoms, -1)
        mask_bc = atom_mask.unsqueeze(1).expand(-1, N_conf, -1).reshape(
            B * N_conf, N_atoms, 1).to(dtype=h_graphs.dtype)
        atom_pooled = (h_graphs * mask_bc).sum(dim=1)
        return atom_pooled.view(B, N_conf, -1)  # (B, N_conf, d_gnn)

    def _encode_conformers_dimenet(self, batch: dict) -> torch.Tensor:
        """Encode all conformers with DimeNet++.

        Same approach as GemNet: strip padded atoms, build batch tensor,
        let DimeNet++ use radius_graph internally.

        Returns
        -------
        Tensor  (B, N_conf, d_gnn)
        """
        node_feat = batch["node_feat"]
        coords = batch["coords"]
        atom_mask = batch["atom_mask"]
        B, N_conf, N_atoms, F = node_feat.shape

        h_flat = node_feat.view(B * N_conf * N_atoms, F)
        x_flat = coords.view(B * N_conf * N_atoms, 3)

        graph_id = torch.arange(B * N_conf, device=node_feat.device)
        batch_idx = graph_id.repeat_interleave(N_atoms)

        node_valid = atom_mask.unsqueeze(1).expand(-1, N_conf, -1).reshape(B * N_conf * N_atoms)
        valid_indices = node_valid.nonzero(as_tuple=True)[0]

        h_valid = h_flat[valid_indices]
        x_valid = x_flat[valid_indices]
        batch_valid = batch_idx[valid_indices]

        h_out_valid = self.backbone(h_valid, x_valid, batch=batch_valid)

        h_out = torch.zeros(B * N_conf * N_atoms, h_out_valid.size(1),
                            device=h_out_valid.device, dtype=h_out_valid.dtype)
        h_out[valid_indices] = h_out_valid

        h_graphs = h_out.view(B * N_conf, N_atoms, -1)
        mask_bc = atom_mask.unsqueeze(1).expand(-1, N_conf, -1).reshape(
            B * N_conf, N_atoms, 1).to(dtype=h_graphs.dtype)
        atom_pooled = (h_graphs * mask_bc).sum(dim=1)
        return atom_pooled.view(B, N_conf, -1)

    def _encode_conformers(self, batch: dict) -> torch.Tensor:
        """Dispatch to the correct encoder and return (B, N_conf, d_model)."""
        if self.gnn_type == "egnn":
            tokens = self._encode_conformers_egnn(batch)
        elif self.gnn_type == "cpmp":
            tokens = self._encode_conformers_cpmp(batch)
        elif self.gnn_type == "painn":
            tokens = self._encode_conformers_painn(batch)
        elif self.gnn_type == "gemnet":
            tokens = self._encode_conformers_gemnet(batch)
        elif self.gnn_type == "dimenet":
            tokens = self._encode_conformers_dimenet(batch)
        else:
            tokens = self._encode_conformers_se3t(batch)
        ## CHANGED: skip post-pool BN when disabled
        if self.post_pool_bn is not None:
            B, N_conf, d = tokens.shape
            tokens = self.post_pool_bn(tokens.view(B * N_conf, d)).view(B, N_conf, d)
        ## END CHANGED
        return self.proj(tokens)  # (B, N_conf, d_model)

    def extract_features(self, batch: dict) -> torch.Tensor:
        """Return per-conformer embeddings without prediction (post-backbone).

        Returns
        -------
        Tensor  (B, N_conf, d_model)
        """
        return self._encode_conformers(batch)

    def extract_features_post_bn(self, batch: dict) -> torch.Tensor:
        """Return per-conformer embeddings after BatchNorm (ensemble mode only).

        Returns
        -------
        Tensor  (B, N_conf, d_model)
        """
        tokens = self._encode_conformers(batch)
        if self.pre_transformer_bn is not None:
            B, N_conf, d = tokens.shape
            tokens = self.pre_transformer_bn(tokens.view(B * N_conf, d)).view(B, N_conf, d)
        return tokens

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Full forward pass.

        Parameters
        ----------
        batch : dict with keys:
            (EGNN)  'node_feat', 'coords', 'atom_mask'
            (CPMP)  'node_feat', 'adj', 'dist', 'atom_mask'
            (SE3T)  'node_feat', 'coords', 'atom_mask'

        Returns
        -------
        dict with keys:
            'pred'     : Tensor (B, 1)
            'aux_pred' : Tensor (B, N_conf, N_aux) — only if aux_head is active
        """
        tokens = self._encode_conformers(batch)  # (B, N_conf, d_model)
        B = tokens.size(0)

        # Auxiliary predictions branch off pre-transformer conformer embeddings
        result: dict[str, torch.Tensor] = {}
        if self.aux_head is not None:
            result["aux_pred"] = self.aux_head(tokens)  # (B, N_conf, N_aux)

        # ---- Standalone mode: conformer-level mean pool ----
        if self.mode == "standalone":
            conf_preds = self.head(tokens)  # (B, N_conf, 1)
            result["pred"] = conf_preds.mean(dim=1)  # (B, 1)
            return result

        # ---- Ensemble mode: BatchNorm across all conformers in the mini-batch ----
        ## CHANGED: skip pre-transformer BN when disabled
        if self.pre_transformer_bn is not None:
            B, N_conf, d = tokens.shape
            tokens = self.pre_transformer_bn(tokens.view(B * N_conf, d)).view(B, N_conf, d)
        ## END CHANGED

        # ---- Ensemble mode: conformer transformer ----
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, d_model)
        tokens = torch.cat([cls, tokens], dim=1)  # (B, N_conf+1, d_model)

        out = self.conformer_encoder(tokens)  # (B, N_conf+1, d_model)

        if self.pooling == "cls":
            conf_pooled = out[:, 0, :]
        else:
            conf_pooled = out[:, 1:, :].mean(dim=1)

        result["pred"] = self.head(conf_pooled)  # (B, 1)
        return result


class CycloFormerModule(CycloFormerTrainingMixin):
    """CycloFormer model: thin shell that holds CycloFormerCore and training state.

    All learnable parameters live in ``self.model`` (a CycloFormerCore instance).
    Wrapping ``self.model`` in DDP is sufficient to synchronise every gradient
    in distributed training.

    Parameters
    ----------
    gnn_type : str
        'egnn', 'cpmp', or 'se3t'.
    d_atom : int
    d_gnn : int
    d_model : int
    n_tf_heads, n_tf_layers : int
    dropout : float
    pooling : str
    device : torch.device
    local_rank : int
    mode : str
    use_bond_type : bool
    gnn_kwargs : dict
    """

    ## Each entry returns (output_activation, loss_fn).
    ## The activation is wired into MLPHead; the loss is used for training.
    _LOSS_MAP = {
        "l1": (nn.Identity, nn.L1Loss),
        "tanh_l1": (nn.Tanh, nn.L1Loss),
        "mse": (nn.Identity, nn.MSELoss),
        "censored_asym_l1": (nn.Identity, CensoredAsymL1Loss),
    }

    def __init__(
        self,
        gnn_type: str,
        d_atom: int,
        d_gnn: int,
        d_model: int,
        n_tf_heads: int,
        n_tf_layers: int,
        dropout: float,
        pooling: str,
        device,
        local_rank: int,
        mode: str = "ensemble",
        use_bond_type: bool = False,
        loss: str = "l1",
        loss_slope: float | None = None,
        loss_floor_val: float | None = None,
        loss_ceil_val: float | None = None,
        head_d_hidden: int | None = None,
        head_dropout: float | None = None,
        aux_n_features: int = 0,
        aux_d_hidden: int = 128,
        aux_dropout: float = 0.1,
        aux_weights: list[float] | None = None,
        aux_feature_names: list[str] | None = None,
        **gnn_kwargs,
    ):
        self.device = device
        self.local_rank = local_rank
        self.optimizer = None
        self.lr_scheduler = None
        self.aux_weights = aux_weights
        self.aux_feature_names = aux_feature_names or []
        if loss not in self._LOSS_MAP:
            raise ValueError(
                f"Unknown loss {loss!r}. Choose from {list(self._LOSS_MAP.keys())}."
            )
        act_cls, loss_cls = self._LOSS_MAP[loss]
        self.model = CycloFormerCore(
            gnn_type=gnn_type,
            d_atom=d_atom,
            d_gnn=d_gnn,
            d_model=d_model,
            n_tf_heads=n_tf_heads,
            n_tf_layers=n_tf_layers,
            dropout=dropout,
            pooling=pooling,
            mode=mode,
            use_bond_type=use_bond_type,
            head_d_hidden=head_d_hidden,
            head_dropout=head_dropout,
            head_output_activation=act_cls(),
            aux_n_features=aux_n_features,
            aux_d_hidden=aux_d_hidden,
            aux_dropout=aux_dropout,
            **gnn_kwargs,
        )
        if loss == "censored_asym_l1":
            if loss_slope is None or loss_floor_val is None or loss_ceil_val is None:
                raise ValueError(
                    "loss='censored_asym_l1' requires loss_slope, loss_floor_val, "
                    "and loss_ceil_val."
                )
            self.loss_fn = loss_cls(
                slope=loss_slope,
                floor_val=loss_floor_val,
                ceil_val=loss_ceil_val,
            )
        else:
            self.loss_fn = loss_cls()

    @classmethod
    def from_config(cls, config: dict, d_atom: int, device, local_rank: int) -> "CycloFormerModule":
        """Instantiate CycloFormerModule from a config dict.

        Parameters
        ----------
        config : dict
            Full config (must contain 'gnn' and 'conformer_transformer' keys).
        d_atom : int
            Atom feature dimension from the dataset featurizer.
        device : torch.device
        local_rank : int
        """
        gnn_cfg = config["gnn"]
        tf_cfg = config["conformer_transformer"]

        gnn_type = gnn_cfg["type"]
        backbone_cfg: dict = gnn_cfg[gnn_type]

        if gnn_type in ("egnn", "painn"):
            d_gnn = backbone_cfg["hidden_nf"]
        elif gnn_type == "se3t":
            d_gnn = backbone_cfg["num_degrees"] * backbone_cfg["num_channels"]
        elif gnn_type == "gemnet":
            d_gnn = backbone_cfg.get("emb_size_atom", 128)
        elif gnn_type == "dimenet":
            d_gnn = backbone_cfg.get("out_channels", 128)
        else:
            d_gnn = backbone_cfg["d_model"]

        # Filter keys that overlap with explicit CycloFormerModule/Core params.
        # - d_model: backbone's d_model is already captured in d_gnn
        # - dropout: backbone dropout passes through gnn_kwargs but conflicts
        #   with the conformer_transformer dropout param; the backbone __init__
        #   defaults match the config values (0.1), so filtering is safe.
        gnn_kwargs = {k: v for k, v in backbone_cfg.items()
                      if k not in ("d_model", "dropout")}

        head_cfg = config.get("head", {})
        tc = config.get("training", {})

        loss_name = tc.get("loss", "l1")
        closs_cfg = tc.get("censored_loss", {}) if loss_name == "censored_asym_l1" else {}

        # Auxiliary task configuration
        aux_cfg = config.get("auxiliary", {})
        aux_weights_dict = aux_cfg.get("weights", {})
        aux_feature_names = aux_cfg.get("features", [])
        aux_weights = [aux_weights_dict.get(f, 0.0) for f in aux_feature_names]
        aux_n_features = len(aux_feature_names) if any(w > 0 for w in aux_weights) else 0
        aux_head_cfg = aux_cfg.get("head", {})

        return cls(
            gnn_type=gnn_type,
            d_atom=d_atom,
            d_gnn=d_gnn,
            d_model=tf_cfg["d_model"],
            n_tf_heads=tf_cfg["n_heads"],
            n_tf_layers=tf_cfg["n_layers"],
            dropout=tf_cfg["dropout"],
            pooling=tf_cfg["pooling"],
            device=device,
            local_rank=local_rank,
            mode=gnn_cfg["mode"],
            use_bond_type=gnn_cfg["use_bond_type"],
            post_pool_bn=gnn_cfg.get("post_pool_bn", True),  ## CHANGED: pass BN toggles
            pre_transformer_bn=gnn_cfg.get("pre_transformer_bn", True),  ## CHANGED
            loss=loss_name,
            loss_slope=closs_cfg.get("slope"),
            loss_floor_val=closs_cfg.get("floor_val"),
            loss_ceil_val=closs_cfg.get("ceil_val"),
            head_d_hidden=head_cfg.get("d_hidden"),
            head_dropout=head_cfg.get("dropout"),
            aux_n_features=aux_n_features,
            aux_d_hidden=aux_head_cfg.get("d_hidden", 128),
            aux_dropout=aux_head_cfg.get("dropout", 0.1),
            aux_weights=aux_weights if aux_n_features > 0 else None,
            aux_feature_names=aux_feature_names if aux_n_features > 0 else None,
            **gnn_kwargs,
        )

    def extract_features(self, batch: dict) -> torch.Tensor:
        """Return per-conformer embeddings (B, N_conf, d_model)."""
        # DDP wraps model in .module; unwrap to access CycloFormerCore methods
        core: CycloFormerCore = getattr(self.model, "module", self.model)  # type: ignore[assignment]
        return core.extract_features(batch)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Full forward pass → dict with 'pred' (B, 1) and optionally 'aux_pred'."""
        return self.model(batch)
