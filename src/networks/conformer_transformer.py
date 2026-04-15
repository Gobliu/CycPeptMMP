"""Conformer-level Transformer encoder and MLP prediction head."""

import torch
import torch.nn as nn


class ConformerTransformerEncoder(nn.Module):
    """Transformer encoder over conformer token sequences.

    Conformers are an unordered set — no positional encoding is used.
    The CLS token (if prepended) is distinguished by its learned value,
    not by position.

    Parameters
    ----------
    d_model : int
        Token embedding dimension.
    n_heads : int
        Number of attention heads.
    n_layers : int
        Number of Transformer encoder layers.
    dropout : float
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # norm_first=True disables nested tensors internally, so opt out explicitly
        # to avoid the repeated PyTorch warning during test/model construction.
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        tokens : Tensor  (B, seq_len, d_model)
            Sequence of conformer embeddings + CLS token prepended.
        key_padding_mask : BoolTensor or None  (B, seq_len)
            True for positions to **ignore** (padding). The CLS token position
            should always be False (not masked).

        Returns
        -------
        Tensor  (B, seq_len, d_model)
        """
        tokens = self.dropout(tokens)
        return self.transformer(tokens, src_key_padding_mask=key_padding_mask)


class MLPHead(nn.Module):
    """Two-layer MLP regression head.

    Parameters
    ----------
    d_in : int
    d_hidden : int
    dropout : float
    """

    def __init__(self, d_in: int, d_hidden: int, dropout: float, output_activation: str = "none"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, 1),
        )
        ## CHANGED: configurable output activation
        activations = {"none": None, "tanh": nn.Tanh()}
        if output_activation not in activations:
            raise ValueError(f"Unknown output_activation: {output_activation!r}. Choose from {list(activations)}")
        self.output_activation = activations[output_activation]
        ## END CHANGED

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        ## CHANGED: apply output activation if set
        if self.output_activation is not None:
            out = self.output_activation(out)
        ## END CHANGED
        return out
