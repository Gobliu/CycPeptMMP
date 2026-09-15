"""The one MLP body shared by every prediction head.

``ScalarHead`` (Single) and the four pair heads (Pair) all end in this
stack; they differ only in what they feed it, in the hidden width they ask
for, and in how many blocks the first layer is cut into. Keeping the body
here means a change to the layer stack happens once, for both modes.
"""

import torch
from torch import nn


def block_mlp(in_dim: int, hidden_dim: int, dropout: float, n_blocks: int) -> nn.Sequential:
    """3 linear layers (2 hidden + 1 output) with ReLU + dropout between them.

        in_dim ─ Linear* ─-> hidden_dim ─ ReLU ─ Dropout ─ Linear ─-> hidden_dim
               ─ ReLU ─ Dropout ─ Linear ─-> 1

    ``n_blocks`` shapes the first layer only. With ``n_blocks == 1`` it is a
    plain ``nn.Linear``. With ``n_blocks > 1`` it is a ``BlockLinear``: the
    input is cut into that many equal slices, each mapped by its own linear
    map into an equal slice of the hidden layer, and the slices first
    meet in the second layer. The pair heads present their input as blocks
    (``[f_A, f_B, f_A - f_B, f_A * f_B]`` is four), so ``n_blocks`` equal to
    the block count projects every block on its own.
    """
    if n_blocks < 1:
        raise ValueError(f"n_blocks must be >= 1; got {n_blocks}")
    if in_dim % n_blocks or hidden_dim % n_blocks:
        raise ValueError(
            f"block_mlp: in_dim ({in_dim}) and hidden_dim ({hidden_dim}) must both be "
            f"multiples of n_blocks ({n_blocks}) so the first layer splits into equal blocks"
        )
    first_layer = (
        nn.Linear(in_dim, hidden_dim) if n_blocks == 1
        else BlockLinear(in_dim, hidden_dim, n_blocks)
    )
    return nn.Sequential(
        first_layer,
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )


class BlockLinear(nn.Module):
    """Block-diagonal linear layer: ``n_blocks`` independent linear maps on equal input slices.

    Slice ``b`` of the input, ``in_dim / n_blocks`` wide, is mapped onto slice
    ``b`` of the output, ``out_dim / n_blocks`` wide, and no input slice sees
    another. PyTorch has no grouped ``Linear``, but a grouped ``Conv1d`` with
    kernel size 1 is exactly that, so this class is that convolution plus the
    reshape from ``(B, in_dim)`` to the ``(B, in_dim, 1)`` it expects and back.
    It holds ``1 / n_blocks`` of a full ``Linear``'s parameters, and each
    block is initialized by its own fan-in like any ``Linear``.
    """

    def __init__(self, in_dim: int, out_dim: int, n_blocks: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_blocks = n_blocks
        # Conv1d raises on its own if in_dim or out_dim is not divisible by n_blocks.
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size=1, groups=n_blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.unsqueeze(-1)).squeeze(-1)

    def extra_repr(self) -> str:
        return f"in_dim={self.in_dim}, out_dim={self.out_dim}, n_blocks={self.n_blocks}"
