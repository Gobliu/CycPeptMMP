"""The one MLP body shared by every prediction head.

``ScalarHead`` (Single) and the four pair heads (Pair) all end in this
stack; they differ only in what they feed it and in the hidden width they
ask for. Keeping the body here means a change to the layer stack happens
once, for both modes.
"""

from torch import nn


def three_linear_mlp(in_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    """3 linear layers (2 hidden + 1 output) with ReLU + dropout between them.

    Single passes ``4 * D`` as ``hidden_dim`` and the pair heads pass ``D``,
    where ``D`` is the backbone feature width; see the callers for why.

        in_dim ─ Linear ─-> hidden_dim ─ ReLU ─ Dropout ─ Linear ─-> hidden_dim
               ─ ReLU ─ Dropout ─ Linear ─-> 1
    """
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )
