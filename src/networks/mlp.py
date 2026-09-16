"""The one MLP body shared by every prediction head.

``ScalarHead`` (Single) and the four pair heads (Pair) all end in one of the
bodies below; they differ only in what they feed it and in the hidden width
they ask for. Keeping the bodies here means a change to the layer stack
happens once, for both modes. ``head_body`` picks the body from
``head.body`` in the config; absent means ``three_linear``.
"""

from torch import nn

BODY_KINDS = ("three_linear", "three_linear_skip")


def head_body(head_cfg: dict, in_dim: int, hidden_dim: int) -> nn.Sequential:
    """Build the body named by ``head_cfg['body']`` (absent == ``three_linear``)."""
    body = head_cfg.get("body", "three_linear")
    if body == "three_linear":
        return three_linear_mlp(in_dim, hidden_dim, head_cfg["dropout"])
    if body == "three_linear_skip":
        return three_linear_skip_mlp(in_dim, hidden_dim, head_cfg["bottleneck_dim"], head_cfg["dropout"])
    raise ValueError(f"head.body must be one of {list(BODY_KINDS)}; got {body!r}")


def three_linear_mlp(in_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    """3 linear layers (2 hidden + 1 output) with ReLU + dropout between them.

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


def three_linear_skip_mlp(
    in_dim: int, hidden_dim: int, bottleneck_dim: int, dropout: float,
) -> nn.Sequential:
    """``three_linear_mlp`` with its middle Linear replaced by a skip-wrapped bottleneck.

        in_dim ─ Linear ─-> hidden_dim ─ ReLU ─ Dropout ─ BottleneckSkip ─-> hidden_dim
               ─ ReLU ─ Dropout ─ Linear ─-> 1

    ``BottleneckSkip`` is ``x + up(dropout(relu(down(x))))`` with ``down``
    hidden -> bottleneck and ``up`` bottleneck -> hidden. Same three
    positions as the plain body (indices 0, 3, 6 of the Sequential), so the
    two bodies differ only in what sits at index 3. At hidden 1200 and
    bottleneck 600 the parameter count matches the plain body to within one
    bias vector, which is what makes the two comparable.
    """
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        BottleneckSkip(hidden_dim, bottleneck_dim, dropout),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )


class BottleneckSkip(nn.Module):
    """``x + up(dropout(relu(down(x))))``: a bottleneck branch with an identity skip.

    ``up`` starts at zero, so the block is the identity at initialization and
    the head computes what the plain body would with its middle layer removed.
    Training then decides how much of the branch to use; the skip path is
    never dropped, only the branch is regularized.
    """

    def __init__(self, hidden_dim: int, bottleneck_dim: int, dropout: float) -> None:
        super().__init__()
        self.down = nn.Linear(hidden_dim, bottleneck_dim)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck_dim, hidden_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(self.drop(self.act(self.down(x))))
