"""Signed permeability shift of each mutation axis, oriented by chemistry.

The pair graph stores an edge as ``(id_i, id_j)`` in whatever order the build
enumerated the two peptides, so ``pampa_diff = y_i - y_j`` has an arbitrary sign.
Averaging it over the single-axis edges of an axis therefore measures storage
order, not chemistry. It happens to come out near the right answer for
N-methylation only because the two largest sources store the methylated peptide
as ``id_i`` about 96% of the time, while Furukawa stores it that way 0% of the
time and enters the pooled mean with its sign inverted.

This orients every edge from its own monomer pair before averaging:

  methyl   N-methylated minus parent, a direction the chemistry defines.
  stereo   D minus L, likewise.
  side_chain, main_chain
           no canonical direction -- neither "Ala to Val" nor an alpha-amino acid
           to a peptoid has a privileged side -- so only the magnitude is
           reported, which is what a "plus or minus" figure in the text means.

Edges with a clipped endpoint are excluded: their observed difference is a bound,
so including them shrinks a signed mean towards zero by an unknown amount. The
count excluded is printed beside each axis.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "preprocessing"))

from src.data_paths import DATA_DIR                          # noqa: E402
from src.loaders import clipped_endpoint_mask                 # noqa: E402
from build_pair_graphs import SPECS                           # noqa: E402

# Axes whose two residues differ in a way the chemistry can order, and the
# attribute that decides it. The value listed is the one taken as positive.
_ORIENTED = {
    "methyl": ("n_methyl", True),
    "stereo": ("stereo", "D"),
}
_UNORIENTED = ("side_chain", "main_chain")
_NORM_TO_LOGP = 2.0


def report_axis_shifts(in_range_only: bool) -> pd.DataFrame:
    """Print the per-axis table, pooled and per source, and return the edge rows."""
    edges = single_axis_edges()
    scope = "in-range edges only" if in_range_only else "all edges"

    print(f"\n=== pooled over the seven sources ({scope})")
    print(f"{'axis':12s} {'n':>7s} {'signed mean':>12s} {'frac > 0':>9s} "
          f"{'mean |shift|':>13s} {'rms':>7s} {'clipped out':>12s}")
    for axis in (*_ORIENTED, *_UNORIENTED):
        rows = edges[edges["axis"] == axis]
        if rows.empty:
            continue
        n_clipped = int(rows["clipped"].sum())
        if in_range_only:
            rows = rows[~rows["clipped"]]
        signed = rows["shift"].to_numpy()
        # The root mean square is the one spread statistic that does not depend on
        # orientation, so it is comparable across all four axes and is what a
        # "plus or minus" figure in the text should be checked against.
        rms = float(np.sqrt(np.mean(signed ** 2)))
        oriented = axis in _ORIENTED
        print(f"{axis:12s} {len(rows):>7d} "
              f"{f'{signed.mean():+.3f}' if oriented else 'n/a':>12s} "
              f"{f'{(signed > 0).mean():.2f}' if oriented else 'n/a':>9s} "
              f"{np.abs(signed).mean():>13.3f} {rms:>7.3f} {n_clipped:>12d}")

    print("\n=== per source, oriented axes only (storage order varies by source)")
    scoped = edges[~edges["clipped"]] if in_range_only else edges
    for axis in _ORIENTED:
        rows = scoped[scoped["axis"] == axis]
        if rows.empty:
            continue
        print(f"  {axis}")
        for source, group in rows.groupby("source"):
            print(f"    {source:20s} n={len(group):>6d}  raw mean {group['raw_shift'].mean():+.3f}  "
                  f"oriented mean {group['shift'].mean():+.3f}  "
                  f"frac(i is positive side) {group['i_is_positive'].mean():.2f}")
    return edges


def single_axis_edges() -> pd.DataFrame:
    """Every distance-1 edge whose single changed axis is one this module knows.

    One row per edge: its axis, source, whether either endpoint is clipped, and
    the shift both as stored and after orientation, in log P_app units. Nothing
    is filtered here, so the caller can count what it excludes.
    """
    frames = []
    for spec in SPECS.values():
        graph = pd.read_pickle(DATA_DIR / f"{spec.output_name}_pair_graph.pkl")
        one_axis = graph[
            (graph["dis"] == 1)
            & graph["events"].map(lambda ev: len(ev) == 1 and len(ev[0]["axes"]) == 1)
        ]
        if one_axis.empty:
            continue

        axis = one_axis["events"].map(lambda ev: ev[0]["axes"][0]).to_numpy()
        raw = one_axis["pampa_diff"].to_numpy() * _NORM_TO_LOGP
        i_is_positive = np.array([
            _i_is_positive_side(spec.monomer_table, ev[0], a)
            for ev, a in zip(one_axis["events"], axis)
        ])
        frames.append(pd.DataFrame({
            "source": spec.output_name,
            "axis": axis,
            "clipped": clipped_endpoint_mask(one_axis["pampa_i"])
                       | clipped_endpoint_mask(one_axis["pampa_j"]),
            "raw_shift": raw,
            "i_is_positive": i_is_positive,
            "shift": np.where(i_is_positive, raw, -raw),
        }))

    edges = pd.concat(frames, ignore_index=True)
    return edges[edges["axis"].isin((*_ORIENTED, *_UNORIENTED))].reset_index(drop=True)


def _i_is_positive_side(monomer_table: dict, event: dict, axis: str) -> bool:
    """Whether peptide ``i`` carries the value this axis counts as positive.

    ``from_token`` is i's monomer and ``to_token`` is j's, so the answer comes
    from the pair of ``Residue`` records. An axis with no canonical direction
    returns True, leaving its stored sign untouched; only the magnitude of those
    axes is reported.

    Raises:
        ValueError: an oriented axis where neither monomer carries the positive
            value, meaning the edge was mislabelled at build time.
    """
    if axis not in _ORIENTED:
        return True
    attribute, positive = _ORIENTED[axis]
    value_i = getattr(monomer_table[event["from_token"]], attribute)
    value_j = getattr(monomer_table[event["to_token"]], attribute)
    if value_i == positive:
        return True
    if value_j == positive:
        return False
    raise ValueError(
        f"axis {axis!r}: neither {event['from_token']!r} nor {event['to_token']!r} "
        f"has {attribute} == {positive!r}, so the edge cannot be oriented"
    )


if __name__ == "__main__":
    IN_RANGE_ONLY = True

    report_axis_shifts(IN_RANGE_ONLY)
