# SPDX-FileCopyrightText: 2026 Till Cassens
#
# SPDX-License-Identifier: MIT

"""
Propose the next round of MGA directions from the hull of the points solved so far.

Round-based use of the "maximal-centre-then-facets" direction rule and the
convergence test of intersecting-near-opt-spaces v1.0.1
(https://github.com/aleks-g/intersecting-near-opt-spaces/tree/v1.0.1). The
direction generators are copied verbatim into ``near_opt_geometry.py``; this
script only runs them once per round instead of once per finished solve:

- Points in the coordinates of ``compute_chebyshev_centre``: MEUR/a, or with
  ``near-opt.pathway.normalize`` scaled by the range of each dimension as
  ``compute_near_opt.py`` L190-L206 (flat dimensions dropped instead of raising).
- Up to ``candidates`` directions per round from ``maximal_centre_then_facets``,
  appended to the probed directions as in ``compute_near_opt.py`` L267-L282.
  Probed = every direction solved so far, so the round needs no other state.
- Convergence as ``compute_near_opt.py`` L331-L373, with a round in place of an
  iteration: the centre shift (``centre``) or volume growth (``volume``) in
  percent stays below ``conv_epsilon`` for ``conv_rounds`` consecutive rounds.
  Also stops when no direction is left or after ``max_rounds``.
- Own addition, ``conv_method: gap``: every solved direction w with its point x*
  is a valid cut w . x <= w . x* of the near-optimal space, so the Chebyshev
  ball of these cuts bounds the true radius from above (outer radius), as the
  hull bounds it from below. Converged when the gap (outer - inner) / inner in
  percent is below ``conv_epsilon``; the gap only shrinks, so ``conv_rounds: 1``
  suffices. Inner and outer radius are logged and kept in the history for every
  ``conv_method``.

Input: the batch CSVs of the previous round plus its cumulative points CSV (from
round 2 on) and its manifest (round 1: the manifest of
``generate_near_opt_directions``). Output: this round's direction files and
manifest (history of centres and volumes, ``done``) and the cumulative points.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from _helpers import (
    configure_logging,
    set_scenario_config,
    update_config_from_wildcards,
)
from near_opt_geometry import ch_centre, maximal_centre_then_facets
from pypsa.optimization.mga import hash_direction

logger = logging.getLogger(__name__)


def scaled_hull(rows, normalize=False, range_tol=1e-6):
    """
    Hull of the ``coord_*`` points, scaled per dimension.

    Default plain MEUR/a, same centre as ``chebyshev_centre(normalize=False)``.
    With ``normalize`` divided by their range, as ``compute_near_opt.py``
    L198-L206 of intersecting-near-opt-spaces, same centre as
    ``chebyshev_centre(normalize=True)``. Flat dimensions (range below
    ``range_tol`` times the largest, e.g. ``tes`` ~ 0) are dropped, as in
    ``compute_chebyshev_centre.chebyshev_centre``.
    """
    points = rows.filter(regex="^coord_").rename(columns=lambda c: c.removeprefix("coord_"))
    ranges = points.max() - points.min()
    kept = ranges.index[ranges > range_tol * ranges.max()]
    scaling_ranges = ranges[kept] if normalize else pd.Series(1e6, index=kept)
    hull = ConvexHull((points[kept] / scaling_ranges).to_numpy())
    return hull, scaling_ranges, points.columns


def probed_directions(rows, scaling_ranges):
    """Solved directions as unit rows in scaled coordinates: w . x = (w * range) . x_scaled."""
    w = rows[[f"dir_{c}" for c in scaling_ranges.index]].to_numpy() * scaling_ranges.to_numpy()
    norms = np.linalg.norm(w, axis=1)
    return list(w[norms > 0] / norms[norms > 0, None])


def outer_radius(rows, scaling_ranges):
    """
    Radius of the Chebyshev ball of the cuts w . x <= w . x* of all solved points.

    Upper bound on the radius of the near-optimal space, in the scaled
    coordinates of ``scaled_hull``. Dropped flat dimensions cancel on both sides
    of a cut. Returns inf if the LP fails (e.g. the cuts do not bound the space).
    """
    dims = scaling_ranges.index
    x = rows[[f"coord_{c}" for c in dims]].to_numpy() / scaling_ranges.to_numpy()
    w = rows[[f"dir_{c}" for c in dims]].to_numpy() * scaling_ranges.to_numpy()
    norms = np.linalg.norm(w, axis=1)
    w, x = w[norms > 0] / norms[norms > 0, None], x[norms > 0]
    # max R  s.t.  w_i . c + R <= w_i . x_i  (|w_i| = 1)
    res = linprog(
        np.r_[np.zeros(len(dims)), -1.0],
        A_ub=np.hstack([w, np.ones((len(w), 1))]),
        b_ub=(w * x).sum(axis=1),
        bounds=[(None, None)] * len(dims) + [(0, None)],
        method="highs",
    )
    return res.x[-1] if res.success else np.inf


def propose(hull, probed, candidates, angle_separation):
    """Up to ``candidates`` directions, as the start of the worker pool in ``compute_near_opt.py`` L267-L282."""
    dir_gen = maximal_centre_then_facets(hull, probed, angle_separation)
    directions = []
    for _ in range(candidates):
        d = next(dir_gen)
        if d is None:
            break
        directions.append(d)
        probed.append(d)
    return directions


def conv_deltas_percent(history, conv_method):
    """Convergence deltas per round, as ``compute_near_opt.py`` L333-L352, plus the own ``gap``."""
    if conv_method == "gap":
        return np.array([h.get("gap", np.inf) for h in history])
    if conv_method == "volume":
        volumes = np.array([h["volume"] for h in history])
        return 100 * (volumes[1:] - volumes[:-1]) / volumes[:-1]
    if conv_method == "centre":
        centres = np.array([h["centre"] for h in history])
        centre_shifts = np.linalg.norm(centres[1:] - centres[:-1], axis=1)
        norms = np.linalg.norm(centres, axis=1)
        return 100 * centre_shifts / norms[:-1]
    raise ValueError("'conv_method' argument should be 'volume', 'centre' or 'gap'.")


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "propose_near_opt_directions",
            opts="",
            clusters="2",
            sector_opts="",
            planning_horizons="2030",
            round="1",
            configfiles="config/pathway_mga/dk_robust_pathway_2013.yaml",
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)
    update_config_from_wildcards(snakemake.config, snakemake.wildcards)

    cfg = snakemake.config["near-opt"]["approx"]["targeted"]
    rnd = int(snakemake.wildcards.round)
    conv_rounds = cfg["conv_rounds"]

    rows = pd.concat(
        [pd.read_csv(f, dtype={"dir_hash": str}) for f in snakemake.input.batch_results],
        ignore_index=True,
    ).drop_duplicates("dir_hash")
    with open(snakemake.input.manifest) as f:
        previous = json.load(f)  # round 1: manifest of generate_near_opt_directions

    # same coordinates as compute_chebyshev_centre, so the rounds refine the centre it reports
    normalize = snakemake.config["near-opt"]["pathway"].get("normalize", False)
    hull, scaling_ranges, dims = scaled_hull(rows, normalize)
    centre, radius, _ = ch_centre(hull)
    outer = outer_radius(rows, scaling_ranges)
    gap = 100 * (outer - radius) / radius
    history = previous.get("history", []) + [
        {"round": rnd - 1, "n_points": len(rows), "centre": centre.tolist(),
         "radius": radius, "outer_radius": outer, "gap": gap, "volume": hull.volume}
    ]
    logger.info(
        f"After round {rnd - 1}: {len(rows)} points, radius {radius:.4g} (outer {outer:.4g}, "
        f"gap {gap:.2f} %), volume {hull.volume:.4g} (scaled)"
    )

    # Pad with inf to conv_rounds entries, as compute_near_opt.py L363-L371
    deltas = conv_deltas_percent(history, cfg["conv_method"])
    deltas = np.concatenate([(conv_rounds - len(deltas)) * [np.inf], deltas])
    conv_crit = all([d < cfg["conv_epsilon"] for d in deltas[-conv_rounds:]])
    logger.info(f"Last {conv_rounds} deltas (percent): {np.round(deltas[-conv_rounds:], 4).tolist()}")

    directions = []
    if conv_crit:
        reason = "converged"
    elif rnd > cfg["max_rounds"]:
        reason = "max_rounds"
    else:
        probed = probed_directions(rows, scaling_ranges)
        directions = propose(hull, probed, cfg["candidates"], cfg["angle_separation"])
        reason = "continue" if directions else "no_directions"

    # Back to EUR coordinates: max d . (x / range) = (d / range) . x; unit rows, 0 on flat dims
    out_dir = Path(snakemake.output.directions_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = []
    for d in directions:
        direction = pd.Series(0.0, index=dims)
        direction[scaling_ranges.index] = d / scaling_ranges.to_numpy()
        direction /= np.linalg.norm(direction)
        dir_hash = hash_direction(direction)
        direction.to_json(out_dir / f"{dir_hash}.json")
        hashes.append(dir_hash)

    manifest = {
        "network_hash": previous["network_hash"],
        "slack": previous["slack"],  # read by compute_near_opt_batch
        "round": rnd,
        "directions": hashes,
        "total": len(hashes),
        "dimensions": list(dims),
        "done": reason != "continue",
        "reason": reason,
        "history": history,
    }
    with open(snakemake.output.manifest, "w") as f:
        json.dump(manifest, f, indent=2)
    rows.to_csv(snakemake.output.points, index=False)  # all rows so far, read by the next round / aggregate_near_opt
    logger.info(f"Round {rnd}: {len(hashes)} directions ({reason})")
