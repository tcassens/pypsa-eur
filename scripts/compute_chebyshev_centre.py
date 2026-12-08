# SPDX-FileCopyrightText: 2026 Till Cassens
#
# SPDX-License-Identifier: MIT

"""
Compute the Chebyshev centre of the near-optimal space spanned by an MGA run.

The points are the MGA coordinates (``coord_*`` columns of the near-opt CSV,
annualised EUR per dimension, ``sum capital_cost * p_nom`` over the extendable
assets). The centre is the centre of the largest ball inside the convex hull
of these points (inner approximation of the near-optimal set), so it is a
convex combination of feasible near-optimal solutions. The cost-optimal point
is not added: it almost always lies in the interior of the hull, and loading
the network only for that is slow.

With ``near-opt.pathway.centre_design: combination`` the centre is also written
as convex weights over the MGA points (``weights``, minimum-norm, so spread over
as many points as possible). ``solve_chebyshev_network.py`` then fixes every
capacity to the same combination of the points' capacities instead of pinning
the dimension totals.
"""

import json
import logging

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.spatial import ConvexHull

from _helpers import (
    configure_logging,
    set_scenario_config,
    update_config_from_wildcards,
)

logger = logging.getLogger(__name__)


def load_mga_points(near_opt_csv):
    """
    Read the MGA coordinates from the near-opt CSV: one row per direction
    (index ``dir_hash``), one column per dimension.
    """
    return (
        pd.read_csv(near_opt_csv, index_col="dir_hash", dtype={"dir_hash": str})
        .filter(regex="^coord_")
        .rename(columns=lambda c: c.removeprefix("coord_"))
    )


def non_degenerate(dir_hashes, cache_dir, network_hash, dual_tol=1e-6):
    """
    Directions whose MGA solve has a non-zero budget dual.

    A zero ``budget_constraint_dual`` (cache ``info/`` JSON) means relaxing the
    budget would not improve the direction's objective: the dimension sits at
    its bound (e.g. "min X" with X = 0) and the barrier returns the middle of
    a face of alternative optima, so the other coordinates are arbitrary.
    Points without an info file are kept.
    """
    keep = []
    for h in dir_hashes:
        try:
            with open(f"{cache_dir}/info/info_{network_hash}_{h}.json") as f:
                dual = json.load(f)["budget_constraint_dual"]
        except (FileNotFoundError, KeyError):
            logger.warning(f"No budget dual for direction {h}, keeping it")
            dual = None
        if dual is None or abs(dual) > dual_tol:
            keep.append(h)
    return pd.Index(keep, name="dir_hash")


def chebyshev_centre(points, range_tol=1e-6, normalize=False):
    """
    Chebyshev centre of the convex hull of ``points``.

    Standard recipe (as in the scipy ``HalfspaceIntersection`` docs): the
    hull facets ``A x + b <= 0`` (unit-norm rows) from ``ConvexHull``, then
    ``max r  s.t.  A x + r <= -b`` with ``linprog``. Dimensions whose range is
    below ``range_tol`` times the largest range (e.g. ``tes`` ~ 0) are dropped,
    since qhull fails on flat input, and kept at their mean value.

    With ``normalize``, each dimension is min-max scaled to [0, 1] before the
    hull is built, so dimensions with large EUR ranges do not dominate the
    ball. The centre is mapped back to EUR; the radius is then the EUR
    distance from that centre to the nearest hull facet.

    Returns
    -------
    centre : pd.Series
        Centre per dimension (EUR).
    radius : float
        Radius of the ball around the centre inside the hull (EUR).
    """
    ranges = points.max() - points.min()
    kept = ranges.index[ranges > range_tol * ranges.max()]  # flat dims break qhull
    dropped = ranges.index.difference(kept)
    if len(dropped):
        logger.info(f"Dropping zero-range dimensions {list(dropped)}")

    # x_scaled = (x - shift) / scale: [0, 1] per dim, or plain MEUR/a
    shift = points[kept].min() if normalize else pd.Series(0.0, index=kept)
    scale = ranges[kept] if normalize else pd.Series(1e6, index=kept)

    hull = ConvexHull(((points[kept] - shift) / scale).to_numpy())
    A, b = hull.equations[:, :-1], hull.equations[:, -1]  # inside: A x + b <= 0, |A_i| = 1
    c = np.zeros(len(kept) + 1)  # variables [x, r]
    c[-1] = -1  # max r
    res = linprog(
        c,
        A_ub=np.hstack([A, np.ones((len(A), 1))]),  # ball of radius r inside every facet
        b_ub=-b,
        bounds=[(None, None)] * len(kept) + [(0, None)],  # x free, r >= 0
        method="highs",
    )
    if res.status != 0 or not res.x[-1] > 0:
        raise RuntimeError(f"Chebyshev centre LP failed: {res.message}")

    centre = points.mean()  # dropped dims keep their constant value
    centre[kept] = res.x[:-1] * scale + shift  # back to EUR/a
    if not normalize:
        return centre, res.x[-1] * 1e6

    # radius in EUR: distance from the centre to the nearest facet of the EUR hull
    hull = ConvexHull(points[kept].to_numpy() / 1e6)  # MEUR/a
    A, b = hull.equations[:, :-1], hull.equations[:, -1]
    radius = (-(A @ (centre[kept].to_numpy() / 1e6) + b)).min()  # smallest slack
    return centre, radius * 1e6


def combination_weights(points, centre, range_tol=1e-6, tol=1e-8):
    """
    Convex weights over the MGA points that reproduce the centre.

    ``min ||w||^2  s.t.  sum_k w_k * points_k = centre, sum_k w_k = 1, w >= 0``.
    Many weight vectors satisfy the equalities (one per dimension plus the sum);
    the minimum-norm one spreads the centre over as many points as possible.
    Dimensions are min-max scaled for the solver only (equalities and objective
    are unit-free); zero-range dimensions are skipped (any convex combination
    reproduces them).

    Returns
    -------
    pd.Series
        Weight per point (index ``dir_hash``), summing to 1.
    """
    ranges = points.max() - points.min()
    kept = ranges.index[ranges > range_tol * ranges.max()]
    A = ((points[kept] - points[kept].min()) / ranges[kept]).to_numpy().T  # dims x points
    b = ((centre[kept] - points[kept].min()) / ranges[kept]).to_numpy()
    k = len(points)
    res = minimize(
        lambda w: w @ w,
        np.full(k, 1 / k),
        jac=lambda w: 2 * w,
        bounds=[(0, 1)] * k,
        constraints=[
            {"type": "eq", "fun": lambda w: A @ w - b, "jac": lambda w: A},
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones((1, k))},
        ],
        method="SLSQP",
        options={"maxiter": 1000, "ftol": 1e-14},
    )
    w = np.clip(res.x, 0, None)
    w /= w.sum()
    err = np.abs(A @ w - b).max()  # scaled units, i.e. relative to each dimension's range
    if not res.success or err > tol:
        raise RuntimeError(
            f"Combination weights failed: {res.message}, max centre error {err:.2e} (scaled)"
        )
    weights = pd.Series(w, index=points.index)
    logger.info(
        f"Combination weights: {int((w > 1e-4).sum())} points > 1e-4, max {w.max():.3f}, "
        f"effective number {1 / (w @ w):.1f}, max centre error {err:.1e} (scaled)"
    )
    return weights


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "compute_chebyshev_centre",
            opts="",
            clusters="2",
            sector_opts="",
            planning_horizons="2030",
            configfiles="config/pathway_mga/myopic_dk.yaml",
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)
    update_config_from_wildcards(snakemake.config, snakemake.wildcards)

    mga_config = snakemake.config["near-opt"]
    option = mga_config["pathway"]["option"]
    if option != "chebyshev":  # only option so far
        raise ValueError(f"near-opt.pathway.option '{option}' is not supported")

    with open(snakemake.input.network_hash) as f:
        network_hash = f.read().strip()  # traces the centre back to its MGA run

    points = load_mga_points(snakemake.input.near_opt)  # one point per direction, EUR/a per dim
    logger.info(f"Loaded {len(points)} MGA points in dimensions {list(points.columns)}")

    normalize = mga_config["pathway"].get("normalize", False)
    centre, radius = chebyshev_centre(points, normalize=normalize)
    logger.info(f"Chebyshev centre (EUR): {centre.to_dict()}, radius {radius:.4g} EUR")

    out = {
        "option": option,
        "planning_horizons": snakemake.wildcards.planning_horizons,
        "network_hash": network_hash,
        "unit": "EUR (annualised capital cost, sum capital_cost * nom over extendables)",
        "centre": centre.to_dict(),  # pinned by the re-solve
        "radius": radius,
        "n_points": len(points),
        "min": points.min().to_dict(),  # MGA range per dim
        "max": points.max().to_dict(),
    }

    centre_design = mga_config["pathway"].get("centre_design", "pins")
    if centre_design not in ("pins", "combination"):
        raise ValueError(f"near-opt.pathway.centre_design '{centre_design}' is not supported")
    out["centre_design"] = centre_design
    if centre_design == "combination":  # capacities fixed to this combination of the MGA points
        keep = non_degenerate(points.index, mga_config["cache_dir"], network_hash)
        logger.info(
            f"Dropping {len(points) - len(keep)} degenerate points (zero budget dual) "
            f"before the combination weights: {list(points.index.difference(keep))}"
        )
        out["n_points_weights"] = len(keep)
        out["weights"] = combination_weights(points.loc[keep], centre).to_dict()
    with open(snakemake.output.centre, "w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"Centre written to {snakemake.output.centre}")
