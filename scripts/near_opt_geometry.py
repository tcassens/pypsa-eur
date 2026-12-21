# SPDX-FileCopyrightText: 2022 Koen van Greevenbroek & Aleksander Grochowicz
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Direction generation for near-optimal spaces, copied from intersecting-near-opt-spaces.

Source: https://github.com/aleks-g/intersecting-near-opt-spaces, tag v1.0.1
(Grochowicz, van Greevenbroek et al.). Every function below is copied verbatim (except one marked line in ``ch_centre``)
from ``workflow/scripts/geometry.py`` or ``workflow/scripts/compute_near_opt.py``
of that tag; the comment above each function gives file and lines. Only the
imports are collected here. GPL-3.0-or-later like the source; used by
``propose_near_opt_directions.py``.
"""

import logging
from typing import Collection, Iterable

import gurobipy as gp
import numpy as np
import scipy.linalg as linalg
from gurobipy import GRB
from scipy.spatial import ConvexHull



# Copied from https://github.com/aleks-g/intersecting-near-opt-spaces/blob/v1.0.1/workflow/scripts/geometry.py#L105-L194
# (one line modified, marked below)
def ch_centre(hull: ConvexHull) -> (np.array, float, np.array):
    r"""Compute the Chebyshev centre and its radius from a given convex hull.

    Writes a linear program that outputs the point with the maximal
    radius inside the convex hull. This corresponds to writing the
    problem as follows:

    max R s.t.
        a_i * x + R * np.linalg.norm(a_i) \leq b_i for i = 1,...,num_eqns
    (cf. Boyd and Vandenberghe, Ch. 8.5)

    where (a_i * x \leq b_i)_i are the equations defining the convex
    hull.

    Note that when using qhull we use `-b_i`, as normal points are
    defined to be pointing outward, i.e. the convex hull satisfies `Ax
    <= -b` (cf. http://www.qhull.org/html/qh-opto.htm#n). In our case
    the vectors a_i are already normalised, so we just have:

    max R s.t.
        a_i * x + R \leq -b_i for i = 1,...,num_eqns

    Using a matrix formulation:

    max (0,...,0, 1) \cdot (x, R) s.t.
        (a_i, 1) \cdot (x, R) \leq -b for i = 1,...,num_eqns.

    In addition to the actual Chebyshev centre and the radius of the
    Chebyshev ball, this function also returns the tight constraints
    of the above problem (in order of tightness) which are the facets
    touched by the Chebyshev ball.

    Parameters
    ----------
    hull : scipy.spatial.ConvexHull

    Returns
    -------
    centre : np.array of shape (num_dims,),
    radius : float
    tight_constraints : np.array

    """
    num_eqn = hull.equations.shape[0]
    dims = hull.equations.shape[1] - 1

    # Prepare the objective function, which just has a single
    # coefficient for the radius.
    objective = np.array(([0] * dims) + [1])

    # Get the constraints of the form (a_i**T, norm(a_i)) * (x, R) <=
    # b_i. ConvexHull should normalise the vectors, so the norm is
    # always 1.
    A = np.hstack((hull.equations[:, :-1], np.ones(shape=(num_eqn, 1))))
    b = -hull.equations[:, -1]  # note the sign coming from a qhull equation

    # Prepare variable lower bounds: we want coordinates to be
    # unbounded and the radius to be nonnegative. The upper bounds
    # are positive infinity by default, so we do not need to set them.
    # Modified (2026, Till Cassens): flat list, gurobipy >= 12 does not broadcast [[...]]
    lb = [-GRB.INFINITY] * dims + [0]

    # Finally, solve the linear program.
    m = gp.Model()
    m.Params.OutputFlag = 0  # Do not log this optimisation.
    x = m.addMVar(shape=dims + 1, lb=lb)
    m.setObjective(objective @ x, GRB.MAXIMIZE)
    m.addConstr(A @ x <= b)
    m.optimize()

    # Check of the optimisation was successful.
    good_codes = [gp.GRB.OPTIMAL, gp.GRB.SUBOPTIMAL]
    if m.status not in good_codes:
        logging.warning(
            "ch_centre could not find centre point. Gurobi failed at"
            f" optimisation with status code {m.status}."
        )
        return None, None, None

    centre = x.X[:-1]
    radius = x.X[-1]

    # Exctract the tight constraints, which are those whose
    # corresponding slack values are non-zero.
    duals = [(i, c.pi) for i, c in enumerate(m.getConstrs())]
    duals.sort(reverse=True, key=lambda x: x[1])
    non_zero_dual_i = [i for i, d in duals if d != 0]
    tight_constraints = A[non_zero_dual_i, :-1]

    # Return the results
    return (centre, radius, tight_constraints)


# Copied verbatim from https://github.com/aleks-g/intersecting-near-opt-spaces/blob/v1.0.1/workflow/scripts/geometry.py#L276-L301
def facet_normals(convex_hull: ConvexHull) -> np.array:
    """Return the facet normals of a convex hull, sorted by facet size."""
    # Extract all facets of the convex hull by points and compute
    # their volume.
    facets = []
    for s, e in zip(convex_hull.simplices, convex_hull.equations[:, :-1]):
        # Get the points of the facet, and compute edge vectors
        # spanning the facet (which is a simplex).
        vertices = [convex_hull.points[p] for p in s]
        edges = [vertices[0] - v for v in vertices[1:]]
        # To compute the volume, we compute the QR decomposition of
        # the matrix whose column vectors are the simplex edges. This
        # gives those edges in an orthonormal basis for the simplex.
        # Then we take the product of the diagonal of these new
        # coordinates (R), which is the determinant since R is upper
        # triangular. This actually gives n factorial times the volume
        # (where n is the dimension), but we do not care since it is
        # just a uniform scaling factor.
        A = np.array(edges).T
        _, R = linalg.qr(A, mode="economic")
        volume = linalg.det(R)
        facets.append((e, volume))

    # Sort the facets by volume (negation to get decreasing order).
    facets.sort(key=lambda t: -t[1])
    return [f[0] for f in facets]


# Copied verbatim from https://github.com/aleks-g/intersecting-near-opt-spaces/blob/v1.0.1/workflow/scripts/geometry.py#L340-L354
def angle_threshold(candidate: np.array, previous: np.array, angle: float):
    """Filter a candidate angle on previous angles.

    Return False if the vector `candidate` is within an angle of
    `angle` (in degrees) of any vector in `previous`, True otherwise.

    """
    for p in previous:
        p_norm = p / np.linalg.norm(p)
        c_norm = candidate / np.linalg.norm(candidate)
        dot = min(1, np.dot(p_norm, c_norm))  # Avoid getting 1.00000001
        t = np.degrees(np.arccos(dot))
        if t < angle:
            return False
    return True


# Copied verbatim from https://github.com/aleks-g/intersecting-near-opt-spaces/blob/v1.0.1/workflow/scripts/geometry.py#L357-L405
def filter_vectors(
    vecs: Iterable,
    angle: float = 10,
    initial_vectors: Collection = None,
    max_retries: int = 1000,
):
    """Run a vector generator and filter similar vectors out.

    In particular, this generator keeps track of previously seen
    vectors and filters away any vector closer than an `angle`
    degrees to previous ones.

    Parameters
    ----------
    vecs : Iterable,
        The vectors to filter by angle.
    angle : float
        Initial threshold angle below which new vectors are discarded.
    initial_vectors : Collection
        Initial set of vectors with which new vectors from `vecs` are
        compared.
    max_retries : int
        Number of consecutive vectors from `vecs` that can be
        discarded for being too close to previously seen vectors,
        before the threshold angle is decreased or the generator
        terminates.

    """
    # Copy collection of previous vectors if any.
    if initial_vectors is not None:
        previous_vecs = initial_vectors[:]
    else:
        previous_vecs = []

    num_retries = 0
    for vec in vecs:
        # Check if we have reached the maximum number of retries, in
        # which case we give up.
        if num_retries >= max_retries:
            return
        # Check if the current vector is far enough away from all
        # previous ones.
        if not angle_threshold(vec, previous_vecs, angle):
            num_retries += 1
            continue
        previous_vecs = np.vstack((previous_vecs, vec))
        # Since we found a vector, reset the `num_retries` to 0.
        num_retries = 0
        yield vec


# Copied verbatim from https://github.com/aleks-g/intersecting-near-opt-spaces/blob/v1.0.1/workflow/scripts/compute_near_opt.py#L476-L543
def large_facet_directions(
    hull: ConvexHull,
    probed_directions: Collection[np.array],
    init_min_angle: float = 10.0,
    autodecrease: bool = False,
    min_angle_tolerance: float = 0.1,
):
    """Generate directions based on facets.

    In particular, for each iteration this generator sorts the normal
    vectors of the facets of `hull` by facet volume, and returns the
    normal vector of the largest facet. Normals that are close to any
    vector in `probed_directions` are filtered out. If `autodecrease`
    is set to True (default: False), then we decrease the angles by 20% to
    try to get more vectors. Then it is necessary to add a minimial angle,
    `min_angle_tolerance`.

    The arguments `hull` and `probed_directions` are taken as
    references and may change between each iteration of this
    generator.

    This generator never terminates, and instead returns None when it
    runs out of directions. This is so that it can "try again" after
    it failed to find a new direction, but the hull was updated in the
    mean time.

    Parameters
    ----------
    hull : ConvexHull
        Based on this convex hull, generate directions by its facets.
    probed_directions : Collection[np.array]
        Filter the directions based on this collection.
    init_min_angle : float
        First angle threshold for filtering before possible reductions.
    autodecrease : bool
        If True, automatically decrease the angle threshold by 20% if
        no directions can be found otherwise, unless the angle goes
        below `min_angle_tolerance`.
    min_angle_tolerance : float
        Minimal threshold for direction filtering. Below it, the
        direction generation ends, as we have exhausted the possible
        vectors.

    """
    a = init_min_angle
    while True:
        # Get the normals for the current hull. (Note that `hull` is
        # updated for every iteration.)
        normals = facet_normals(hull)
        try:
            # Filter out directions close to ones we have seen before,
            # and return the first one.
            yield next(
                filter_vectors(normals, angle=a, initial_vectors=probed_directions)
            )
        except StopIteration:
            if autodecrease:
                # If we ran out of directions here, decrease the
                # minimum allowed angle between probed directions
                # (until we reach an absolute minimum).
                a *= 0.8
                if a < min_angle_tolerance:
                    # At this point we seem to really have run out of directions.
                    yield None
                    continue
                logging.info(f"Decreasing allowed angle between directions to {a}.")
                continue
            yield None


# Copied verbatim from https://github.com/aleks-g/intersecting-near-opt-spaces/blob/v1.0.1/workflow/scripts/compute_near_opt.py#L546-L599
def touching_ball_directions(
    hull: ConvexHull,
    probed_directions: Collection[np.array],
    angle_tolerance: float,
):
    """Compute normals of planes touched by the Chebyshev ball at the centre.

    This generator computes for each iteration the normals of the
    hyperplanes touching the largest centre ball of `hull`, and
    returns one of them. Normals which are too close to any vector in
    `probed_directions` are filtered out (defined by the threshold
    `angle_tolerance`).

    The arguments `hull` and `probed_directions` are taken as
    references and may change between each iteration of this
    generator.

    Note that we do not decrease the angles here as we already start
    with a very low threshold to exploit the touching directions precisely
    from the beginning.

    This generator never terminates, and instead returns None when it
    runs out of directions. This is so that it can "try again" after
    it failed to find a new direction, but the hull was updated in the
    mean time.

    Parameters
    ----------
    hull : ConvexHull
        Based on this convex hull, generate directions by its facets.
    probed_directions : Collection[np.array]
        Filter the directions based on this collection.
    angle_tolerance : float
        Threshold for filtering directions.

    """
    while True:
        # Compute the Chebyshev centre of `hull` and get the
        # constraints which are tight in the resulting LP. These
        # constraints are exactly the normal vectors of the
        # hyperplanes of `hull` touching the centre ball.
        _, _, tight_constraints = ch_centre(hull)
        # Just yield any of the normals that is not too close to
        # something we have tried before.
        try:
            yield next(
                filter_vectors(
                    tight_constraints,
                    angle=angle_tolerance,
                    initial_vectors=probed_directions,
                )
            )
        except StopIteration:
            yield None


# Copied verbatim from https://github.com/aleks-g/intersecting-near-opt-spaces/blob/v1.0.1/workflow/scripts/compute_near_opt.py#L602-L657
def maximal_centre_then_facets(
    hull: ConvexHull,
    probed_directions: Collection[np.array],
    init_min_facet_angle: float = 10.0,
    angle_tolerance: float = 0.1,
):
    """Generate directions first from centre ball, then facets.

    For each iteration of this generator, it is first checked if there
    are any normal vectors of facets touched by the centre ball of
    `hull` which have not been probed yet. If such a vector is found,
    it is yielded. If not, the normal vectors of the largest unchecked
    facets are returned instead. Once these are exhausted, we reduce
    the angle threshold automatically by 20%.

    Parameters
    ----------
    hull : ConvexHull
        Based on this convex hull, generate directions by its facets.
    probed_directions : Collection[np.array]
        Filter the directions based on this collection.
    init_min_angle : float
        First angle threshold for filtering before possible reductions.
    min_angle_tolerance : float
        Minimal threshold for direction filtering. Below it, the
        direction generation ends, as we have exhausted the possible
        vectors.

    """
    a = init_min_facet_angle
    while True:
        # First try generating a direction using the centre ball. This
        # generator yields None if nothing was found.
        d = next(touching_ball_directions(hull, probed_directions, angle_tolerance))
        if d is not None:
            logging.info("Generated direction based on maximal-centre.")
            yield d
            continue

        # In case we did not find any new directions from the facets
        # touching the centre ball, go with normal directions to large
        # facets.
        d = next(large_facet_directions(hull, probed_directions, a))
        if d is not None:
            logging.info("Generated direction based on largest facet.")
            yield d
        else:
            # If we ran out of directions here, decrease the minimum
            # allowed angle between probed directions (until we reach
            # an absolute minimum).
            a *= 0.8
            if a < angle_tolerance:
                # At this point we really seems to have run out of directions.
                yield None
                continue
            logging.info(f"Decreasing allowed angle between directions to {a}.")
