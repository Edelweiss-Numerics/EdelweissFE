#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#  ---------------------------------------------------------------------
#
#  _____    _      _              _         _____ _____
# | ____|__| | ___| |_      _____(_)___ ___|  ___| ____|
# |  _| / _` |/ _ \ \ \ /\ / / _ \ / __/ __| |_  |  _|
# | |__| (_| |  __/ |\ V  V /  __/ \__ \__ \  _| | |___
# |_____\__,_|\___|_| \_/\_/ \___|_|___/___/_|   |_____|
#
#
#  Unit of Strength of Materials and Structural Analysis
#  University of Innsbruck,
#  2017 - today
#
#  Matthias Neuner matthias.neuner@uibk.ac.at
#  Manuel Hradsky manuel.hradsky@uibk.ac.at
#
#  This file is part of EdelweissFE.
#
#  This library is free software; you can redistribute it and/or
#  modify it under the terms of the GNU Lesser General Public
#  License as published by the Free Software Foundation; either
#  version 2.1 of the License, or (at your option) any later version.
#
#  The full text of the license can be found in the file LICENSE.md at
#  the top level directory of EdelweissFE.
#  ---------------------------------------------------------------------
"""
Parametric geometry of a *parent face*: the element face a contact facet was cut from, or that a whole-face contact
element (:class:`~edelweissfe.elements.contactsurfaceelement.ContactElement`) keeps, together with its own (possibly
quadratic) shape functions and the quadrature rules needed to integrate over it and over the facets tiling it.

This is what separates Gauss-point-to-segment contact from the node-based formulation. A node-based
scheme can only ever deliver a non-negative force to a node, because the force *is* the spring
force there. An integrated scheme evaluates a non-negative pressure at quadrature points and
distributes it with the parent face's own shape functions, so a node whose shape function is
negative over part of the face receives a *tensile* nodal force -- which is exactly the consistent
load of a uniform pressure on a serendipity face (:math:`-pA/12` at the corners) and exactly what a
per-node scheme cannot produce. Without the parent-face basis, quadrature alone changes nothing:
the flat facets' own linear shape functions are non-negative, so the corner nodes would keep
lifting off. See the contact theory documentation.

A parent face is one of the shapes of :mod:`~edelweissfe.utils.isoparametricshapes`, named, like there, by its Ensight
name, with its node ordering and its parametric coordinates:

* ``quad8``: corners ``c0..c3`` counter-cycling the face, then midsides ``m0..m3`` with ``mk``
  between ``ck`` and ``c(k+1)``; corners at :math:`(\\pm 1, \\pm 1)`, midsides at the edge centres.
* ``quad4``: corners ``c0..c3`` only; ``quad9``: those of ``quad8``, then the centre.
* ``bar3``: end nodes at :math:`\\xi = \\mp 1`, midside at :math:`\\xi = 0`.
* ``bar2``: end nodes at :math:`\\xi = \\mp 1`.
* ``tria3``, ``tria6``: the corners at :math:`(0, 0)`, :math:`(1, 0)`, :math:`(0, 1)`, then the mid nodes of the edges.

The faces of the solid elements are the lines and quadrilaterals. The mapping from an element's local node indices to
this order is *derived* from the surface element generator's own face tables rather than transcribed again -- see
:func:`~edelweissfe.generators.surfaceelementgenerator.canonicalParentFace`.
"""

import numpy as np

from edelweissfe.utils.isoparametricshapes import (
    NODE_PARAMETRIC_COORDINATES,
    SIMPLEX_SHAPES,
    shapeFunctions,
    shapeFunctionsAndDerivatives,
    shapeFunctionSecondDerivatives,
)
from edelweissfe.utils.trianglequadrature import (
    TRIANGLE_RULES_BY_DEGREE,
    TRIANGLE_RULES_BY_POINTS,
)

#: Parametric coordinates of the nodes of each parent-face shape, shape ``(nNodes, nDim - 1)``.
PARENT_FACE_PARAMETRIC_COORDS = {
    shape: NODE_PARAMETRIC_COORDINATES[shape] for shape in ("bar2", "bar3", "quad4", "quad8", "quad9", "tria3", "tria6")
}


def _checkParentFace(faceType: str, caller: str):
    if faceType not in PARENT_FACE_PARAMETRIC_COORDS:
        raise ValueError(f"{caller}: unsupported parent face type '{faceType}'.")


def parentFaceShapeFunctions(faceType: str, parametricCoords: np.ndarray) -> np.ndarray:
    """The parent face's shape functions at one parametric point, or at many at once.

    Parameters
    ----------
    faceType
        One of the keys of :data:`PARENT_FACE_PARAMETRIC_COORDS`.
    parametricCoords
        The evaluation point, shape ``(1,)`` for a line face or ``(2,)`` for a surface face; or many points, of shape
        ``(..., 1)`` or ``(..., 2)``.

    Returns
    -------
    numpy.ndarray
        The shape function values, ordered like the node ordering and summing to one, of shape
        ``(nNodes,)``, or ``(..., nNodes)`` for many points. For the quadratic faces these take *negative* values
        near the corners, which is the whole point of this module.
    """
    _checkParentFace(faceType, "parentFaceShapeFunctions")
    return shapeFunctions(faceType, parametricCoords)


def parentFaceTangents(faceType: str, parametricCoords: np.ndarray, nodeCoords: np.ndarray) -> np.ndarray:
    """The tangent vectors :math:`\\boldsymbol{a}_\\alpha = \\boldsymbol{x}_{,\\alpha} = N_{a,\\alpha}
    \\boldsymbol{x}_a` of a parent face (Wriggers 2006, Eq. 4.4).

    Parameters
    ----------
    faceType
        One of the keys of :data:`PARENT_FACE_PARAMETRIC_COORDS`.
    parametricCoords
        The evaluation points, shape ``(nPoints, nLocalDim)``.
    nodeCoords
        The coordinates of the face's nodes in its node order, shape ``(nNodes, nDim)``, or one set
        per point, shape ``(nPoints, nNodes, nDim)``.

    Returns
    -------
    numpy.ndarray
        The tangents, shape ``(nPoints, nLocalDim, nDim)``.
    """
    _checkParentFace(faceType, "parentFaceTangents")
    _, dN = shapeFunctionsAndDerivatives(faceType, parametricCoords)
    return np.einsum("...na,...nj->...aj", dN, nodeCoords)


def parentFaceAreaElement(tangents: np.ndarray) -> np.ndarray:
    """The area element :math:`|\\boldsymbol{a}_1 \\times \\boldsymbol{a}_2|` of a surface face, or the length element
    :math:`|\\boldsymbol{a}_1|` of a line face, from the tangents of :func:`parentFaceTangents`.

    Parameters
    ----------
    tangents
        The tangents, shape ``(nPoints, nLocalDim, nDim)``.

    Returns
    -------
    numpy.ndarray
        The area (length) elements, shape ``(nPoints,)``.
    """
    if tangents.shape[1] == 2:
        return np.linalg.norm(np.cross(tangents[:, 0], tangents[:, 1]), axis=1)
    return np.linalg.norm(tangents[:, 0], axis=1)


def gaussLegendreRule(nPoints: int) -> tuple[np.ndarray, np.ndarray]:
    """The Gauss-Legendre rule with ``nPoints`` points on :math:`[-1, 1]`, exact to degree ``2 nPoints - 1``: the one
    line rule of the contact faces and facets.

    Parameters
    ----------
    nPoints
        The number of points.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The positions and the weights, which sum to two.
    """
    return np.polynomial.legendre.leggauss(nPoints)


def parentFaceQuadratureRule(faceType: str, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """The quadrature rule on a parent face that integrates a polynomial of the given degree exactly: on a line or a
    quadrilateral the Gauss-Legendre rule (:func:`gaussLegendreRule`) with ``degree // 2 + 1`` points per direction, on a
    triangle the symmetric rule of :mod:`~edelweissfe.utils.trianglequadrature` of the smallest degree not below
    ``degree``.

    Parameters
    ----------
    faceType
        One of the keys of :data:`PARENT_FACE_PARAMETRIC_COORDS`.
    degree
        The polynomial degree (per direction on a quadrilateral) to integrate exactly.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The parametric points, shape ``(nPoints, nLocalDim)``, and the weights on the parent domain, which sum to its
        measure (2 for a line, 4 for a quadrilateral, 1/2 for a triangle).
    """
    _checkParentFace(faceType, "parentFaceQuadratureRule")
    if faceType in SIMPLEX_SHAPES:
        exact = [d for d in sorted(TRIANGLE_RULES_BY_DEGREE) if d >= degree]
        if not exact:
            raise ValueError(
                f"parentFaceQuadratureRule: no triangle rule of degree {degree}; "
                f"available: {sorted(TRIANGLE_RULES_BY_DEGREE)}."
            )
        barycentric, weights = TRIANGLE_RULES_BY_DEGREE[exact[0]]
        return barycentric[:, 1:].copy(), 0.5 * weights
    positions, weights = gaussLegendreRule(degree // 2 + 1)
    if NODE_PARAMETRIC_COORDINATES[faceType].shape[1] == 1:
        return positions[:, None], weights
    xi, eta = np.meshgrid(positions, positions, indexing="ij")
    return np.column_stack([xi.ravel(), eta.ravel()]), np.outer(weights, weights).ravel()


def parentFaceClosestPoints(
    faceType: str,
    nodeCoords: np.ndarray,
    points: np.ndarray,
    initialParametricCoords: np.ndarray,
    tolerance: float,
    maxIterations: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The closest point of each query point on a curved parent face (a line or a quadrilateral), as the solution of the
    minimum distance problem (Wriggers 2006, Eqs. 4.2-4.3) restricted to the face's parametric domain.

    The stationarity condition :math:`(\\boldsymbol{x} - \\boldsymbol{x}(\\boldsymbol{\\xi})) \\cdot
    \\boldsymbol{x}_{,\\alpha} = 0` is solved by Newton's method with the linearization of Wriggers 2006,
    Eqs. 9.81-9.82 (p. 243):
    :math:`(\\boldsymbol{a}_\\alpha \\cdot \\boldsymbol{a}_\\beta - \\boldsymbol{x}_{,\\alpha\\beta} \\cdot
    (\\boldsymbol{x} - \\boldsymbol{x}(\\boldsymbol{\\xi}))) \\Delta\\xi^\\beta =
    (\\boldsymbol{x} - \\boldsymbol{x}(\\boldsymbol{\\xi})) \\cdot \\boldsymbol{a}_\\alpha`. The domain
    :math:`[-1, 1]^d` is enforced by a projected Newton method: a coordinate held at a bound by a gradient pointing
    outward is fixed for the step, the others are updated, and the result is clipped to the domain. Where the full
    matrix is not positive definite -- far from a strongly curved face -- its first term alone is used (the
    Gauss-Newton step), which is always a descent direction.

    Parameters
    ----------
    faceType
        ``bar2``, ``bar3``, ``quad4``, ``quad8`` or ``quad9``.
    nodeCoords
        The coordinates of each point's face nodes in the face's node order, shape ``(nPoints, nNodes, nDim)``.
    points
        The query points, shape ``(nPoints, nDim)``.
    initialParametricCoords
        The starting points, shape ``(nPoints, nLocalDim)``; clipped to the domain.
    tolerance
        The convergence tolerance on the parametric update, and (scaled by the squared tangent length) on the
        projected gradient; a length in parametric space.
    maxIterations
        The iteration limit.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        The parametric coordinates of the closest points, shape ``(nPoints, nLocalDim)``; their
        physical positions, shape ``(nPoints, nDim)``; and whether each one converged.
    """
    _checkParentFace(faceType, "parentFaceClosestPoints")
    if faceType in SIMPLEX_SHAPES:
        raise ValueError(f"parentFaceClosestPoints: the parametric domain of '{faceType}' is not a box.")

    nodeCoords = np.asarray(nodeCoords, dtype=float)
    points = np.asarray(points, dtype=float)
    xi = np.clip(np.array(initialParametricCoords, dtype=float), -1.0, 1.0)
    nPoints, d = xi.shape
    converged = np.zeros(nPoints, dtype=bool)
    identity = np.eye(d)

    for _ in range(maxIterations + 1):
        N, dN = shapeFunctionsAndDerivatives(faceType, xi)
        x = np.einsum("pn,pnj->pj", N, nodeCoords)
        a = np.einsum("pna,pnj->paj", dN, nodeCoords)
        r = points - x
        gradient = -np.einsum("pj,paj->pa", r, a)

        # Coordinates held at a bound by an outward-pointing descent direction are fixed.
        free = ~(((xi >= 1.0) & (gradient < 0.0)) | ((xi <= -1.0) & (gradient > 0.0)))
        projectedGradient = np.where(free, gradient, 0.0)
        scale = np.linalg.norm(a, axis=2).max(axis=1)
        stationary = np.linalg.norm(projectedGradient, axis=1) <= tolerance * scale**2
        converged |= stationary
        if converged.all():
            break

        metric = np.einsum("paj,pbj->pab", a, a)
        curvature = np.einsum("pnab,pnj,pj->pab", shapeFunctionSecondDerivatives(faceType, xi), nodeCoords, r)
        hessian = metric - curvature
        if d == 2:
            positive = (hessian[:, 0, 0] > 0.0) & (np.linalg.det(hessian) > 0.0)
        else:
            positive = hessian[:, 0, 0] > 0.0
        hessian = np.where(positive[:, None, None], hessian, metric)

        mask = free[:, :, None] & free[:, None, :]
        reduced = np.where(mask, hessian, identity[None])
        step = -np.linalg.solve(reduced, projectedGradient[:, :, None])[:, :, 0]
        step[converged] = 0.0
        xiNew = np.clip(xi + step, -1.0, 1.0)
        small = np.linalg.norm(xiNew - xi, axis=1) <= tolerance
        xi = xiNew
        converged |= small & (np.linalg.norm(step, axis=1) <= tolerance)

    N = shapeFunctions(faceType, xi)
    return xi, np.einsum("pn,pnj->pj", N, nodeCoords), converged


#: Gauss-Legendre rules on a Line2 facet, in the facet's own barycentric coordinates, keyed by point
#: count. Weights sum to one, as for the triangle rules. Exact to degree 2n - 1.
_LINE_RULES = {}
for _n in (1, 2, 3):
    _positions, _weights = gaussLegendreRule(_n)
    _LINE_RULES[_n] = (
        np.column_stack([0.5 * (1.0 - _positions), 0.5 * (1.0 + _positions)]),
        _weights / 2.0,
    )


def facetQuadratureRule(nFacetNodes: int, nPoints: int) -> tuple[np.ndarray, np.ndarray]:
    """The quadrature rule for one contact facet, in the facet's own barycentric coordinates.

    Parameters
    ----------
    nFacetNodes
        3 for a Tria3 facet, 2 for a Line2 facet.
    nPoints
        The number of quadrature points requested.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The barycentric coordinates, shape ``(nPoints, nFacetNodes)``, and the weights, which sum to
        one -- so an integral over the facet is ``facetMeasure * sum(weights * f(points))``.
    """

    # the triangle rules (barycentric, weights summing to one) come from edelweissfe.utils.trianglequadrature
    rules = TRIANGLE_RULES_BY_POINTS if nFacetNodes == 3 else _LINE_RULES
    if nPoints not in rules:
        raise ValueError(
            f"facetQuadratureRule: no {nPoints}-point rule for a {nFacetNodes}-node facet. "
            f"Available: {sorted(rules.keys())}."
        )
    return rules[nPoints]


def sizesOfParentFaces(faceType: str, nodeCoordinates: np.ndarray) -> np.ndarray:
    """The size :math:`h` of parent faces, from their corner nodes: the length of a line face, the square root of the
    area of a quadrilateral face (half the cross product of its diagonals). A curved face is measured by its chords.

    Parameters
    ----------
    faceType
        One of the keys of :data:`PARENT_FACE_PARAMETRIC_COORDS`.
    nodeCoordinates
        The coordinates of the nodes of each face, in the canonical order (corners first), of shape
        ``(nFaces, nNodes, nDim)``.

    Returns
    -------
    numpy.ndarray
        The sizes, of shape ``(nFaces,)``.
    """

    x = np.asarray(nodeCoordinates)
    if faceType in ("bar2", "bar3"):
        return np.linalg.norm(x[:, 1] - x[:, 0], axis=-1)
    if faceType in ("quad4", "quad8"):
        return np.sqrt(0.5 * np.linalg.norm(np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]), axis=-1))
    raise ValueError(f"sizesOfParentFaces: unsupported parent face type '{faceType}'.")
