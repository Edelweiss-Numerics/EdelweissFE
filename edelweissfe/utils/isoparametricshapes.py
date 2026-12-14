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
Shape functions, their parametric derivatives and the inverse isoparametric mapping of the standard element shapes,
identified by their Ensight names (the ``ensightType`` of an element).

The node orderings are the ones of Marmot (and Abaqus):

* ``bar2``: :math:`\\xi = -1, +1`; ``bar3``: :math:`\\xi = -1, +1, 0` (end, end, mid).
* ``quad4``: corners counter-clockwise from :math:`(-1, -1)`; ``quad8``: corners, then the midsides, the midside
  ``4 + k`` between the corners ``k`` and ``k + 1``; ``quad9``: those of ``quad8``, then the centre.
* ``hexa8``: the four corners of the face :math:`\\zeta = -1`, then those of :math:`\\zeta = +1`, each
  counter-clockwise from :math:`(-1, -1)`; ``hexa20``: corners, the midsides of the bottom face, of the top face, and
  of the vertical edges.
* ``tria3``, ``tetra4``: the corners at the origin and on the parametric axes, :math:`N = L` with the area
  (volume) coordinates :math:`L = (1 - \\xi - \\eta, \\xi, \\eta)`, :math:`(1 - \\xi - \\eta - \\zeta, \\xi, \\eta, \\zeta)`;
  ``tria6``, ``tetra10``: the corners, then the mid nodes of the edges in the order of Abaqus and Marmot (triangle:
  1-2, 2-3, 3-1; tetrahedron: 1-2, 2-3, 3-1, 1-4, 2-4, 3-4), :math:`N_i = L_i (2 L_i - 1)` and
  :math:`N_{ij} = 4 L_i L_j`.

To add a shape: its node coordinates in :data:`NODE_PARAMETRIC_COORDINATES`, a branch in
:func:`shapeFunctionsAndDerivatives`, the parent domain in :func:`parentDomainExcess`, and a test entry (the tests of
``tests/test_isoparametricshapes_embedding.py`` run over all shapes).

Used to embed points (e.g., the nodes or integration points of reinforcement bars) in host elements, see
:mod:`edelweissfe.utils.embedding`, and for the faces of the contact surfaces, see
:mod:`edelweissfe.utils.parentfacegeometry`. The closest-point projection onto a curved face needs the second
derivatives as well (:func:`shapeFunctionSecondDerivatives`, for the lines and quadrilaterals).
"""

from collections.abc import Callable

import numpy as np

_QUAD_CORNERS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
_QUAD_MIDSIDES = np.array([[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
_QUAD_CENTRE = np.array([[0.0, 0.0]])
_HEXA_CORNERS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ]
)
_HEXA_MIDSIDES = np.array(
    [
        [0.0, -1.0, -1.0],
        [1.0, 0.0, -1.0],
        [0.0, 1.0, -1.0],
        [-1.0, 0.0, -1.0],
        [0.0, -1.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [-1.0, 0.0, 1.0],
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ]
)

_TRIA_CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
_TETRA_CORNERS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
#: The corner pairs of the mid nodes of the quadratic simplices (0-based), in node order
_TRIA_EDGES = ((0, 1), (1, 2), (2, 0))
_TETRA_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_QUAD_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))

#: The two corners of each mid-side node of the quadratic lines and faces whose nodes are the corners and the mid-side
#: nodes alone: mid-side node ``nCorners + k`` lies between the corners ``MIDSIDE_NODE_CORNERS[shape][k]``.
MIDSIDE_NODE_CORNERS = {"bar3": ((0, 1),), "quad8": _QUAD_EDGES, "tria6": _TRIA_EDGES}


def _midNodes(corners: np.ndarray, edges) -> np.ndarray:
    return np.array([0.5 * (corners[i] + corners[j]) for i, j in edges])


#: Parametric coordinates of the nodes of each supported shape.
NODE_PARAMETRIC_COORDINATES = {
    "bar2": np.array([[-1.0], [1.0]]),
    "bar3": np.array([[-1.0], [1.0], [0.0]]),
    "quad4": _QUAD_CORNERS,
    "quad8": np.vstack([_QUAD_CORNERS, _QUAD_MIDSIDES]),
    "quad9": np.vstack([_QUAD_CORNERS, _QUAD_MIDSIDES, _QUAD_CENTRE]),
    "hexa8": _HEXA_CORNERS,
    "hexa20": np.vstack([_HEXA_CORNERS, _HEXA_MIDSIDES]),
    "tria3": _TRIA_CORNERS,
    "tria6": np.vstack([_TRIA_CORNERS, _midNodes(_TRIA_CORNERS, _TRIA_EDGES)]),
    "tetra4": _TETRA_CORNERS,
    "tetra10": np.vstack([_TETRA_CORNERS, _midNodes(_TETRA_CORNERS, _TETRA_EDGES)]),
}

#: The simplex shapes (parent domain: L >= 0 with the area / volume coordinates L).
SIMPLEX_SHAPES = ("tria3", "tria6", "tetra4", "tetra10")

#: The parametric dimension of each supported shape.
PARAMETRIC_DIMENSION = {shape: coords.shape[1] for shape, coords in NODE_PARAMETRIC_COORDINATES.items()}


def _productWithout(factors: np.ndarray, d: int) -> np.ndarray:
    """The product of ``factors`` over the last axis, leaving out the entry ``d``."""
    return np.prod(np.delete(factors, d, axis=-1), axis=-1)


def _lagrangeTensorProductLinear(xi: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Multilinear shape functions of the corner nodes and their derivatives, at the points ``xi`` ``(..., dim)``."""
    factors = 0.5 * (1.0 + nodes * xi[..., None, :])  # (..., nNodes, dim)
    N = np.prod(factors, axis=-1)
    dN = np.stack([0.5 * nodes[:, d] * _productWithout(factors, d) for d in range(nodes.shape[1])], axis=-1)
    return N, dN


def _serendipity(xi: np.ndarray, corners: np.ndarray, midsides: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quadratic serendipity shape functions (quad8, hexa20) and their derivatives, at the points ``xi``
    ``(..., dim)``."""
    dim = corners.shape[1]
    points = xi[..., None, :]  # (..., 1, dim), against the nodes (nNodes, dim)

    # corners: prod(1 + xi_i xi) / 2^dim * (sum(xi_i xi) - (dim - 1))
    f = 1.0 + corners * points  # (..., nC, dim)
    p = np.prod(f, axis=-1) / 2**dim
    s = np.sum(corners * points, axis=-1) - (dim - 1)
    NCorners = p * s
    dNCorners = np.stack(
        [corners[:, d] * _productWithout(f, d) / 2**dim * s + p * corners[:, d] for d in range(dim)], axis=-1
    )

    # midsides: the coordinate with xi_i = 0 enters as (1 - xi^2), the others as (1 + xi_i xi) / 2
    onEdge = midsides == 0.0
    g = np.where(onEdge, 1.0 - points**2, 0.5 * (1.0 + midsides * points))  # (..., nM, dim)
    dg = np.where(onEdge, -2.0 * points, 0.5 * midsides)
    NMidsides = np.prod(g, axis=-1)
    dNMidsides = np.stack([dg[..., d] * _productWithout(g, d) for d in range(dim)], axis=-1)

    return np.concatenate([NCorners, NMidsides], axis=-1), np.concatenate([dNCorners, dNMidsides], axis=-2)


def _lagrangeFactors(xi: np.ndarray, nodes: np.ndarray, quadratic: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The one-dimensional Lagrange factors of a tensor-product shape, per node and direction, and their first and
    second derivatives, at the points ``xi`` ``(..., dim)``: linear, :math:`(1 + c \\xi) / 2`, or quadratic,
    :math:`\\xi (\\xi + c) / 2` for a node coordinate :math:`c = \\pm 1` and :math:`1 - \\xi^2` for :math:`c = 0`."""
    points = xi[..., None, :]  # (..., 1, dim), against the nodes (nNodes, dim)
    if not quadratic:
        f = 0.5 * (1.0 + nodes * points)
        return f, np.broadcast_to(0.5 * nodes, f.shape), np.zeros(f.shape)
    middle = nodes == 0.0
    f = np.where(middle, 1.0 - points**2, 0.5 * points * (points + nodes))
    df = np.where(middle, -2.0 * points, points + 0.5 * nodes)
    d2f = np.broadcast_to(np.where(middle, -2.0, 1.0), f.shape)
    return f, df, d2f


def _tensorProduct(f: np.ndarray, df: np.ndarray, d2f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The shape functions :math:`N = \\prod_d f_d`, their derivatives and their second derivatives from the
    one-dimensional factors ``(..., nNodes, dim)`` of :func:`_lagrangeFactors`."""
    dim = f.shape[-1]
    N = np.prod(f, axis=-1)
    dN = np.stack([df[..., d] * _productWithout(f, d) for d in range(dim)], axis=-1)
    d2N = np.empty(N.shape + (dim, dim))
    for d in range(dim):
        d2N[..., d, d] = d2f[..., d] * _productWithout(f, d)
        for e in range(d + 1, dim):
            others = np.prod(np.delete(f, (d, e), axis=-1), axis=-1)
            d2N[..., d, e] = d2N[..., e, d] = df[..., d] * df[..., e] * others
    return N, dN, d2N


def _serendipitySecondDerivatives(xi: np.ndarray, corners: np.ndarray, midsides: np.ndarray) -> np.ndarray:
    """The second derivatives of the serendipity shape functions of :func:`_serendipity`, at the points ``xi``
    ``(..., dim)``."""
    dim = corners.shape[1]
    points = xi[..., None, :]

    # corners: N = p s with p = prod(1 + xi_i xi) / 2^dim and s = sum(xi_i xi) - (dim - 1), whose second derivative
    # in the same direction vanishes: N_,de = p_,de s + p_,d xi_e + p_,e xi_d
    f = 1.0 + corners * points
    s = np.sum(corners * points, axis=-1) - (dim - 1)
    dp = np.stack([corners[:, d] * _productWithout(f, d) / 2**dim for d in range(dim)], axis=-1)
    d2NCorners = np.empty(s.shape + (dim, dim))
    for d in range(dim):
        d2NCorners[..., d, d] = 2.0 * dp[..., d] * corners[:, d]
        for e in range(d + 1, dim):
            dpde = corners[:, d] * corners[:, e] * np.prod(np.delete(f, (d, e), axis=-1), axis=-1) / 2**dim
            d2NCorners[..., d, e] = d2NCorners[..., e, d] = (
                dpde * s + dp[..., d] * corners[:, e] + dp[..., e] * corners[:, d]
            )

    # midsides: the tensor product of (1 - xi^2) and (1 + xi_i xi) / 2
    onEdge = midsides == 0.0
    g = np.where(onEdge, 1.0 - points**2, 0.5 * (1.0 + midsides * points))
    dg = np.where(onEdge, -2.0 * points, 0.5 * midsides)
    d2g = np.broadcast_to(np.where(onEdge, -2.0, 0.0), g.shape)
    _, _, d2NMidsides = _tensorProduct(g, dg, d2g)

    return np.concatenate([d2NCorners, d2NMidsides], axis=-3)


def _bar(xi: np.ndarray, quadratic: bool) -> tuple[np.ndarray, np.ndarray]:
    """Linear or quadratic shape functions of a bar and their derivatives, at the points ``xi`` ``(..., 1)``."""
    x = xi[..., 0]
    if not quadratic:
        N = np.stack([0.5 * (1 - x), 0.5 * (1 + x)], axis=-1)
        dN = np.broadcast_to(np.array([-0.5, 0.5]), N.shape).copy()
    else:
        N = np.stack([0.5 * (x - 1) * x, 0.5 * (x + 1) * x, 1 - x * x], axis=-1)
        dN = np.stack([x - 0.5, x + 0.5, -2 * x], axis=-1)
    return N, dN[..., None]


def _simplex(xi: np.ndarray, edges) -> tuple[np.ndarray, np.ndarray]:
    """Linear (``edges=None``) or quadratic simplex shape functions from the area / volume coordinates, at the points
    ``xi`` ``(..., dim)``."""
    dim = xi.shape[-1]
    L = np.concatenate([1.0 - np.sum(xi, axis=-1, keepdims=True), xi], axis=-1)
    dL = np.vstack([-np.ones(dim), np.eye(dim)])  # dL_i / dxi
    if edges is None:
        return L, np.broadcast_to(dL, L.shape + (dim,)).copy()
    i, j = np.array(edges).T
    N = np.concatenate([L * (2.0 * L - 1.0), 4.0 * L[..., i] * L[..., j]], axis=-1)
    dN = np.concatenate(
        [(4.0 * L[..., None] - 1.0) * dL, 4.0 * (L[..., i, None] * dL[j] + L[..., j, None] * dL[i])], axis=-2
    )
    return N, dN


def shapeFunctionsAndDerivatives(shape: str, xi) -> tuple[np.ndarray, np.ndarray]:
    """The shape functions and their derivatives w.r.t. the parametric coordinates, at one point or at many at once.

    Parameters
    ----------
    shape
        The Ensight name of the shape, e.g., ``quad8``.
    xi
        The parametric coordinates, shape ``(dim,)``; or many points, of shape ``(..., dim)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The shape functions ``(nNodes,)`` and their derivatives ``(nNodes, parametric dimension)``; for many points
        ``(..., nNodes)`` and ``(..., nNodes, parametric dimension)``.
    """
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    if shape in ("quad4", "hexa8"):
        return _lagrangeTensorProductLinear(xi, NODE_PARAMETRIC_COORDINATES[shape])
    if shape == "quad8":
        return _serendipity(xi, _QUAD_CORNERS, _QUAD_MIDSIDES)
    if shape == "quad9":
        return _tensorProduct(*_lagrangeFactors(xi, NODE_PARAMETRIC_COORDINATES[shape], quadratic=True))[:2]
    if shape == "hexa20":
        return _serendipity(xi, _HEXA_CORNERS, _HEXA_MIDSIDES)
    if shape in ("bar2", "bar3"):
        return _bar(xi, shape == "bar3")
    if shape in ("tria3", "tetra4"):
        return _simplex(xi, None)
    if shape == "tria6":
        return _simplex(xi, _TRIA_EDGES)
    if shape == "tetra10":
        return _simplex(xi, _TETRA_EDGES)
    raise NotImplementedError(f"Shape functions of '{shape}' elements are not implemented.")


def shapeFunctions(shape: str, xi) -> np.ndarray:
    """The shape functions at the parametric coordinates ``xi``, see :func:`shapeFunctionsAndDerivatives`."""
    return shapeFunctionsAndDerivatives(shape, xi)[0]


def shapeFunctionSecondDerivatives(shape: str, xi) -> np.ndarray:
    """The second derivatives of the shape functions w.r.t. the parametric coordinates, at one point or at many at
    once, for the lines and quadrilaterals (``bar2``, ``bar3``, ``quad4``, ``quad8``, ``quad9``).

    Parameters
    ----------
    shape
        The Ensight name of the shape.
    xi
        The parametric coordinates, shape ``(dim,)``; or many points, of shape ``(..., dim)``.

    Returns
    -------
    np.ndarray
        The second derivatives :math:`\\partial^2 N_a / \\partial \\xi_d \\partial \\xi_e`, of shape
        ``(nNodes, dim, dim)``; for many points ``(..., nNodes, dim, dim)``.
    """
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    if shape in ("bar2", "quad4"):
        return _tensorProduct(*_lagrangeFactors(xi, NODE_PARAMETRIC_COORDINATES[shape], quadratic=False))[2]
    if shape in ("bar3", "quad9"):
        return _tensorProduct(*_lagrangeFactors(xi, NODE_PARAMETRIC_COORDINATES[shape], quadratic=True))[2]
    if shape == "quad8":
        return _serendipitySecondDerivatives(xi, _QUAD_CORNERS, _QUAD_MIDSIDES)
    raise NotImplementedError(f"Second derivatives of the shape functions of '{shape}' elements are not implemented.")


#: The tolerance of "inside the parent domain" (in parametric coordinates): a point on a host element's boundary is
#: inside of both neighbours
INSIDE_TOLERANCE = 1e-8


def parentDomainExcess(shape: str, xi: np.ndarray) -> float:
    """By how much the parametric coordinates exceed the parent domain; negative if strictly inside."""
    xi = np.asarray(xi, dtype=float)
    if shape in SIMPLEX_SHAPES:
        return float(max(-np.min(xi), np.sum(xi) - 1.0))
    return float(np.max(np.abs(xi)) - 1.0)


def isInside(shape: str, xi: np.ndarray, tolerance: float = INSIDE_TOLERANCE) -> bool:
    """Whether the parametric coordinates ``xi`` lie inside of the parent domain (with a tolerance)."""
    return parentDomainExcess(shape, xi) <= tolerance


def parentDomainCenter(shape: str) -> np.ndarray:
    """The parametric coordinates of the center of the parent domain."""
    return NODE_PARAMETRIC_COORDINATES[shape].mean(axis=0)


#: Newton converged when the parametric correction is below this (dimensionless: parametric coordinates are O(1))
INVERSE_MAPPING_TOLERANCE = 1e-10


def newtonInverseMapping(
    shapeFunctionsAndDerivativesAt: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    nodeCoordinates: np.ndarray,
    x: np.ndarray,
    xiStart: np.ndarray,
    maxIterations: int = 50,
) -> tuple[np.ndarray, bool]:
    """The inverse isoparametric mapping by Newton's method: find :math:`\\boldsymbol{\\xi}` with
    :math:`\\boldsymbol{r}(\\boldsymbol{\\xi}) = \\sum_a N_a(\\boldsymbol{\\xi}) \\mathbf{X}_a - \\mathbf{x} = \\mathbf{0}`,

    .. math::

        \\mathbf{J} = \\sum_a \\mathbf{X}_a \\otimes \\frac{\\partial N_a}{\\partial \\boldsymbol{\\xi}}, \\qquad
        \\Delta\\boldsymbol{\\xi} = -\\mathbf{J}^{-1} \\boldsymbol{r}

    (e.g., Hughes, *The Finite Element Method*, ch. 3). The iteration runs on coordinates centred on the element,
    :math:`\\mathbf{X}_a - \\bar{\\mathbf{X}}`, :math:`\\mathbf{x} - \\bar{\\mathbf{X}}`: the round-off of the residual is then
    about :math:`\\varepsilon h` (element size :math:`h`) instead of :math:`\\varepsilon |\\mathbf{x}|`, which for a structure far
    from the origin (e.g., mm coordinates of a model of several metres) exceeds any absolute tolerance. It stops when
    the parametric correction is below :data:`INVERSE_MAPPING_TOLERANCE` (dimensionless).

    Parameters
    ----------
    shapeFunctionsAndDerivativesAt
        ``xi -> (N, dN_dXi)`` of the element.
    nodeCoordinates
        The nodal coordinates ``(nNodes, nDim)``, ordered as the shape functions.
    x
        The point.
    xiStart
        The start, e.g., the centre of the parent domain (inside it, and the unique solution of a convex element is
        reached from it).
    maxIterations
        The maximum number of Newton iterations.

    Returns
    -------
    tuple[np.ndarray, bool]
        The last iterate and whether it converged.
    """
    nodeCoordinates = np.asarray(nodeCoordinates, dtype=float)
    centre = nodeCoordinates.mean(axis=0)
    X = nodeCoordinates - centre
    xLocal = np.asarray(x, dtype=float) - centre
    xi = np.array(xiStart, dtype=float)
    for _ in range(maxIterations):
        N, dN_dXi = shapeFunctionsAndDerivativesAt(xi)
        residual = N @ X - xLocal
        J = X.T @ dN_dXi  # dX/dxi
        try:
            dXi = -np.linalg.solve(J, residual)
        except np.linalg.LinAlgError:
            return xi, False
        xi = xi + dXi
        if np.linalg.norm(dXi) < INVERSE_MAPPING_TOLERANCE:
            return xi, True
        if np.max(np.abs(xi)) > 1e3:  # diverged: far outside of a distorted element
            return xi, False
    return xi, False


def inverseMapping(shape: str, nodeCoordinates: np.ndarray, x: np.ndarray, maxIterations: int = 50) -> np.ndarray:
    """The parametric coordinates of a point ``x`` in an element, see :func:`newtonInverseMapping`.

    Parameters
    ----------
    shape
        The Ensight name of the shape; its parametric dimension must equal the spatial dimension.
    nodeCoordinates
        The nodal coordinates ``(nNodes, nDim)``.
    x
        The point.
    maxIterations
        The maximum number of Newton iterations.

    Returns
    -------
    np.ndarray
        The parametric coordinates, or ``None`` if the iteration did not converge (a point far outside of a
        distorted element, or a singular Jacobian) -- not converged, which is different from "outside": the point may
        still lie in the element.
    """
    xi, converged = newtonInverseMapping(
        lambda xi_: shapeFunctionsAndDerivatives(shape, xi_),
        nodeCoordinates,
        x,
        parentDomainCenter(shape),
        maxIterations,
    )
    return xi if converged else None
