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
Generates flat, geometry-only "contact facet" elements (:class:`~edelweissfe.elements.
contactsurfaceelement.Tria3ContactFacet` / ``Line2ContactFacet``) from an existing ``*surface``
definition, for use as the slave or master side of node-to-deformable-surface penalty contact.
Quad faces of 3D solids are split into two Tria3 facets via a fixed diagonal. Higher-order
element faces are either reduced to their linear corner-node subset (``triangulation=corner``,
exact for straight-edged meshes) or triangulated including their midside nodes
(``triangulation=midside``, strictly more accurate for curved faces). The facets carry
face-consistent per-node tributary area shares for the pressure-weighted contact formulation;
``nodalWeights`` selects between the facet tiling's own consistent shares and the non-negative
weighting that best approximates a *serendipity* face's consistent nodal loads. See the
:doc:`contact theory documentation </theory/contact>` for the full background.

``facets=wholeFace`` emits instead each source face itself as a single curved, geometry-only
contact element (:class:`~edelweissfe.elements.contactelement.element.ContactElement`, ``CONQUAD4`` /
``CONQUAD8`` / ``CONLINE2`` / ``CONLINE3``). The mortar contact requires such surfaces, since it
integrates over the overlap of two curved faces with their own shape functions; the node- and
segment-based contacts accept them as well and cut them into the facets this generator would cut
(:func:`asFacets`). Faces are emitted in the canonical parent-face node ordering, whose winding is the
source element's own outward one, so the element normals need no orientation correction.

The underlying :func:`buildContactFacets` is idempotent and re-runnable, so a
:class:`~edelweissfe.models.meshdependent.MeshDependent` consumer of these facets (e.g.
:mod:`~edelweissfe.constraints.nodetodeformablesurfacepenalty`) can regenerate them from the
current ``*surface`` definition after the source solid elements change underneath it (e.g. an AMR
refinement) as well as at setup time; the recipe is recorded in ``model.contactFacetRecipes``.

.. code-block:: edelweiss
    :caption: Example

    *modelGenerator, generator=surfaceElementGenerator, name=gen
        surface = mySurface
        name    = myContactSurface
"""

from dataclasses import dataclass

import numpy as np

from edelweissfe.config.elementlibrary import getElementClass
from edelweissfe.elements.contactsurfaceelement import (
    Line2ContactFacet,
    Tria3ContactFacet,
)
from edelweissfe.generators.base.generatorbase import GeneratorBase
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.sets.nodeset import NodeSet
from edelweissfe.utils.parentfacegeometry import (
    PARENT_FACE_OF_CONTACT_ELEMENT,
    PARENT_FACE_PARAMETRIC_COORDS,
    parentFaceAreaElement,
    parentFaceShapeFunctionsAt,
    parentFaceTangents,
)
from edelweissfe.utils.schema import schemaField

# Face-node-ordering tables, 0-indexed, reduced to each element type's linear corner nodes. Each
# face maps to a tuple of node-index groups: a 3-tuple is a Tria3 facet, a 2-tuple is a Line2 facet.
# Quad faces of 3D solids are split into two Tria3 facets via a diagonal, preserving the source
# face's winding (and thus outward orientation).
#
# hexa8/hexa20 faces follow Marmot's Hexa8/Hexa20::getBoundaryElementIndices (the Abaqus S1..S6
# convention), fan-triangulated from each face's first listed corner.
_FACE_TABLES = {
    "quad4": {
        1: ((0, 1),),
        2: ((1, 2),),
        3: ((2, 3),),
        4: ((3, 0),),
    },
    "quad8": {
        1: ((0, 1),),
        2: ((1, 2),),
        3: ((2, 3),),
        4: ((3, 0),),
    },
    "hexa8": {
        1: ((3, 2, 1), (3, 1, 0)),  # Ymin
        2: ((4, 5, 6), (4, 6, 7)),  # Ymax
        3: ((0, 1, 5), (0, 5, 4)),  # Xmin
        4: ((6, 5, 1), (6, 1, 2)),  # Zmax
        5: ((7, 6, 2), (7, 2, 3)),  # Xmax
        6: ((4, 7, 3), (4, 3, 0)),  # Zmin
    },
    "hexa20": {
        1: ((3, 2, 1), (3, 1, 0)),  # Ymin
        2: ((4, 5, 6), (4, 6, 7)),  # Ymax
        3: ((0, 1, 5), (0, 5, 4)),  # Xmin
        4: ((6, 5, 1), (6, 1, 2)),  # Zmax
        5: ((7, 6, 2), (7, 2, 3)),  # Xmax
        6: ((4, 7, 3), (4, 3, 0)),  # Zmin
    },
}

# Weight map of the 'serendipityOptimal' option for a midside-triangulated corner triangle (m_prev, c, m_next):
# the corner's weight goes in equal halves to its two adjacent midside nodes (column-stochastic, hence
# force-preserving). Facet-local form of Ntilde_mid = N_mid + 1/2 (N_c1 + N_c2), Ntilde_corner = 0.
_MODIFIED_CORNER_TRIANGLE_TRANSFORM = np.array(
    [
        [1.0, 0.5, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 1.0],
    ]
)

# Midside-triangulation tables for higher-order element faces: the 8-node face boundary polygon
# (c1, m1, c2, m2, c3, m3, c4, m4) is split into 4 corner triangles (m_prev, c_i, m_i) plus the central
# midside quad (m1, m2, m3, m4) split into 2 triangles (2D quad8 edges: 2 Line2 facets). A fan from a
# corner would instead contain degenerate (collinear) triangles on straight-edged meshes.
# hexa20 midside indices 8-19 lie on edges 0-1, 1-2, 2-3, 3-0, 4-5, 5-6, 6-7, 7-4, 0-4, 1-5, 2-6, 3-7.
_MIDSIDE_FACE_TABLES = {
    "quad8": {
        1: ((0, 4), (4, 1)),
        2: ((1, 5), (5, 2)),
        3: ((2, 6), (6, 3)),
        4: ((3, 7), (7, 0)),
    },
    "hexa20": {
        1: ((11, 3, 10), (10, 2, 9), (9, 1, 8), (8, 0, 11), (10, 9, 8), (10, 8, 11)),  # Ymin
        2: ((15, 4, 12), (12, 5, 13), (13, 6, 14), (14, 7, 15), (12, 13, 14), (12, 14, 15)),  # Ymax
        3: ((16, 0, 8), (8, 1, 17), (17, 5, 12), (12, 4, 16), (8, 17, 12), (8, 12, 16)),  # Xmin
        4: ((18, 6, 13), (13, 5, 17), (17, 1, 9), (9, 2, 18), (13, 17, 9), (13, 9, 18)),  # Zmax
        5: ((19, 7, 14), (14, 6, 18), (18, 2, 10), (10, 3, 19), (14, 18, 10), (14, 10, 19)),  # Xmax
        6: ((16, 4, 15), (15, 7, 19), (19, 3, 11), (11, 0, 16), (15, 19, 11), (15, 11, 16)),  # Zmin
    },
}


# Contact element type emitted per canonical parent face under facets='wholeFace'. The ordering
# canonicalParentFace returns -- corner cycle first, then the midside node of each corner-to-corner
# edge in the same cycle order -- is the node ordering of these element types, so the indices apply
# without permutation. Only the faces of EdelweissFE's solid elements appear here: CONQUAD9, CONTRI3
# and CONTRI6, which the mortar contact supports, would need 27-node hexahedra and tetrahedra and are
# reachable only from a hand-written element set.
_WHOLE_FACE_ELEMENT_TYPES = {
    "line2": "CONLINE2",
    "line3": "CONLINE3",
    "quad4": "CONQUAD4",
    "quad8": "CONQUAD8",
}


def canonicalParentFace(ensightType: str, faceNumber: int) -> tuple[str, tuple]:
    """The parent face of ``faceNumber``, as its canonical type and its element-local node indices
    in the canonical ordering of :mod:`~edelweissfe.utils.parentfacegeometry`.

    Derived from the face tables above rather than transcribed a third time, which is the point: a
    separate table of parent-face orderings would be one more chance to get a node ordering subtly
    wrong. The midside table lists every corner triangle as ``(m_prev, c, m_next)``, so the corner
    cycle is its middle entries and the midside between ``ck`` and ``c(k+1)`` is its last -- and the
    linear table's fan ``(a, b, c), (a, c, d)`` gives the corner cycle directly.

    The parent face is a property of the *element*, not of how the face was tiled: a hexa20 face is
    a quad8 parent face even under ``triangulation=corner``, where the facets happen to use only its
    corner nodes.

    Parameters
    ----------
    ensightType
        The source element's ensight type, e.g. ``"hexa20"``.
    faceNumber
        The face number, as used by the face tables.

    Returns
    -------
    tuple[str, tuple]
        The canonical face type and the parent face's element-local node indices in that ordering.
    """

    midsideTable = _MIDSIDE_FACE_TABLES.get(ensightType)
    if midsideTable is not None:
        groups = midsideTable.get(faceNumber)
        if groups is None:
            raise ValueError(
                f"surfaceElementGenerator: face {faceNumber} is not defined for element type " f"'{ensightType}'."
            )
        if len(groups[0]) == 3:
            corners = tuple(group[1] for group in groups[:4])
            midsides = tuple(group[2] for group in groups[:4])
            return "quad8", corners + midsides
        # a 2D higher-order element edge, split at its midside node into two Line2 facets
        return "line3", (groups[0][0], groups[1][1], groups[0][1])

    linearTable = _FACE_TABLES.get(ensightType)
    if linearTable is None:
        raise ValueError(
            f"surfaceElementGenerator: no face-node-ordering table available for element type " f"'{ensightType}'."
        )
    groups = linearTable.get(faceNumber)
    if groups is None:
        raise ValueError(
            f"surfaceElementGenerator: face {faceNumber} is not defined for element type " f"'{ensightType}'."
        )
    if len(groups[0]) == 3:
        return "quad4", (groups[0][0], groups[0][1], groups[0][2], groups[1][2])
    return "line2", tuple(groups[0])


def _canonicalFacetPattern(table: dict, ensightType: str) -> tuple:
    """The facets of a face table in the canonical node positions of the face, the same for every
    face of the element type (checked by a test)."""

    faceNumber = min(table[ensightType])
    _, canonicalIndices = canonicalParentFace(ensightType, faceNumber)
    position = {localIndex: k for k, localIndex in enumerate(canonicalIndices)}
    return tuple(tuple(position[i] for i in group) for group in table[ensightType][faceNumber])


#: How a whole face is cut into facets, in its canonical node positions: the midside triangulation of
#: a quadratic face and the corner triangulation of a linear one, exactly as this generator cuts the
#: same face from a solid element.
_WHOLE_FACE_FACETS = {
    "quad4": _canonicalFacetPattern(_FACE_TABLES, "hexa8"),
    "quad8": _canonicalFacetPattern(_MIDSIDE_FACE_TABLES, "hexa20"),
    "line2": _canonicalFacetPattern(_FACE_TABLES, "quad4"),
    "line3": _canonicalFacetPattern(_MIDSIDE_FACE_TABLES, "quad8"),
}


def facetsOfWholeFace(contactElement) -> list:
    """The flat facets of a whole-face contact element (``CONQUAD4``/``CONQUAD8``/``CONLINE2``/
    ``CONLINE3``, e.g. from a mesh generator or from ``facets=wholeFace``), cut and weighted exactly as
    this generator cuts the same face from a solid element (midside triangulation for a quadratic
    face, ``facetConsistent`` shares) and stamped with the face as their parent face.

    The facets are not added to any model: they are the contact constraints' own view of a whole-face
    surface, and carry the element number of the contact element they were cut from.

    Parameters
    ----------
    contactElement
        The whole-face contact element; its node order is the canonical one of its face.

    Returns
    -------
    list
        The facets, in face-table order.
    """

    faceType = PARENT_FACE_OF_CONTACT_ELEMENT[contactElement.elType]
    faceNodes = list(contactElement.nodes)
    parametricCoords = PARENT_FACE_PARAMETRIC_COORDS[faceType]
    facets = []
    for group in _WHOLE_FACE_FACETS[faceType]:
        facetType, facetClass = (
            ("Tria3ContactFacet", Tria3ContactFacet) if len(group) == 3 else ("Line2ContactFacet", Line2ContactFacet)
        )
        facet = facetClass(facetType, contactElement.elNumber)
        facet.setNodes([faceNodes[k] for k in group])
        facet.initializeElement()
        facet.setParentFace(
            faceType, getattr(contactElement, "parentElement", None), faceNodes, parametricCoords[list(group)]
        )
        facets.append(facet)
    _assignFaceShares(facets, "facetConsistent")
    return facets


def isWholeFaceElement(element) -> bool:
    """Whether a surface element is a whole element face (a curved ``CON*`` contact element of
    ``facets=wholeFace``) rather than a flat facet cut from one (``facets=triangulated``)."""

    return not hasattr(element, "parentFaceType") and getattr(element, "elType", None) in PARENT_FACE_OF_CONTACT_ELEMENT


def assignParentElements(surfaceElements: list, model) -> None:
    """Record its solid element on every contact surface element that knows none -- a whole face read
    from a mesh file, a facet built by hand: the solid element whose nodes contain all nodes of the
    surface element (a face belongs to exactly one). Its section then gives the thickness of a plane
    model (:meth:`~edelweissfe.models.femodel.FEModel.thicknessOf`), its size the round-off of the axis
    of an axisymmetric one. A surface element that no solid contains is left without, and refused
    where its element is needed.

    Parameters
    ----------
    surfaceElements
        The facets or whole-face contact elements of a contact surface.
    model
        The model, whose elements are searched.
    """

    orphans = [el for el in surfaceElements if getattr(el, "parentElement", None) is None]
    if not orphans:
        return
    wanted = {node for el in orphans for node in el.nodes}
    solidsOfNode = {}
    for element in model.elements.values():
        if not element.hasKernels or isWholeFaceElement(element) or not wanted.intersection(element.nodes):
            continue
        for node in element.nodes:
            if node in wanted:
                solidsOfNode.setdefault(node, []).append(element)
    for el in orphans:
        nodes = set(el.nodes)
        for solid in solidsOfNode.get(el.nodes[0], []):
            if nodes.issubset(solid.nodes):
                el.setParentElement(solid)
                break


def asFacets(elements: list, setName: str, model=None) -> list:
    """The elements of a contact surface as flat facets: facets as they are, whole-face contact
    elements cut by :func:`facetsOfWholeFace`. A surface mixing both is rejected.

    Parameters
    ----------
    elements
        The surface elements.
    setName
        The name of their element set, for the error message.
    model
        If given, the surface elements without a solid element get theirs first
        (:func:`assignParentElements`), and so do the facets cut from them.
    """

    if model is not None:
        assignParentElements(elements, model)
    wholeFace = [isWholeFaceElement(el) for el in elements]
    if not any(wholeFace):
        return elements
    if not all(wholeFace):
        raise ValueError(
            f"contact surface '{setName}' mixes whole element faces and facets; generate it with either "
            "facets=triangulated or facets=wholeFace."
        )
    return [facet for element in elements for facet in facetsOfWholeFace(element)]


def _stampParentFace(facet, sourceElement, faceType: str, canonicalIndices: tuple):
    """Record the parent face on one facet, mapping the facet's own nodes onto the parent face's
    canonical parametric coordinates.

    Parameters
    ----------
    facet
        The contact facet element to stamp.
    sourceElement
        The solid element the face belongs to.
    faceType
        The canonical parent face type, from :func:`canonicalParentFace`.
    canonicalIndices
        The parent face's element-local node indices in canonical order, from the same.
    """

    parametricCoords = PARENT_FACE_PARAMETRIC_COORDS[faceType]
    positionOfNode = {sourceElement.nodes[localIndex]: k for k, localIndex in enumerate(canonicalIndices)}
    try:
        vertexParametricCoords = np.array([parametricCoords[positionOfNode[node]] for node in facet.nodes])
    except KeyError as exception:
        raise ValueError(
            f"surfaceElementGenerator: facet {facet.elNumber} has a node that is not on the parent "
            f"face it was cut from (element {sourceElement.elNumber}, face type '{faceType}') -- the "
            "face tables and the canonical parent-face derivation disagree."
        ) from exception

    facet.setParentFace(
        faceType, sourceElement, [sourceElement.nodes[i] for i in canonicalIndices], vertexParametricCoords
    )


def _assignQuadraticEdgeShares(edgeFacets: list):
    """Lump a uniform pressure on a quadratic element edge consistently onto its two Line2 facets.

    The consistent nodal loads of a uniform pressure :math:`p` on a 3-node edge are
    :math:`p \\int N_a \\, ds`; for a straight edge with its midside node in the middle these are
    Simpson's weights :math:`(L/6,\\; 2L/3,\\; L/6)`. The equal per-facet split -- half of each
    facet's length to each of its two nodes -- gives :math:`(L/4,\\; L/2,\\; L/4)` instead, so that a
    node-based contact on CPE8/CPS8 elements carried a pressure alternating between 2/3 and 4/3 of
    the exact one in a patch test. Unlike on a quadratic quadrilateral face, all three integrals are
    positive here, and the mismatch is removed exactly.

    Each corner node, which lies on one facet only, receives its whole integral; the midside node's
    integral is divided between the two facets in the proportion of the part of it over each facet's
    parametric half. The integrals are evaluated on the parent edge in the reference configuration
    with a 4-point Gauss rule per half, exact for a straight edge whatever the position of its
    midside node.

    Parameters
    ----------
    edgeFacets
        The two Line2 facets of one quadratic edge, stamped with their parent face ``line3``.
    """

    for facet, shares in zip(edgeFacets, _quadraticEdgeShares(edgeFacets)):
        facet.setNodalAreaShares(shares)


def _quadraticEdgeShares(edgeFacets: list, axisymmetric: bool = False) -> list:
    """The nodal shares of :func:`_assignQuadraticEdgeShares`, one array per facet, with the length
    element ``ds`` or, ``axisymmetric``, the ring element ``2 pi R ds`` (``R = x_1`` of the reference
    coordinates, see :func:`axisymmetricNodalAreaShares`)."""

    faceNodes = edgeFacets[0].parentFaceNodes
    coords = np.array([node.coordinates for node in faceNodes])
    positions, weights = np.polynomial.legendre.leggauss(4)

    def integrals(lower: float, upper: float) -> np.ndarray:
        s = 0.5 * (lower + upper) + 0.5 * (upper - lower) * positions
        N = parentFaceShapeFunctionsAt("line3", s[:, None])
        ds = parentFaceAreaElement(parentFaceTangents("line3", s[:, None], coords))
        if axisymmetric:
            ds = ds * 2.0 * np.pi * (N @ coords[:, 0])
        return (0.5 * (upper - lower) * weights * ds) @ N

    halves = [np.sort(f.vertexParametricCoords[:, 0]) for f in edgeFacets]
    perHalf = [integrals(lo, hi) for lo, hi in halves]
    total = perHalf[0] + perHalf[1]
    result = []
    for facet, part in zip(edgeFacets, perHalf):
        shares = []
        for node in facet.nodes:
            k = faceNodes.index(node)
            # Canonical line3 ordering: end, end, mid.
            shares.append(part[k] if k == 2 else total[k])
        result.append(np.array(shares))
    return result


def _isQuadraticEdgePair(facets: list) -> bool:
    """Whether ``facets`` are the two Line2 facets of the midside triangulation of one quadratic edge."""

    return (
        len(facets) == 2
        and all(len(f.nodes) == 2 for f in facets)
        and all(getattr(f, "parentFaceType", None) == "line3" for f in facets)
        and all(f.vertexParametricCoords is not None for f in facets)
    )


def axisymmetricNodalAreaShares(facets: list) -> list:
    """The nodal area shares of the Line2 facets of a contact surface on axisymmetric solids: the ring
    areas ``int N_a 2 pi R ds`` instead of the lengths ``int N_a ds``, with the radius ``R = x_1``
    interpolated from the reference coordinates, as the axisymmetric Marmot elements take it.

    A facet of a linear edge (or of the corner triangulation of a quadratic one) gets the consistent
    shares of its own linear interpolation, ``2 pi L (2 R_a + R_b) / 6``; they sum to its ring area
    ``pi L (R_a + R_b)`` for any position, also with one node on the axis. The two facets of the midside
    triangulation of a quadratic edge get the integrals of the quadratic edge, split as for the plane
    edge (:func:`_assignQuadraticEdgeShares`), with ``2 pi R`` under the integral.

    Parameters
    ----------
    facets
        The Line2 contact facets of the surface.

    Returns
    -------
    list[numpy.ndarray]
        The shares of each facet, in the order of its nodes.
    """

    result = [None] * len(facets)
    pairs = {}
    for k, facet in enumerate(facets):
        if getattr(facet, "parentFaceType", None) == "line3" and facet.vertexParametricCoords is not None:
            pairs.setdefault(tuple(id(node) for node in facet.parentFaceNodes), []).append(k)
    for indices in pairs.values():
        edge = [facets[k] for k in indices]
        if _isQuadraticEdgePair(edge):
            for k, shares in zip(indices, _quadraticEdgeShares(edge, axisymmetric=True)):
                result[k] = shares
    for k, facet in enumerate(facets):
        if result[k] is not None:
            continue
        if len(facet.nodes) != 2:
            raise ValueError(f"axisymmetric contact: facet {facet.elNumber} is not a Line2 facet.")
        X = np.array([node.coordinates for node in facet.nodes])
        length = float(np.linalg.norm(X[1] - X[0]))
        R = X[:, 0]
        result[k] = 2.0 * np.pi * length / 6.0 * np.array([2.0 * R[0] + R[1], R[0] + 2.0 * R[1]])
    return result


def _assignQuadConsistentShares(quadFacets: list):
    """Assign the consistent lumping of a uniform pressure on a bilinear quad (quad area / 4 per
    node) to the two Tria3 facets triangulating it, distributing each node's quarter evenly over
    the triangles of this quad containing it -- removing the diagonal-position dependence of the
    equal per-triangle split.

    Known limitation (not yet addressed, candidate for future investigation): the equal quad
    area / 4 split is the consistent lumping of a *uniform* pressure only for an affine
    (parallelogram) quad; for a general distorted bilinear quad, the consistent nodal shares of a
    uniform pressure are not exactly equal quarters, so this is an approximation whose accuracy
    degrades with facet distortion. No test currently quantifies this error.

    Parameters
    ----------
    quadFacets
        The two Tria3 facet elements triangulating one quad.
    """

    quadArea = sum(f.nodalAreaShares.sum() for f in quadFacets)
    facetsOfNode = {}
    for facet in quadFacets:
        for node in facet.nodes:
            facetsOfNode[node] = facetsOfNode.get(node, 0) + 1
    for facet in quadFacets:
        facet.setNodalAreaShares([quadArea / 4.0 / facetsOfNode[node] for node in facet.nodes])


def _applyModifiedSerendipityShares(cornerTriangles: list):
    """Reassign each corner node's tributary share to its two adjacent midside nodes, yielding the
    modified serendipity shape functions ``Ntilde_mid = N_mid + 1/2 (N_c1 + N_c2)``,
    ``Ntilde_corner = 0``. This weighting is this implementation's; the defect it addresses, the
    negative serendipity corner function, is the one Puso, Laursen & Solberg (CMAME 197, 2008, Eq. 29)
    show for quadratic mortar contact.

    Why this particular weighting: for a quad8 face of area :math:`A` the consistent nodal loads of
    a uniform pressure are :math:`-pA/12` per corner and :math:`+pA/3` per midside node. A
    unilateral per-node penalty spring cannot carry the negative corner load -- a negative
    tributary area would turn that spring into an attractor -- so no admissible weighting is exact,
    and the mismatch against the consistent loads is a self-equilibrated, zero-moment corner/
    midside alternating load pattern that excites the face's quadratic surface modes (visible as
    surface undulation under contact, and not reduced by mesh refinement: it is a fixed fraction of
    the transmitted traction).

    Among all resultant-exact, non-negative weightings the mismatch per node is
    :math:`w_{\\text{corner}} + A/12`, monotone in the corner share, so a *vanishing* corner share
    is the optimum. That is this weighting: it reduces the mismatch from :math:`A/8` per node (the
    default ``facetConsistent`` shares of the midside triangulation) to :math:`A/12`, i.e. by a
    third, and it is provably the best a per-node weighting can do. Removing the remaining
    :math:`A/12` requires integrating a pressure *field* against the parent face's own quadratic
    shape functions (segment-to-segment/mortar), which this formulation does not do.

    Applied per facet: the midside table lists every corner triangle as ``(m_prev, c, m_next)``, so
    local index 1 is the corner and its two adjacent midside nodes on the parent face are exactly
    local indices 0 and 2. The redistribution therefore never leaves the facet, and stays correct
    for distorted and curved faces, whose four corner triangles have unequal areas.

    Side effect: the corner nodes of the affected faces end up with a zero tributary area, i.e.
    they are no longer contact points at all. This is intended (it is what removes the corner
    over-constraint), but it also means they carry no penetration guard.

    IMPORTANT, measured: no benefit has been demonstrated for this weighting. Wherever a quadratic
    face carries a near-uniform pressure, the unilateral constraint resolves the impossible tensile
    corner load by *opening the corner gaps* rather than by carrying a mis-distributed load -- in
    the matched hexa20 patch test all nine corner nodes lift off under both weightings, so their
    tributary area is already irrelevant and this reassignment changes the interface force by
    0.007% and nothing else. It can only matter where corner nodes are genuinely pressed into the
    master (convex slave corners, strongly non-matching interfaces), which no test here covers. See
    :ref:`serendipity-liftoff` in the contact theory documentation before reaching for this option.

    Parameters
    ----------
    cornerTriangles
        The four corner triangles of one midside-triangulated quadratic face, in table order.
    """

    for facet in cornerTriangles:
        shares = facet.nodalAreaShares.copy()
        shares[0] += 0.5 * shares[1]
        shares[2] += 0.5 * shares[1]
        shares[1] = 0.0
        facet.setNodalAreaShares(shares)
        facet.setWeightTransform(_MODIFIED_CORNER_TRIANGLE_TRANSFORM)


def _assignFaceShares(faceFacets: list, nodalWeights: str):
    """Assign the nodal area shares of the facets cut from one face.

    Parameters
    ----------
    faceFacets
        The facets of one face, in face-table order.
    nodalWeights
        'facetConsistent' or 'serendipityOptimal', see :func:`buildContactFacets`.
    """

    if len(faceFacets) == 2 and all(len(f.nodes) == 3 for f in faceFacets):
        # Two Tria3 from a linear quad face (fixed diagonal split): the per-triangle
        # equal split (measure/3 each) would give diagonal-position-dependent nodal
        # tributary areas, inconsistent with the unique lumping of a uniform pressure on
        # a bilinear quad face (face area / 4 per corner) -- the resulting force-vs-area
        # mismatch shows up as spurious contact pressure oscillation in an otherwise
        # exact patch test. Override: distribute each corner's area/4 evenly over the
        # triangles of THIS face containing it.
        _assignQuadConsistentShares(faceFacets)

    elif len(faceFacets) == 6 and all(len(f.nodes) == 3 for f in faceFacets):
        # Midside triangulation of a quadratic face: 4 corner triangles followed by the
        # 2 triangles of the central midside quad (table order). The central quad's fixed
        # diagonal would give its two diagonal midside nodes more incident triangles than
        # the other two -- asymmetric tributary areas on a symmetric face. Apply the same
        # quad-consistent lumping (area/4 per node) to the central quad; the corner
        # triangles keep their equal per-triangle split. NOTE: exact pointwise pressure
        # consistency is fundamentally unattainable for serendipity faces regardless of
        # the weights -- the consistent nodal forces of a uniform pressure on a quad8
        # face are NEGATIVE at the corners, which no unilateral per-node spring scheme
        # can reproduce (see the constraint documentation). nodalWeights=
        # 'serendipityOptimal' minimises, but cannot remove, that mismatch.
        _assignQuadConsistentShares(faceFacets[4:])
        if nodalWeights == "serendipityOptimal":
            _applyModifiedSerendipityShares(faceFacets[:4])

    elif (
        len(faceFacets) == 2
        and all(len(f.nodes) == 2 for f in faceFacets)
        and all(f.parentFaceType == "line3" for f in faceFacets)
    ):
        # Midside triangulation of a quadratic 2D element edge: two Line2 facets, lumped as the
        # quadratic edge itself would lump a uniform pressure.
        _assignQuadraticEdgeShares(faceFacets)


def buildContactFacets(
    model: FEModel,
    surfaceName: str,
    prefix: str,
    triangulation: str,
    nodalWeights: str,
    journal,
    *,
    facets: str = "triangulated",
) -> tuple[str, str]:
    """(Re)generate the contact facet elements tiling ``surfaceName`` under ``prefix``.

    Idempotent: any facets a previous call under the same ``prefix`` created are removed first, so
    this can be re-run after ``surfaceName`` changes underneath it (e.g. an AMR refinement of the
    solid elements it tiles -- the model's ``surfaces`` entry is kept in sync with the refined child
    faces by the modifier, see :mod:`~edelweissfe.modelmodifiers.adaptivity.hadaptivity`) as well as
    at setup time. The recipe (``surfaceName``, ``prefix``, ``triangulation``) is recorded in
    ``model.contactFacetRecipes`` keyed by the generated facet element set name, so a
    :class:`~edelweissfe.models.meshdependent.MeshDependent` consumer of these facets can find its
    way back to the source surface it needs to watch via
    :meth:`~edelweissfe.models.topologypipeline.TopologyPipeline.changesSince`.

    Parameters
    ----------
    model
        The model tree.
    surfaceName
        The name of an existing ``*surface`` definition.
    prefix
        The prefix for the generated element/node sets.
    triangulation
        The facet triangulation of higher-order element faces: 'corner' or 'midside'.
    nodalWeights
        The per-node contact weighting: 'facetConsistent' or 'serendipityOptimal'. Only meaningful
        for 'triangulated' facets.
    journal
        The journal instance.
    facets
        What to emit per source face: 'triangulated' (flat Tria3/Line2 facets tiling the face) or
        'wholeFace' (the face itself as one curved CON* contact element).

    Returns
    -------
    tuple[str, str]
        The generated ``(facetsSetName, nodesSetName)``.
    """

    if facets not in ("triangulated", "wholeFace"):
        raise ValueError(
            f"surfaceElementGenerator: facets '{facets}' is not supported. Use 'triangulated' or 'wholeFace'."
        )

    if facets == "wholeFace":
        # triangulation and nodalWeights describe how a face is cut up and how the pieces share its
        # area; a face kept whole is neither, so a non-default value is refused rather than ignored.
        inapplicable = [
            name
            for name, value, default in (
                ("triangulation", triangulation, "corner"),
                ("nodalWeights", nodalWeights, "facetConsistent"),
            )
            if value != default
        ]
        if inapplicable:
            raise ValueError(
                f"surfaceElementGenerator: {' and '.join(inapplicable)} cannot be combined with "
                "facets='wholeFace' -- a face that is kept whole is neither triangulated nor given "
                "tiling-derived nodal weights."
            )

    triangulation = triangulation.lower()
    if triangulation not in ("corner", "midside"):
        raise ValueError(
            f"surfaceElementGenerator: triangulation '{triangulation}' is not supported. Use 'corner' or 'midside'."
        )

    if nodalWeights not in ("facetConsistent", "serendipityOptimal"):
        raise ValueError(
            f"surfaceElementGenerator: nodalWeights '{nodalWeights}' is not supported. Use "
            "'facetConsistent' or 'serendipityOptimal'."
        )

    if surfaceName not in model.surfaces:
        raise ValueError(f"surfaceElementGenerator: surface '{surfaceName}' is not defined.")

    if nodalWeights == "serendipityOptimal" and triangulation != "midside":
        # Without midside nodes in the facets, all shares of a quadratic face would be zeroed.
        offending = sorted(
            {
                sourceElement.ensightType
                for elementSet in model.surfaces[surfaceName].values()
                for sourceElement in elementSet
                if sourceElement.ensightType in _MIDSIDE_FACE_TABLES
            }
        )
        if offending:
            raise ValueError(
                f"surfaceElementGenerator: nodalWeights='serendipityOptimal' requires "
                f"triangulation='midside', but surface '{surfaceName}' has higher-order source "
                f"elements ({', '.join(offending)}) and triangulation='{triangulation}'."
            )

    if nodalWeights == "serendipityOptimal":
        # The redistribution is applied to the four corner *triangles* of a midside-triangulated
        # quadratic face, so it only ever fires for a face that tiles into six Tria3 facets. A 2D
        # quadratic element edge tiles into two Line2 facets instead and reaches neither branch, so
        # without this the option would pass validation and then do nothing at all. Refuse: a
        # silent no-op is the worst of the three possible behaviours. It is also not merely
        # unimplemented -- a quadratic edge's consistent weights are Simpson's (L/6, 2L/3, L/6),
        # all non-negative, and the default weighting already assigns them
        # (_assignQuadraticEdgeShares), so there is no mismatch left for a corner-share
        # reassignment to reduce.
        unsupported = set()
        for elementSet in model.surfaces[surfaceName].values():
            for sourceElement in elementSet:
                midsideTable = _MIDSIDE_FACE_TABLES.get(sourceElement.ensightType)
                if midsideTable is None:
                    continue
                anyFaceGroups = next(iter(midsideTable.values()))
                if len(anyFaceGroups[0]) == 2:
                    unsupported.add(sourceElement.ensightType)
        unsupported = sorted(unsupported)
        if unsupported:
            raise ValueError(
                f"surfaceElementGenerator: nodalWeights='serendipityOptimal' is not available for "
                f"2D higher-order element edges, but surface '{surfaceName}' has source elements "
                f"({', '.join(unsupported)}) whose faces are Line2 facets. Use the default "
                "nodalWeights='facetConsistent'."
            )

    facetsSetName = f"{prefix}_facets"
    nodesSetName = f"{prefix}_nodes"

    # remove any facets a previous call under this prefix created, so re-running is idempotent
    for staleFacet in model.elementSets.get(facetsSetName, []):
        if staleFacet.elNumber in model.elements:
            model.removeElement(staleFacet.elNumber)

    surfaceDef = model.surfaces[surfaceName]

    # Facet numbers come from the model's monotonic allocator (TopologyPipeline.reserveElementNumbers),
    # never reusing deleted numbers, so that a restart replay reproduces them.
    newElements = {}

    for faceNumber, elementSet in surfaceDef.items():
        for sourceElement in elementSet:
            if facets == "wholeFace":
                # canonicalParentFace raises for an unknown element type or face number and returns the
                # face in the node ordering of the contact element.
                parentFaceType, parentFaceIndices = canonicalParentFace(sourceElement.ensightType, faceNumber)
                contactElementType = _WHOLE_FACE_ELEMENT_TYPES.get(parentFaceType)
                if contactElementType is None:
                    raise ValueError(
                        f"surfaceElementGenerator: no whole-face contact element available for a "
                        f"'{parentFaceType}' face (element type '{sourceElement.ensightType}', "
                        f"element {sourceElement.elNumber})."
                    )

                (elNumber,) = model.topology.reserveElementNumbers(1)
                contactElement = getElementClass(contactElementType, "edelweiss")(contactElementType, elNumber)
                contactElement.setNodes([sourceElement.nodes[i] for i in parentFaceIndices])
                contactElement.initializeElement()
                contactElement.setParentElement(sourceElement)
                newElements[elNumber] = contactElement
                continue

            faceTable = None
            if triangulation == "midside":
                faceTable = _MIDSIDE_FACE_TABLES.get(sourceElement.ensightType)
            if faceTable is None:
                faceTable = _FACE_TABLES.get(sourceElement.ensightType)
            if faceTable is None:
                raise ValueError(
                    f"surfaceElementGenerator: no face-node-ordering table available for element "
                    f"type '{sourceElement.ensightType}' (element {sourceElement.elNumber})."
                )

            faceNodeGroups = faceTable.get(faceNumber)
            if faceNodeGroups is None:
                raise ValueError(
                    f"surfaceElementGenerator: face {faceNumber} is not defined for element type "
                    f"'{sourceElement.ensightType}' (element {sourceElement.elNumber})."
                )

            parentFaceType, parentFaceIndices = canonicalParentFace(sourceElement.ensightType, faceNumber)

            faceFacets = []
            for localIndices in faceNodeGroups:
                facetNodes = [sourceElement.nodes[i] for i in localIndices]

                if len(localIndices) == 3:
                    facetElementType, facetClass = "Tria3ContactFacet", Tria3ContactFacet
                elif len(localIndices) == 2:
                    facetElementType, facetClass = "Line2ContactFacet", Line2ContactFacet
                else:
                    raise ValueError(
                        f"surfaceElementGenerator: unsupported face-node-group size "
                        f"{len(localIndices)} for element type '{sourceElement.ensightType}'."
                    )

                (elNumber,) = model.topology.reserveElementNumbers(1)
                facetElement = facetClass(facetElementType, elNumber)
                facetElement.setNodes(facetNodes)
                facetElement.initializeElement()
                _stampParentFace(facetElement, sourceElement, parentFaceType, parentFaceIndices)

                faceFacets.append(facetElement)
                newElements[elNumber] = facetElement

            _assignFaceShares(faceFacets, nodalWeights)

    for facetElement in newElements.values():
        model.createElement(facetElement)

    # model.elements was mutated outside the mesh modifier, so resync model.elementSets["all"].
    if "all" in model.elementSets:
        model.elementSets["all"].replaceMembers(list(model.elements.values()))

    # Mutate the sets in place to keep a stable identity across rebuilds, as consumers may cache them.
    if facetsSetName in model.elementSets:
        model.elementSets[facetsSetName].replaceMembers(list(newElements.values()))
    else:
        model.elementSets[facetsSetName] = ElementSet(facetsSetName, list(newElements.values()))

    seenNodes = set()
    facetNodesInOrder = []
    for facetElement in newElements.values():
        for node in facetElement.nodes:
            if node not in seenNodes:
                seenNodes.add(node)
                facetNodesInOrder.append(node)

    if nodesSetName in model.nodeSets:
        model.nodeSets[nodesSetName].replaceMembers(facetNodesInOrder)
    else:
        model.nodeSets[nodesSetName] = NodeSet(nodesSetName, facetNodesInOrder)
    model.contactFacetRecipes[facetsSetName] = (surfaceName, prefix, triangulation, nodalWeights, facets)

    journal.message(
        f"generated {len(newElements)} contact facet element(s) from surface '{surfaceName}' "
        f"into element set '{facetsSetName}'",
        "surfaceElementGenerator",
        1,
    )

    return facetsSetName, nodesSetName


@dataclass(frozen=True)
class SurfaceElementGeneratorSchema:
    """The options this generator accepts, owned by this module and never mutated from outside
    it.

    Unlike every other generator, ``name`` here is a *required scalar option* (the facet-set name
    prefix), independent of the ``*modelGenerator`` keyword's own top-line ``name`` argument (which
    this generator, uniquely among the built-ins, never reads).
    """

    surface: str | None = schemaField(
        description="The name of an existing *surface definition.", dtype=str, default=None, required=True
    )
    name: str | None = schemaField(
        description="The prefix for the generated element/node sets.", dtype=str, default=None, required=True
    )
    triangulation: str = schemaField(
        description="The facet triangulation of higher-order element faces: 'corner' (linear "
        "corner-node subset only; exact for straight-edged meshes) or 'midside' (triangulation of "
        "the full face boundary including midside nodes; strictly more accurate for curved "
        "faces). Linear element faces are unaffected by this option.",
        dtype=str,
        default="corner",
    )
    nodalWeights: str = schemaField(
        description="The per-node contact weighting of the generated facets: 'facetConsistent' "
        "(the consistent nodal loads of the flat facet tiling itself) or 'serendipityOptimal' "
        "(the resultant-exact, non-negative weighting that minimises the mismatch against a "
        "quadratic face's own consistent nodal loads, by reassigning each corner node's share to "
        "its two adjacent midside nodes). Reduces the spurious corner/midside load pattern on hexa20 "
        "contact surfaces by a third, at the price of corner nodes ceasing to be contact points -- "
        "but NO measured benefit has been demonstrated, because a quadratic face under near-uniform "
        "pressure lifts its corner nodes off anyway, which makes their weight moot; see the contact "
        "theory documentation. Requires triangulation='midside'; linear element faces are "
        "unaffected by this option.",
        dtype=str,
        default="facetConsistent",
    )
    facets: str = schemaField(
        description="What to emit per source face: 'triangulated' (flat Tria3/Line2 facets tiling "
        "the face) or 'wholeFace' (the face itself as one curved CONQUAD4/CONQUAD8/CONLINE2/CONLINE3 "
        "contact element). The mortar contact needs 'wholeFace'; the node- and segment-based contacts "
        "accept both. 'wholeFace' accepts neither triangulation nor nodalWeights: a face kept whole is "
        "not tiled.",
        dtype=str,
        default="triangulated",
    )


class Generator(GeneratorBase):
    """Generates flat, geometry-only "contact facet" elements
    (:class:`~edelweissfe.elements.contactsurfaceelement.Tria3ContactFacet` /
    ``Line2ContactFacet``) from an existing ``*surface`` definition. See the module docstring for
    the full background.
    """

    #: Option schema for this generator, per OptionSchemaProvider.
    schema = SurfaceElementGeneratorSchema

    def __init__(
        self,
        name: str,
        model: FEModel,
        journal: Journal,
        *,
        configuration: SurfaceElementGeneratorSchema = SurfaceElementGeneratorSchema(),
    ):
        """Constructible standalone, with no parser involvement.
        Populates ``model`` directly (via :func:`buildContactFacets`); construction *is* the
        generation.

        Parameters
        ----------
        name
            Unused: this generator's set-name prefix is ``configuration.name``, a required scalar
            option distinct from the ``*modelGenerator`` keyword's own top-line ``name``.
        model
            The model tree to populate. Mutated in place.
        journal
            The journal instance.
        configuration
            The options this generator accepts; ``surface``/``name`` are still required, see
            :class:`SurfaceElementGeneratorSchema`.
        """
        buildContactFacets(
            model,
            configuration.surface,
            configuration.name,
            configuration.triangulation,
            configuration.nodalWeights,
            journal,
            facets=configuration.facets,
        )
