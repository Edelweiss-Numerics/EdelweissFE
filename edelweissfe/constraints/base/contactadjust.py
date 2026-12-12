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
The strain-free initial adjustment of a contact pair, as Abaqus' ``*Contact Pair, ADJUST=a`` (Abaqus Interactions
Guide 2027x, "Contact Initialization for Contact Pairs in Abaqus/Standard"): the slave nodes whose distance to the
master surface, measured along the master normal that passes through the node, is at most ``a`` on the open side,
and every overclosed slave node however deep, are moved onto the master surface before the analysis starts, so
that the surfaces start out exactly touching. ``a = 0`` moves the overclosed nodes only. A node through which no
normal of the master surface passes -- one beside the master surface, whose closest point lies on its outer
edge -- is not moved. At a kink of the master surface, the nodes of the wedge through which no face normal passes
are moved onto the edge or corner of the kink (this implementation's reading of the normal through the node
there; the guide does not treat kinks).

The node is moved in the reference configuration, i.e. without strain: the elements that hold it are given its
new position before they initialize their geometry. That is only possible while the model is being set up,
which is when the contact constraints are constructed (as for the ``adjust`` option of the tie,
:mod:`~edelweissfe.constraints.tie`). The contact pairs are adjusted one after the other in the order of the
input file, as in Abaqus. A constraint that was constructed before and holds an adjusted node keeps the
position it cached, so the adjusting contact pair should not share slave nodes with a contact surface defined
above it in the input file.

Deviation from Abaqus: only the master faces whose centroid lies within ``a`` plus the diameter of the largest
master face of a slave node are searched, so an overclosure deeper than about ``a`` plus half that diameter is
not found and not resolved. Abaqus advises against correcting gross errors of the mesh design this way.
"""

import numpy as np
from scipy.spatial import cKDTree

from edelweissfe.constraints.base.contactpointsonslavesurface import (
    groupFacetsByParentFace,
    surfaceFaceNodes,
    surfaceFaceType,
)
from edelweissfe.generators.surfaceelementgenerator import isWholeFaceElement
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.utils.facetcontactgeometry import facetNormalAndMeasure
from edelweissfe.utils.parentfacegeometry import (
    PARENT_FACE_LOCAL_DIMENSION,
    parentFaceClosestPoints,
    parentFaceTangents,
    parentFaceUnitNormals,
)
from edelweissfe.utils.schema import schemaField

#: The convergence tolerance of the closest-point iteration, in the face coordinates.
_CLOSEST_POINT_TOLERANCE = 1e-10

#: The corner nodes (positions in the canonical order) of the edge (quad faces) or end (line faces) at each
#: parametric bound ``(direction, sign)`` of a face.
_BOUND_CORNERS = {
    2: {(0, -1): (3, 0), (0, +1): (1, 2), (1, -1): (0, 1), (1, +1): (2, 3)},
    1: {(0, -1): (0,), (0, +1): (1,)},
}

#: The largest offset of a node from the master normal at its closest point, relative to the size of the master
#: face, for which the normal counts as passing through the node. The closest-point iteration leaves an offset of
#: the order of its tolerance (``_CLOSEST_POINT_TOLERANCE``) times the face size; this bound is a hundred times
#: that. Chosen here.
_RELATIVE_NORMAL_OFFSET_TOLERANCE = 1e-8


def adjustField(remark: str = ""):
    """The schema field ``adjust`` every contact constraint that supports it declares, documented once; ``remark`` is
    appended to its description."""

    return schemaField(
        description="The strain-free initial adjustment, as Abaqus' *Contact Pair, ADJUST=a: every slave node "
        "within this distance of the master surface on the open side, measured along the master normal through "
        "the node, and every overclosed slave node, is moved onto the master surface before the analysis starts, "
        "so that the surfaces start out exactly touching; 0 moves the overclosed nodes only. The elements take up "
        "the new positions without strain. Nodes beside the master surface (through which no master normal "
        "passes) are not moved. Not given (the default): no adjustment." + remark,
        dtype=float,
        default=None,
    )


def _outwardSigns(faces: list, faceCoords: list) -> np.ndarray:
    """The sign that turns the normal of the canonical node order of each master face into its outward normal: a
    whole face is emitted in the outward winding of its element, a facet's face is aligned with the outward normal
    of the facet, at that facet's parametric centroid."""

    signs = np.ones(len(faces))
    for i, elements in enumerate(faces):
        element = elements[0]
        if isWholeFaceElement(element):
            continue
        facetNormal, _ = facetNormalAndMeasure(np.array([n.coordinates for n in element.nodes]))
        centroid = np.mean(np.asarray(element.vertexParametricCoords, dtype=float), axis=0)[None]
        tangents = parentFaceTangents(element.parentFaceType, centroid, faceCoords[i])
        signs[i] = 1.0 if parentFaceUnitNormals(tangents)[0] @ facetNormal > 0.0 else -1.0
    return signs


def _outerBounds(faces: list, faceTypes: list) -> list:
    """Per master face, the parametric bounds ``(direction, sign)`` that lie on the outer boundary of the master
    surface: an edge (quad faces) or end (line faces) that no other master face shares."""

    keys = []
    for elements, faceType in zip(faces, faceTypes):
        nodes = surfaceFaceNodes(elements[0])
        bounds = _BOUND_CORNERS[PARENT_FACE_LOCAL_DIMENSION[faceType]]
        keys.append({bound: frozenset(nodes[i] for i in corners) for bound, corners in bounds.items()})
    count = {}
    for faceKeys in keys:
        for key in faceKeys.values():
            count[key] = count.get(key, 0) + 1
    return [{bound for bound, key in faceKeys.items() if count[key] == 1} for faceKeys in keys]


def adjustSlaveNodes(
    model: FEModel,
    slaveElements: list,
    masterElements: list,
    adjust: float,
    owner: str,
    journal: Journal,
    identification: str,
) -> list:
    """Move the slave nodes within ``adjust`` of the master surface, and the overclosed ones, onto it, and let
    every element holding a moved node take up its new position.

    Parameters
    ----------
    model
        The model tree; its elements are re-assigned their nodes.
    slaveElements
        The slave surface elements (facets carrying a parent face, or whole faces). Every node of their parent
        faces, midside nodes included, is a candidate.
    masterElements
        The master surface elements.
    adjust
        The depth ``a`` of the adjustment zone on the open side, >= 0.
    owner
        The name of the constraint, for the messages.
    journal
        The journal.
    identification
        The journal sender tag of the constraint.

    Returns
    -------
    list
        The moved nodes.
    """

    if adjust < 0.0:
        raise ValueError(f"Constraint '{owner}': adjust must not be negative.")

    slaveNodes = list(dict.fromkeys(node for element in slaveElements for node in surfaceFaceNodes(element)))
    faces = list(groupFacetsByParentFace(masterElements).values())
    faceTypes = [surfaceFaceType(elements[0]) for elements in faces]
    unsupported = {t for t in faceTypes if t not in PARENT_FACE_LOCAL_DIMENSION}
    if unsupported:
        raise ValueError(f"Constraint '{owner}': adjust does not support master faces of type {sorted(unsupported)}.")
    faceCoords = [np.array([node.coordinates for node in surfaceFaceNodes(elements[0])]) for elements in faces]
    if not slaveNodes or not faces:
        return []
    outward = _outwardSigns(faces, faceCoords)
    outerBounds = _outerBounds(faces, faceTypes)

    centroids = np.array([coords.mean(axis=0) for coords in faceCoords])
    faceRadius = max(float(np.linalg.norm(coords - coords.mean(axis=0), axis=1).max()) for coords in faceCoords)
    slaveCoords = np.array([node.coordinates for node in slaveNodes], dtype=float)
    candidates = cKDTree(centroids).query_ball_point(slaveCoords, adjust + 2.0 * faceRadius)

    # Per slave node, the closest point among the candidate faces whose normal passes through the node, and its
    # signed distance along the outward normal (negative: overclosed). At a kink of the master surface -- between
    # two faces of a faceted curve, or at the node of two quadratic faces -- no face normal passes through the nodes
    # of a wedge on one side; there the closest point is the shared edge or corner, whose normals (those of the
    # faces meeting there) span the wedge. Such a point counts as well, unless it
    # lies on the outer boundary of the master surface, beside which a node is not moved.
    pairs = [(s, f) for s, faceList in enumerate(candidates) for f in faceList]
    bestDistance = np.full(len(slaveNodes), np.inf)
    bestSigned = np.zeros(len(slaveNodes))
    bestSize = np.zeros(len(slaveNodes))
    bestPoint = np.zeros_like(slaveCoords)
    for faceType in set(faceTypes):
        typed = [(s, f) for s, f in pairs if faceTypes[f] == faceType]
        if not typed:
            continue
        s, f = (np.array(v, dtype=int) for v in zip(*typed))
        nodeCoords = np.array([faceCoords[i] for i in f])
        xi0 = np.zeros((len(s), PARENT_FACE_LOCAL_DIMENSION[faceType]))
        sizes = np.linalg.norm(nodeCoords.max(axis=1) - nodeCoords.min(axis=1), axis=1)
        xi, points, _ = parentFaceClosestPoints(faceType, nodeCoords, slaveCoords[s], xi0, _CLOSEST_POINT_TOLERANCE)
        offsets = slaveCoords[s] - points
        normals = parentFaceUnitNormals(parentFaceTangents(faceType, xi, nodeCoords)) * outward[f][:, None]
        signed = np.einsum("pj,pj->p", offsets, normals)
        lateral = np.linalg.norm(offsets - signed[:, None] * normals, axis=1)
        throughNode = lateral <= _RELATIVE_NORMAL_OFFSET_TOLERANCE * sizes
        atInnerBound = np.array(
            [
                not any(
                    (d, int(np.sign(xi[k, d]))) in outerBounds[f[k]]
                    for d in range(xi.shape[1])
                    if abs(xi[k, d]) >= 1.0 - _CLOSEST_POINT_TOLERANCE
                )
                and np.any(np.abs(xi[k]) >= 1.0 - _CLOSEST_POINT_TOLERANCE)
                for k in range(len(s))
            ],
            dtype=bool,
        )
        distances = np.linalg.norm(offsets, axis=1)
        for k in np.flatnonzero(throughNode | atInnerBound):
            if distances[k] < bestDistance[s[k]]:
                bestDistance[s[k]] = distances[k]
                bestSigned[s[k]] = signed[k]
                bestSize[s[k]] = sizes[k]
                bestPoint[s[k]] = points[k]

    found = np.isfinite(bestDistance)
    # Overclosed beyond the round-off of the signed distance: a node in the tangent plane of the face beside it --
    # in the plane of a flat master surface beyond its edge, or of an end face next to a rounded edge -- has the
    # signed distance zero up to round-off, of either sign; taken as overclosed it would be pulled along the plane
    # onto the edge.
    overclosed = found & (bestSigned < -_RELATIVE_NORMAL_OFFSET_TOLERANCE * bestSize)
    move = found & (bestDistance > 0.0) & (overclosed | (bestDistance <= adjust))
    moved = []
    for s in np.flatnonzero(move):
        slaveNodes[s].coordinates[:] = bestPoint[s]
        moved.append(slaveNodes[s])

    if moved:
        movedSet = set(moved)
        for element in model.elements.values():
            if not movedSet.isdisjoint(element.nodes):
                element.setNodes(element.nodes)

    if journal is None:
        return moved
    nOverclosed = int(np.sum(move & overclosed))
    # slave nodes near master faces (candidates of the search) through which no master normal passes
    nBeside = int(np.sum(np.array([len(faceList) > 0 for faceList in candidates]) & ~found))
    journal.message(
        f"{owner}: adjusted {len(moved)} of {len(slaveNodes)} slave node(s) onto the master surface, "
        f"{nOverclosed} of them overclosed (adjust = {adjust:g}, largest move "
        f"{bestDistance[move].max() if moved else 0.0:.4g})"
        + (f", {nBeside} beside the master surface left in place" if nBeside else ""),
        identification,
    )
    return moved
