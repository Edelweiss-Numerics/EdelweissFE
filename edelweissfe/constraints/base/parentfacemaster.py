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
The projection of contact points onto the *curved* parent faces of a master surface, for
``masterGeometry=parentFaces`` of :mod:`~edelweissfe.constraints.surfacetodeformablesurfacepenalty`.

By default that constraint projects a point onto the flat facets of the master and maps the closest point into the
facet's parent face; the normal is the facet's. On a curved master -- the quadratic faces of a cylinder -- the facets
are chords of the surface, and the closest point and the normal of the facets are those of the chords. Here, the
closest point on the curved parent faces is found instead, by Newton's method for the minimum distance problem
(Wriggers 2006, Eqs. 4.2-4.3, linearized as in Eqs. 9.81-9.82, p. 243), from a starting point on each candidate face,
and the normal is the parent face's there (Eq. 4.4). The candidate faces are found by a broadphase over the flat facets
of a triangulated master, or over the faces themselves on a master of whole element faces (``facets=wholeFace``).
"""

import numpy as np
from scipy.spatial import cKDTree

from edelweissfe.constraints.base.contactpointsonslavesurface import (
    groupFacetsByParentFace,
    surfaceFaceNodes,
    surfaceFaceType,
)
from edelweissfe.models.femodel import FEModel
from edelweissfe.utils.facetcontactgeometry import (
    closestFacetCandidates,
    closestFacetsWithTies,
    facetClosestPoints,
    facetNormalAndMeasure,
    firstOfEachGroup,
)
from edelweissfe.utils.meshtools import currentNodeCoordinates
from edelweissfe.utils.parentfacegeometry import (
    PARENT_FACE_LOCAL_DIMENSION,
    parentFaceClosestPoints,
    parentFaceShapeFunctionsAt,
    parentFaceTangents,
    parentFaceUnitNormals,
)


class ParentFaceMaster:
    """The curved parent faces of a master surface, and the projection of points onto them.

    The master surface elements are grouped by parent face: per face its elements (facets, or the whole face itself),
    type, reference node coordinates, the orientation of its canonical node order relative to the outward normal, and
    the faces it shares a corner with.

    Parameters
    ----------
    elements
        The master surface elements: flat facets carrying a parent face, or whole-face contact elements.
    kind
        'triangulated' or 'wholeFace', see
        :func:`~edelweissfe.constraints.base.contactpointsonslavesurface.surfaceKind`.
    constraintName
        The name of the constraint, for the error messages.

    Attributes
    ----------
    faceFacets : list[list[int]]
        Per face, the indices of its elements in ``elements``.
    faceTypes : list[str]
        Per face, its type.
    faceOfElement : numpy.ndarray
        The face of each element.
    """

    def __init__(self, elements: list, kind: str, constraintName: str):
        self.elements = list(elements)
        self.kind = kind
        self.nDim = len(self.elements[0].nodes[0].coordinates) if self.elements else 0

        elementIndex = {id(element): i for i, element in enumerate(self.elements)}
        groups = list(groupFacetsByParentFace(self.elements).values())
        unsupported = [group[0] for group in groups if surfaceFaceType(group[0]) not in PARENT_FACE_LOCAL_DIMENSION]
        if unsupported:
            raise ValueError(
                f"Constraint '{constraintName}': the projection onto the curved master face does not support parent "
                f"face type '{surfaceFaceType(unsupported[0])}' (master element {unsupported[0].elNumber})."
            )

        self.faceFacets = [[elementIndex[id(element)] for element in group] for group in groups]
        self.faceTypes = [surfaceFaceType(group[0]) for group in groups]
        self.faceNodes = [surfaceFaceNodes(group[0]) for group in groups]
        self.faceReferenceCoordinates = [np.array([n.coordinates for n in nodes]) for nodes in self.faceNodes]
        self.faceOfElement = np.empty(len(self.elements), dtype=np.intp)
        for face, members in enumerate(self.faceFacets):
            self.faceOfElement[members] = face

        # The canonical node order fixes the sign of a_1 x a_2 (or of the rotated tangent). A whole face is emitted in
        # the source element's outward winding; a facet's face is aligned with the outward normal of the facet, at that
        # facet's parametric centroid.
        self.faceSign = np.ones(len(groups))
        for face, group in enumerate(groups):
            if kind == "wholeFace":
                continue
            facet = group[0]
            facetNormal, _ = facetNormalAndMeasure(np.array([n.coordinates for n in facet.nodes]))
            centroid = np.mean(np.asarray(facet.vertexParametricCoords, dtype=float), axis=0)[None]
            tangents = parentFaceTangents(facet.parentFaceType, centroid, self.faceReferenceCoordinates[face])
            self.faceSign[face] = 1.0 if parentFaceUnitNormals(tangents)[0] @ facetNormal > 0.0 else -1.0

        corners = [
            set(nodes[: 2 if PARENT_FACE_LOCAL_DIMENSION[t] == 1 else 4])
            for nodes, t in zip(self.faceNodes, self.faceTypes)
        ]
        facesOfNode = {}
        for face, nodes in enumerate(corners):
            for node in nodes:
                facesOfNode.setdefault(node, []).append(face)
        self.faceNeighbours = [sorted({other for node in nodes for other in facesOfNode[node]}) for nodes in corners]

        self._referenceCoordinatesOfElements = [np.array([n.coordinates for n in el.nodes]) for el in self.elements]

    @property
    def localDimension(self) -> int:
        """The parametric dimension of the master faces: 2 in 3D, 1 in 2D."""

        return {PARENT_FACE_LOCAL_DIMENSION[t] for t in self.faceTypes}.pop() if self.faceTypes else 2

    def project(
        self, model: FEModel, points: np.ndarray, searchDistance: float | None, tieTolerance: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The closest point of each point on the curved master faces, in the configuration of the model.

        Parameters
        ----------
        model
            The model, whose node field ``displacement`` places the master.
        points
            The points, (nPoints, nDim).
        searchDistance
            The distance within which the broadphase looks for candidate faces; None for any.
        tieTolerance
            Two faces within this distance of a point count as equally close; the lower face wins.

        Returns
        -------
        tuple
            Per point: the closest face (-1 if none), the parametric coordinates of the closest point in it, the
            outward unit normal of the face there, the closest point, and the distance to it.
        """

        nPoints = len(points)
        face = np.full(nPoints, -1, dtype=np.intp)
        xi = np.zeros((nPoints, self.localDimension))
        normal = np.zeros((nPoints, self.nDim))
        closest = np.zeros((nPoints, self.nDim))
        distance = np.full(nPoints, np.inf)
        if not nPoints or not self.elements:
            return face, xi, normal, closest, distance

        if self.kind == "triangulated":
            pairPoint, pairFace, pairStart = self._triangulatedCandidates(model, points, searchDistance, tieTolerance)
        else:
            pairPoint, pairFace, pairStart = self._wholeFaceCandidates(model, points, searchDistance)
        if not len(pairPoint):
            return face, xi, normal, closest, distance

        pairXi, pairNormal, pairClosest, pairDistance = self._projectOntoParentFaces(
            model, points, pairPoint, pairFace, pairStart
        )
        smallest = np.full(nPoints, np.inf)
        np.minimum.at(smallest, pairPoint, pairDistance)
        equallyClose = np.flatnonzero(pairDistance <= smallest[pairPoint] + tieTolerance)
        # Pairs are ordered by point and, per point, by ascending face: keep each point's first.
        chosen = firstOfEachGroup(pairPoint, equallyClose)
        chosenPoints = pairPoint[chosen]
        face[chosenPoints] = pairFace[chosen]
        xi[chosenPoints] = pairXi[chosen]
        normal[chosenPoints] = pairNormal[chosen]
        closest[chosenPoints] = pairClosest[chosen]
        distance[chosenPoints] = pairDistance[chosen]
        return face, xi, normal, closest, distance

    def _triangulatedCandidates(
        self, model: FEModel, points: np.ndarray, searchDistance: float | None, tieTolerance: float
    ) -> tuple:
        """The candidate master faces of each point on a triangulated master surface, with a starting point on each.

        The search runs on the flat facets with the node-based constraint's exact broadphase. The candidates are the
        faces of a point's candidate facets and every face sharing a corner with the face of its closest facet, so
        that a point whose curved projection leaves that face is passed to the neighbour it lies over. On each
        candidate face, the starting point is the closest point on its flat facets, mapped into the face (Wriggers
        2006, Eqs. 9.81-9.82, p. 243: "using as a starting value the solution for a flat surface").

        Returns
        -------
        tuple
            Per (point, face) pair: the point, the face, and the parametric starting point.
        """

        facetCoords = [
            currentNodeCoordinates(el.nodes, model, self._referenceCoordinatesOfElements[i])
            for i, el in enumerate(self.elements)
        ]
        candidatesPerPoint = closestFacetCandidates(points, facetCoords, searchDistance)
        closestFacet, _, _, _ = closestFacetsWithTies(points, facetCoords, candidatesPerPoint, tieTolerance)

        pairPoint, pairFace = [], []
        for p in np.flatnonzero(closestFacet >= 0):
            faces = {int(self.faceOfElement[f]) for f in candidatesPerPoint[p]}
            faces.update(self.faceNeighbours[int(self.faceOfElement[closestFacet[p]])])
            faces = sorted(faces)
            pairPoint.extend([p] * len(faces))
            pairFace.extend(faces)
        pairPoint = np.array(pairPoint, dtype=np.intp)
        pairFace = np.array(pairFace, dtype=np.intp)
        xi = np.zeros((len(pairPoint), self.localDimension))
        if not len(pairPoint):
            return pairPoint, pairFace, xi

        startFacets = [(k, f) for k, face in enumerate(pairFace) for f in self.faceFacets[face]]
        startPair = np.array([k for k, _ in startFacets], dtype=np.intp)
        startFacet = np.array([f for _, f in startFacets], dtype=np.intp)
        stacked = np.asarray(facetCoords, dtype=float)
        weights, distances = facetClosestPoints(points[pairPoint[startPair]], stacked[startFacet])
        best = np.full(len(pairPoint), np.inf)
        np.minimum.at(best, startPair, distances)
        first = firstOfEachGroup(startPair, np.flatnonzero(distances == best[startPair]))
        xi[startPair[first]] = np.einsum(
            "pk,pkd->pd",
            weights[first],
            np.array([self.elements[f].vertexParametricCoords for f in startFacet[first]], dtype=float),
        )
        return pairPoint, pairFace, xi

    def _wholeFaceCandidates(self, model: FEModel, points: np.ndarray, searchDistance: float | None) -> tuple:
        """The candidate master faces of each point on a whole-face master surface, with a starting point on each.

        The faces are searched by their centroids in a k-d tree: with :math:`d_0` the distance to the nearest centroid
        and :math:`r` the largest centroid-to-point distance of any face (taken from a sampling of the curved faces,
        with a margin), every face that could hold the closest point has its centroid within :math:`d_0 + r`. The
        faces sharing a corner with the nearest one are added, as on a triangulated master. On each candidate face,
        the starting point is the closest of a regular sampling of the curved face.

        Returns
        -------
        tuple
            Per (point, face) pair: the point, the face, and the parametric starting point.
        """

        nFaces = len(self.faceNodes)
        localDim = self.localDimension

        # A 5 x 5 (2D: 5) sampling of each face; chosen here.
        samples = np.linspace(-1.0, 1.0, 5)
        if localDim == 2:
            sampleXi = np.array([[x, y] for x in samples for y in samples])
        else:
            sampleXi = samples[:, None]
        samplePoints = np.empty((nFaces, len(sampleXi), self.nDim))
        for face in range(nFaces):
            coords = currentNodeCoordinates(self.faceNodes[face], model, self.faceReferenceCoordinates[face])
            samplePoints[face] = parentFaceShapeFunctionsAt(self.faceTypes[face], sampleXi) @ coords
        centroids = samplePoints.mean(axis=1)
        # The sampled radius misses at most the bulge between samples, hence the margin.
        rMax = 1.5 * float(np.linalg.norm(samplePoints - centroids[:, None, :], axis=2).max())

        tree = cKDTree(centroids)
        nearestDistance, nearestFace = tree.query(points, k=1)
        radius = nearestDistance + rMax
        if searchDistance is not None:
            radius = np.minimum(radius, searchDistance + rMax)
        balls = tree.query_ball_point(points, radius)

        pairPoint, pairFace = [], []
        for p, ball in enumerate(balls):
            faces = sorted(set(ball) | set(self.faceNeighbours[int(nearestFace[p])]))
            pairPoint.extend([p] * len(faces))
            pairFace.extend(faces)
        pairPoint = np.array(pairPoint, dtype=np.intp)
        pairFace = np.array(pairFace, dtype=np.intp)
        sampleDistances = np.linalg.norm(samplePoints[pairFace] - points[pairPoint][:, None, :], axis=2)
        return pairPoint, pairFace, sampleXi[np.argmin(sampleDistances, axis=1)]

    def _projectOntoParentFaces(
        self,
        model: FEModel,
        points: np.ndarray,
        pairPoint: np.ndarray,
        pairFace: np.ndarray,
        pairStart: np.ndarray,
    ) -> tuple:
        """The closest point of each point on each of its candidate curved master faces.

        On each candidate face, Newton's method for the minimum distance problem (Wriggers 2006, Eqs. 4.2-4.3,
        linearized as in Eqs. 9.81-9.82) runs from the given starting point, see
        :func:`~edelweissfe.utils.parentfacegeometry.parentFaceClosestPoints`. Where the iteration does not converge,
        the starting point is kept for that face.

        Parameters
        ----------
        pairPoint, pairFace, pairStart
            Per (point, face) pair: the point, the candidate face, and the parametric starting point on it.

        Returns
        -------
        tuple
            Per pair: the parametric coordinates of the closest point, the outward unit normal of the face there,
            the closest point, and the distance.
        """

        nDim = self.nDim
        nPairs = len(pairPoint)
        faceCoords = {
            face: currentNodeCoordinates(self.faceNodes[face], model, self.faceReferenceCoordinates[face])
            for face in np.unique(pairFace).tolist()
        }
        xi = np.array(pairStart, dtype=float)

        closestPoint = np.zeros((nPairs, nDim))
        normal = np.zeros((nPairs, nDim))
        tolerance = 1e-12
        for faceType in sorted(set(self.faceTypes)):
            k = np.flatnonzero(np.array([self.faceTypes[face] == faceType for face in pairFace], dtype=bool))
            if not len(k):
                continue
            nodeCoords = np.array([faceCoords[face] for face in pairFace[k]])
            xiStart = xi[k]
            xiNew, xNew, converged = parentFaceClosestPoints(
                faceType, nodeCoords, points[pairPoint[k]], xiStart, tolerance
            )
            xiNew[~converged] = xiStart[~converged]
            xNew[~converged] = np.einsum(
                "pk,pkj->pj", parentFaceShapeFunctionsAt(faceType, xiStart[~converged]), nodeCoords[~converged]
            )
            xi[k], closestPoint[k] = xiNew, xNew
            normal[k] = parentFaceUnitNormals(parentFaceTangents(faceType, xiNew, nodeCoords)) * (
                self.faceSign[pairFace[k]][:, None]
            )

        distance = np.linalg.norm(points[pairPoint] - closestPoint, axis=1)
        return xi, normal, closestPoint, distance
