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
The contact points of an integrated (Gauss-point-to-segment) contact formulation: quadrature points
on the curved parent faces of a slave surface.

Shared by every constraint that integrates contact over a slave surface, whatever the master side
is -- a deformable surface or a rigid body. See
:mod:`~edelweissfe.constraints.surfacetodeformablesurfacepenalty` for why the pressure must be
distributed with the *parent* face's shape functions.
"""

import numpy as np
from scipy.sparse import csr_matrix

from edelweissfe.constraints.base.contactpoints import ContactPoints, outOfPlaneExtentAt
from edelweissfe.generators.surfaceelementgenerator import (
    asFacets,
    assignParentElements,
    isWholeFaceElement,
)
from edelweissfe.models.femodel import FEModel
from edelweissfe.models.modelchange import ModelChange
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.utils.facetcontactgeometry import (
    facetNormalAndMeasure,
    facetQuadraturePointPatches,
    parentFaceQuadraturePointPatches,
)
from edelweissfe.utils.meshtools import currentNodeCoordinates
from edelweissfe.utils.parentfacegeometry import (
    PARENT_FACE_LOCAL_DIMENSION,
    PARENT_FACE_OF_CONTACT_ELEMENT,
    facetQuadratureRule,
    parentFaceAreaElement,
    parentFaceGaussRule,
    parentFaceShapeFunctions,
    parentFaceShapeFunctionsAt,
    parentFaceTangents,
    parentFaceUnitNormals,
)


def checkFacetsCarryParentFaces(facets: list, side: str, setName: str, constraintName: str):
    """Reject contact facets that cannot be used with parent-face shape functions.

    Parameters
    ----------
    facets
        The contact facet elements.
    side
        'slave' or 'master', for the error message.
    setName
        The name of the facet element set, for the error message.
    constraintName
        The name of the constraint, for the error message.
    """

    unstamped = [facet.elNumber for facet in facets if facet.parentFaceType is None]
    if unstamped:
        raise ValueError(
            f"Constraint '{constraintName}': {side} facet {unstamped[0]} carries no parent face. "
            "The integrated contact formulation distributes the contact pressure with the "
            "parent element face's shape functions, so the facets must come from the "
            "surface element generator, which stamps them."
        )

    # Per-node weights cannot be applied here (the pressure is distributed with the parent face's
    # shape functions); accepting them would silently differ from the node-based constraint.
    weighted = [facet.elNumber for facet in facets if facet.weightTransform is not None]
    if weighted:
        raise ValueError(
            f"Constraint '{constraintName}': {side} surface '{setName}' was generated with "
            f"nodalWeights='serendipityOptimal' (facet {weighted[0]} and "
            f"{len(weighted) - 1} more carry a weight transform), which this constraint "
            "cannot honour -- it distributes the contact pressure with the parent face's "
            "shape functions, not with per-node weights, and needs no corner reweighting "
            "to begin with. Generate these facets with the default "
            "nodalWeights='facetConsistent'."
        )


def surfaceFaceType(element) -> str:
    """The parent face type of a surface element: the face a facet was cut from, or the whole face."""

    if isWholeFaceElement(element):
        return PARENT_FACE_OF_CONTACT_ELEMENT[element.elType]
    return element.parentFaceType


def surfaceFaceNodes(element) -> list:
    """The parent face nodes of a surface element, in the canonical order of its face type."""

    if isWholeFaceElement(element):
        return list(element.nodes)
    return list(element.parentFaceNodes)


def surfaceKind(elements: list, side: str, setName: str, constraintName: str) -> str:
    """How a contact surface is discretized: ``'triangulated'`` (flat facets cut from the element
    faces, ``facets=triangulated``) or ``'wholeFace'`` (the element faces themselves,
    ``facets=wholeFace``). A surface mixing the two is rejected; facets are checked for their parent
    faces.

    Parameters
    ----------
    elements
        The surface elements.
    side
        'slave' or 'master', for the error message.
    setName
        The name of the element set, for the error message.
    constraintName
        The name of the constraint, for the error message.
    """

    wholeFace = [isWholeFaceElement(element) for element in elements]
    if all(wholeFace) and elements:
        return "wholeFace"
    if any(wholeFace):
        raise ValueError(
            f"Constraint '{constraintName}': {side} surface '{setName}' mixes whole element faces and "
            "facets; generate it with either facets=triangulated or facets=wholeFace."
        )
    checkFacetsCarryParentFaces(elements, side, setName, constraintName)
    return "triangulated"


def groupFacetsByParentFace(facets: list) -> dict[tuple, list]:
    """The surface elements grouped by their parent element face, in first-encounter order. A whole
    face is its own group.

    Parameters
    ----------
    facets
        Contact facet elements carrying a parent face, or whole-face contact elements.

    Returns
    -------
    dict[tuple, list]
        Per parent face, keyed by its nodes in canonical order, the elements belonging to it.
    """

    groups = {}
    for facet in facets:
        groups.setdefault(tuple(surfaceFaceNodes(facet)), []).append(facet)
    return groups


def numberOfParentFaces(elements: list) -> int:
    """The number of element faces a contact surface consists of: a whole face counts once, the flat
    facets cut from one face count together once, and a facet without a parent face counts on its own.
    The characteristic size of ``slipTolerance``
    (:func:`~edelweissfe.utils.contactfriction.characteristicFacetSize`) is taken over this count, so
    that it does not depend on how a face is cut into facets internally (2 triangles per 4-node face,
    6 per 8-node face).

    Parameters
    ----------
    elements
        Contact facet elements, with or without a parent face, or whole-face contact elements.
    """

    faces = set()
    for element in elements:
        if isWholeFaceElement(element):
            faces.add(frozenset(element.nodes))
        elif getattr(element, "parentFaceNodes", None) is not None:
            faces.add(frozenset(element.parentFaceNodes))
        else:
            faces.add(element)
    return len(faces)


def parametricMeasure(vertexParametricCoords) -> float:
    """The area (a triangle facet) or length (a line facet) of a facet in the parametric space of its
    parent face, from the parametric coordinates of its vertices."""

    Xi = np.asarray(vertexParametricCoords, dtype=float)
    if Xi.shape[1] == 2:
        e1, e2 = Xi[1] - Xi[0], Xi[2] - Xi[0]
        return 0.5 * abs(e1[0] * e2[1] - e1[1] * e2[0])
    return abs(Xi[1, 0] - Xi[0, 0])


def checkFacetsTileParentFace(faceFacets: list, setName: str, constraintName: str):
    """Reject a parent face that the facets of a surface cover only in part, for an integration over
    whole faces. The check is made in the face's parametric domain, where the facets' parametric
    areas (lengths) sum to that of the domain exactly, however the face is curved.

    Parameters
    ----------
    faceFacets
        The facets of one parent face.
    setName
        The name of the facet element set, for the error message.
    constraintName
        The name of the constraint, for the error message.
    """

    face = faceFacets[0]
    localDimension = PARENT_FACE_LOCAL_DIMENSION[face.parentFaceType]
    covered = 0.0
    for facet in faceFacets:
        covered += parametricMeasure(facet.vertexParametricCoords)
    domain = 2.0**localDimension
    if abs(covered - domain) > 1e-10 * domain:
        raise ValueError(
            f"Constraint '{constraintName}': the facets of surface '{setName}' cover only "
            f"{covered / domain:.1%} of the parent face of facet {face.elNumber}; integration=wholeFace "
            "integrates over whole element faces."
        )


#: The ways of integrating over the slave surface, see :class:`ContactPointsOnSlaveSurface`.
INTEGRATIONS = ("triangles", "wholeFace")


def assignedParentElements(elements: list, model: FEModel) -> list:
    """The elements, each with its solid element recorded where it had none (see
    :func:`~edelweissfe.generators.surfaceelementgenerator.assignParentElements`)."""

    assignParentElements(elements, model)
    return elements


class ContactPointsOnSlaveSurface(ContactPoints):
    """The quadrature points of a slave surface, used as contact points.

    The surface may be given as flat facets (``facets=triangulated`` of the surface element generator, stamped with
    their parent faces) or as whole element faces (``CON*`` contact elements, from ``facets=wholeFace`` or a mesh
    generator); how it is integrated is chosen by ``integration``, whatever it was given as:

    * ``integration='triangles'`` (the default): each flat slave facet is an *integration cell*, a sub-cell of its
      parent face's parametric domain, and carries an ``nQuadraturePoints``-point rule. A point at facet-barycentric
      coordinates :math:`b` sits at parent-face parametric coordinates :math:`\\xi = b \\cdot \\Xi` (with
      :math:`\\Xi` the facet vertices' own parametric coordinates in the parent face, stamped by the surface element
      generator) and carries the weight :math:`L_q = A_{\\Xi} \\, w_q \\, |X_{,\\xi} \\times X_{,\\eta}|(\\xi_q)`
      (3D) or :math:`L_{\\Xi} \\, w_q \\, |X_{,\\xi}|(\\xi_q)` (2D), with :math:`A_{\\Xi}` (:math:`L_{\\Xi}`) the
      facet's area (length) in the parametric space and the parent face's own surface Jacobian in the reference
      configuration -- a composite rule over the parent face, exact for the face's geometry however it is curved or
      distorted, up to the order of the facet rule. On an affine face (straight edges, midside nodes in the middle)
      it is the facet's own measure times :math:`w_q`. Whole element faces are cut into the facets the surface
      element generator would cut from them
      (:func:`~edelweissfe.generators.surfaceelementgenerator.facetsOfWholeFace`).
    * ``integration='wholeFace'``: each element face is a cell (the facets of a triangulated surface grouped by their
      parent face, which they must cover) and carries the native Gauss-Legendre rule of ``gaussPointsPerDirection``
      points per direction, with the weight :math:`L_q = w_q \\, |X_{,\\xi} \\times X_{,\\eta}|(\\xi_q)` (3D) or
      :math:`w_q |X_{,\\xi}|(\\xi_q)` (2D) -- Gauss points defined on the slave segments, as in Wriggers 2006,
      Section 9.5.3, p. 257 and Fig. 9.14.

    Either way, a point's position follows the *curved* parent surface, :math:`x_q = N^s(\\xi_q) \\cdot x^s`. The
    area it stands for is :math:`L_q` times the out-of-plane extent of the body at its origin
    (:func:`~edelweissfe.constraints.base.contactpoints.outOfPlaneExtentAt`), measured from the model when the points
    are made: times the thickness of the section of its face's element in a plane model, :math:`2 \\pi r_q L_q`, the
    area of its ring, in an axisymmetric model.

    The contact points are numbered by cell and, within a cell, by quadrature point. The faces of the slave surface
    must be of one type (one number of parent face nodes), so that the located points are evaluated as one array. A
    located point takes the nodes of its parent face into the block of the constraint, its own copy of them: its
    interpolation vector is :math:`N^s(\\xi_q)` over them, and it moves with their total displacement, from its
    origin in the reference configuration, :math:`N^s(\\xi_q) \\cdot X^s`.

    Parameters
    ----------
    slaveSurface
        The element set of the slave surface: contact facets, or whole-face contact elements.
    nQuadraturePoints
        The number of quadrature points per slave facet, for ``integration='triangles'``.
    model
        The model, whose elements the areas are measured as.
    constraintName
        The name of the owning constraint, for error messages.
    integration
        One of :data:`INTEGRATIONS`.
    gaussPointsPerDirection
        The number of Gauss points per parametric direction, for ``integration='wholeFace'``.

    Attributes
    ----------
    facets : list
        The slave surface elements integrated over: facets for ``integration='triangles'`` (those given, or those cut
        from whole faces), the given elements for ``integration='wholeFace'``.
    integration : str
        One of :data:`INTEGRATIONS`.
    nCells : int
        The number of integration cells.
    pointsPerCell : int
        The number of quadrature points per cell.
    cellKeys : list[tuple]
        Per cell, the nodes identifying it across a retiling: the facet's nodes, or the face's.
    cellFaceTypes : list[str]
        Per cell, its parent face type.
    parentNodes : list[list]
        Per cell, the nodes of its parent element face.
    parentReferenceCoordinates : list[numpy.ndarray]
        Per cell, the reference coordinates of its parent face nodes.
    parametricCoordinates : list[numpy.ndarray]
        Per cell, the parent-face parametric coordinates of its quadrature points.
    shapeFunctions : list[numpy.ndarray]
        Per cell, the parent-face shape functions at each of its quadrature points, of shape
        (pointsPerCell, nParentNodes). Constant, since the parametric locations are fixed.
    integrationWeights : list[numpy.ndarray]
        Per cell, the integration weight :math:`L_q` of each of its quadrature points in the reference configuration
        (consistent with the small-deformation setting, as the node-based constraint's tributary areas are), in the
        model's own space: a length in 2D.
    facetMeasure : float
        The summed reference measure of the slave surface, in the model's own space.
    pointFacet : numpy.ndarray
        The cell index of each contact point (also :attr:`pointCell`).
    pointQuadraturePoint : numpy.ndarray
        The quadrature point index of each contact point within its cell.
    areas : numpy.ndarray
        The area each contact point stands for: its integration weight (:attr:`integrationWeights`) times the
        out-of-plane extent of the body at its origin.
    """

    def __init__(
        self,
        slaveSurface: ElementSet,
        nQuadraturePoints: int,
        model: FEModel,
        constraintName: str,
        integration: str = "triangles",
        gaussPointsPerDirection: int = 3,
    ):
        self.setName = slaveSurface.name
        self._constraintName = constraintName
        self.nQuadraturePoints = nQuadraturePoints
        elements = list(slaveSurface)
        surfaceKind(elements, "slave", self.setName, constraintName)
        if integration not in INTEGRATIONS:
            raise ValueError(
                f"Constraint '{constraintName}': unknown integration '{integration}'; choose one of {INTEGRATIONS}."
            )
        if not 1 <= gaussPointsPerDirection <= 4:
            raise ValueError(
                f"Constraint '{constraintName}': gaussPointsPerDirection must be 1 to 4, got {gaussPointsPerDirection}."
            )
        self.integration = integration
        self.gaussPointsPerDirection = gaussPointsPerDirection
        # Integrated over triangles, a whole-face surface is cut into the facets the surface element generator would
        # cut from the same faces; integrated over whole faces, the given elements are grouped by face.
        self.facets = asFacets(elements, self.setName, model) if integration == "triangles" else elements

        for element in self.facets:
            if surfaceFaceType(element) not in PARENT_FACE_LOCAL_DIMENSION:
                raise ValueError(
                    f"Constraint '{constraintName}': the integrated contact needs the surface Jacobian of parent face "
                    f"type '{surfaceFaceType(element)}' (slave element {element.elNumber}), which is not available."
                )

        self.cellKeys = []
        self.cellFaceTypes = []
        self.parentNodes = []
        self.parentReferenceCoordinates = []
        self.parametricCoordinates = []
        self.shapeFunctions = []
        self.integrationWeights = []
        cellElements = []
        pointNormals = []

        if integration == "triangles":
            self.pointsPerCell = nQuadraturePoints
            for facet in self.facets:
                barycentric, weights = facetQuadratureRule(facet.nNodes, nQuadraturePoints)
                parametric = barycentric @ facet.vertexParametricCoords
                normal, _ = facetNormalAndMeasure(np.array([n.coordinates for n in facet.nodes]))
                pointNormals.append(np.tile(normal, (len(weights), 1)))
                self._addCell(
                    tuple(facet.nodes),
                    facet,
                    parametric,
                    np.array([parentFaceShapeFunctions(facet.parentFaceType, xi) for xi in parametric]),
                    self._facetCellWeights(facet, parametric, weights),
                )
                cellElements.append(facet)
        else:
            self.pointsPerCell = 0
            for faceElements in groupFacetsByParentFace(self.facets).values():
                face = faceElements[0]
                if not isWholeFaceElement(face):
                    checkFacetsTileParentFace(faceElements, self.setName, constraintName)
                faceType = surfaceFaceType(face)
                parametric, gaussWeights = parentFaceGaussRule(faceType, gaussPointsPerDirection)
                referenceCoordinates = np.array([n.coordinates for n in surfaceFaceNodes(face)])
                tangents = parentFaceTangents(faceType, parametric, referenceCoordinates)
                pointNormals.append(self._outwardNormalsOfFace(face, parametric, tangents))
                self._addCell(
                    tuple(surfaceFaceNodes(face)),
                    face,
                    parametric,
                    parentFaceShapeFunctionsAt(faceType, parametric),
                    gaussWeights * parentFaceAreaElement(tangents),
                )
                cellElements.append(face)
                self.pointsPerCell = len(gaussWeights)

        self.facetMeasure = float(sum(np.sum(w) for w in self.integrationWeights))
        self.nCells = len(self.cellKeys)
        self.pointFacet = np.repeat(np.arange(self.nCells), self.pointsPerCell)
        self.pointQuadraturePoint = np.tile(np.arange(self.pointsPerCell), self.nCells)
        self.nPoints = len(self.pointFacet)

        self._surfaceNodes = list(dict.fromkeys(node for element in elements for node in element.nodes))

        nodeCounts = {len(nodes) for nodes in self.parentNodes}
        if len(nodeCounts) > 1:
            raise ValueError(
                f"Constraint '{constraintName}': the slave surface '{self.setName}' mixes parent faces with "
                f"{sorted(nodeCounts)} nodes; a single element type is required, since the contact points of a "
                "slave surface are evaluated as one array."
            )
        self.nDim = self.parentReferenceCoordinates[0].shape[1] if self.nCells else 0
        self.nParentNodes = nodeCounts.pop() if nodeCounts else 0
        self._pointNormals = np.concatenate(pointNormals) if pointNormals else np.zeros((0, self.nDim))

        solidOfCell = (
            [element.parentElement for element in assignedParentElements(cellElements, model)]
            if model.domainSize == 2
            else [None] * self.nCells
        )
        self.areas = (np.concatenate(self.integrationWeights) if self.nPoints else np.zeros(0)) * outOfPlaneExtentAt(
            self.referenceCoordinates(), [solidOfCell[c] for c in self.pointFacet], model
        )
        self.axisymmetric = model.axisymmetric

        self.locatePoints(np.zeros(0, dtype=int))

    @property
    def pointCell(self) -> np.ndarray:
        """The cell index of each contact point, :attr:`pointFacet`.

        Returns
        -------
        numpy.ndarray
            The indices.
        """

        return self.pointFacet

    @staticmethod
    def _facetCellWeights(facet, parametric: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """The weights of a facet's points as a sub-cell of its parent face: the rule's weights times the facet's
        measure in the parent face's parametric space times the parent face's surface Jacobian at each point, in the
        reference configuration."""

        referenceCoordinates = np.array([n.coordinates for n in facet.parentFaceNodes])
        tangents = parentFaceTangents(facet.parentFaceType, parametric, referenceCoordinates)
        return parametricMeasure(facet.vertexParametricCoords) * weights * parentFaceAreaElement(tangents)

    @staticmethod
    def _outwardNormalsOfFace(face, parametric: np.ndarray, tangents: np.ndarray) -> np.ndarray:
        """The outward unit normals of an element face at its quadrature points, in the reference configuration: a
        whole face is in the outward winding of its element, a face given by its facets is turned to the normal of its
        first facet."""

        normals = parentFaceUnitNormals(tangents)
        if not isWholeFaceElement(face):
            facetNormal, _ = facetNormalAndMeasure(np.array([n.coordinates for n in face.nodes]))
            centroid = np.mean(np.asarray(face.vertexParametricCoords, dtype=float), axis=0)[None]
            referenceCoordinates = np.array([n.coordinates for n in face.parentFaceNodes])
            atCentroid = parentFaceUnitNormals(parentFaceTangents(face.parentFaceType, centroid, referenceCoordinates))
            if atCentroid[0] @ facetNormal < 0.0:
                normals = -normals
        return normals

    def _addCell(self, key: tuple, element, parametric: np.ndarray, shapeFunctions: np.ndarray, weights: np.ndarray):
        """Append one integration cell, whose parent face is that of ``element``."""

        self.cellKeys.append(key)
        self.cellFaceTypes.append(surfaceFaceType(element))
        self.parentNodes.append(surfaceFaceNodes(element))
        self.parentReferenceCoordinates.append(np.array([n.coordinates for n in surfaceFaceNodes(element)]))
        self.parametricCoordinates.append(parametric)
        self.shapeFunctions.append(shapeFunctions)
        self.integrationWeights.append(weights)

    @property
    def surfaceNodes(self) -> list:
        """The unique nodes of the slave surface elements, in the same first-encounter order the surface element
        generator uses for its '<prefix>_nodes' node set -- so a fromExpression field output over that set lines up
        with :meth:`nodalNormalForces`.

        Returns
        -------
        list
            The nodes.
        """

        return self._surfaceNodes

    def describe(self) -> str:
        """The number of points, slave cells and quadrature points per cell, for the journal.

        Returns
        -------
        str
            The description.
        """

        cells = "slave facets" if self.integration == "triangles" else "slave element faces"
        return f"{self.nPoints} points ({self.nCells} {cells} x {self.pointsPerCell} quadrature points)"

    def finiteElementNodes(self) -> set:
        """All parent face nodes of the slave surface.

        Returns
        -------
        set
            The nodes.
        """

        return {node for nodes in self.parentNodes for node in nodes}

    def nodalAreas(self) -> dict:
        """The area each node of the slave surface stands for, :math:`\\sum_q |N_i(\\xi_q)| A_q` over the contact
        points of its faces: the area of the slave node a contact point is interpolated from, for the viscous contact
        damping (:mod:`~edelweissfe.constraints.base.contactdamping`).

        Returns
        -------
        dict
            The area of each node.
        """

        areaOfNode = {}
        for p in range(self.nPoints):
            c, q = self.pointFacet[p], self.pointQuadraturePoint[p]
            for node, N in zip(self.parentNodes[c], self.shapeFunctions[c][q]):
                areaOfNode[node] = areaOfNode.get(node, 0.0) + abs(N) * self.areas[p]
        return areaOfNode

    def pointKeys(self) -> list:
        """What identifies each contact point across a new mesh: the nodes of its cell and its quadrature point.

        Returns
        -------
        list
            The keys, one per point.
        """

        return [(self.cellKeys[c], q) for c, q in zip(self.pointFacet, self.pointQuadraturePoint)]

    def historyPatches(self) -> list:
        """The cells of these points as patches from which a state at the points is interpolated onto the points of a
        new mesh (:func:`~edelweissfe.utils.contactfriction.historyInterpolation`), keyed by :meth:`pointKeys`.

        Returns
        -------
        list
            The patches.
        """

        if self.integration == "triangles":
            return facetQuadraturePointPatches(
                self.facets, self.nQuadraturePoints, lambda facet, q: (tuple(facet.nodes), q)
            )
        return parentFaceQuadraturePointPatches(self, lambda c, q: (self.cellKeys[c], q))

    def currentPointCoordinates(self, model: FEModel) -> np.ndarray:
        """The current positions of all contact points, on the *curved* slave parent surface.

        Parameters
        ----------
        model
            The model tree, holding the displacement field.

        Returns
        -------
        numpy.ndarray
            The coordinates, of shape (nPoints, nDim).
        """

        nDim = model.domainSize
        coords = np.empty((self.nPoints, nDim))
        for c, nodes in enumerate(self.parentNodes):
            currentCoords = currentNodeCoordinates(nodes, model, self.parentReferenceCoordinates[c])
            first = c * self.pointsPerCell
            coords[first : first + self.pointsPerCell] = self.shapeFunctions[c] @ currentCoords
        return coords

    def nodalNormalForces(self, normalForces: np.ndarray) -> np.ndarray:
        """Distribute the normal forces of the contact points to the slave surface nodes.

        Positive means repelled; **negative means pulled**, which is exactly the tensile corner load
        a serendipity face requires and a node-based scheme cannot produce. Ordered like
        :attr:`surfaceNodes`. A parent-face node that is not itself a facet node -- possible only
        with ``triangulation=corner`` -- receives contact force but has no slot there, and is
        omitted.

        Parameters
        ----------
        normalForces
            The normal force of each contact point (negative in compression, zero if inactive).

        Returns
        -------
        numpy.ndarray
            The normal force at each slave surface node.
        """

        forceOfNode = dict.fromkeys(self._surfaceNodes, 0.0)
        for p in range(self.nPoints):
            if normalForces[p] == 0.0:
                continue
            c = self.pointFacet[p]
            for node, shapeFunction in zip(self.parentNodes[c], self.shapeFunctions[c][self.pointQuadraturePoint[p]]):
                if node in forceOfNode:
                    forceOfNode[node] += -normalForces[p] * shapeFunction
        return np.array([forceOfNode[node] for node in self._surfaceNodes])

    def isTouchedBy(self, model: FEModel, change: ModelChange) -> bool:
        """Whether a mesh change touched the source elements of the slave surface, so the contact
        points must be rebuilt from the regenerated facets.

        Parameters
        ----------
        model
            The model tree, holding the recipes of the generated contact facet sets.
        change
            The mesh change.

        Returns
        -------
        bool
            True if the slave surface must be rebuilt.
        """

        recipe = model.contactFacetRecipes.get(self.setName)
        return recipe is not None and change.touchesSurface(recipe[0])

    def regenerated(self, model: FEModel) -> "ContactPointsOnSlaveSurface":
        """The contact points of the regenerated slave surface, after a change of the mesh touched it.

        Parameters
        ----------
        model
            The model tree, holding the regenerated facet set.

        Returns
        -------
        ContactPointsOnSlaveSurface
            The new contact points.
        """

        return ContactPointsOnSlaveSurface(
            model.elementSets[self.setName],
            self.nQuadraturePoints,
            model,
            self._constraintName,
            self.integration,
            self.gaussPointsPerDirection,
        )

    def referenceCoordinates(self) -> np.ndarray:
        """:math:`N^s(\\xi_q) \\cdot X^s`, all points in the reference configuration, on the *curved* parent faces, in
        the order of the points (by cell, then by quadrature point).

        Returns
        -------
        numpy.ndarray
            The coordinates, of shape (nPoints, nDim).
        """

        return np.concatenate(
            [N @ X for N, X in zip(self.shapeFunctions, self.parentReferenceCoordinates)] + [np.zeros((0, self.nDim))]
        )

    def referenceNormals(self) -> np.ndarray:
        """The outward unit normal of the slave surface at each point in the reference configuration: of its flat
        facet with ``integration='triangles'``, constant over the facet (on a curved parent face, the normal of the
        chord, not of the parent face at the point); of the curved element face at the point with
        ``integration='wholeFace'``.

        Returns
        -------
        numpy.ndarray
            The normals, of shape (nPoints, nDim).
        """

        return self._pointNormals

    def locatePoints(self, points: np.ndarray) -> list:
        """Locate the given points: each takes the nodes of its parent face into the block, a copy of its own, and its
        shape functions and its origin, :math:`N^s(\\xi_q) \\cdot X^s` in the reference configuration, are gathered
        into arrays, once per update of the connectivity, so that an evaluation is a fixed handful of array operations
        rather than a loop over the points.

        Parameters
        ----------
        points
            The indices of the contact points to locate, ascending.

        Returns
        -------
        list
            The nodes of the parent faces of the points, point after point.
        """

        facets = self.pointFacet[points]
        self._shapeFunctionsOfLocated = np.array(
            [self.shapeFunctions[f][q] for f, q in zip(facets, self.pointQuadraturePoint[points])]
        ).reshape((len(points), self.nParentNodes))
        referenceCoordinatesOfLocated = np.array([self.parentReferenceCoordinates[f] for f in facets]).reshape(
            (len(points), self.nParentNodes, self.nDim)
        )
        self._originsOfLocated = np.einsum("ai,aij->aj", self._shapeFunctionsOfLocated, referenceCoordinatesOfLocated)
        return [node for f in facets for node in self.parentNodes[f]]

    def originsOfLocatedPoints(self) -> np.ndarray:
        """:math:`N^s(\\xi_q) \\cdot X^s`, the points in the reference configuration, on the *curved* parent face.

        Returns
        -------
        numpy.ndarray
            The coordinates, of shape (nLocated, nDim).
        """

        return self._originsOfLocated

    def displacementsOfLocatedPoints(self, U: np.ndarray, dU: np.ndarray) -> np.ndarray:
        """:math:`N^s(\\xi_q) \\cdot U^s`, from the total displacement of the parent face nodes.

        Parameters
        ----------
        U
            The total displacement of the slave part of the block; the points move with it.
        dU
            The increment of the slave part of the block; unused.

        Returns
        -------
        numpy.ndarray
            The displacements, of shape (nLocated, nDim).
        """

        return np.einsum(
            "ai,aij->aj",
            self._shapeFunctionsOfLocated,
            U.reshape((len(self._shapeFunctionsOfLocated), self.nParentNodes, self.nDim)),
        )

    def addForceResidual(self, P: np.ndarray, points: np.ndarray, forces: np.ndarray, directions: np.ndarray):
        """Add :math:`f\\, N^s \\otimes n` to the parent face nodes of each given point; see
        :meth:`ContactPoints.addForceResidual`.

        Parameters
        ----------
        P
            The slave part of the residual contribution; augmented.
        points
            The located points that carry a force.
        forces
            The forces of their springs.
        directions
            The unit directions of their springs.
        """

        Ns = self._shapeFunctionsOfLocated[points]
        w = (Ns[:, :, None] * directions[:, None, :]).reshape((len(points), -1))
        P.reshape((-1, self.nParentNodes * self.nDim))[points] += forces[:, None] * w

    def interpolationOfLocatedPoint(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The degrees of freedom of the parent face nodes of a located point, and its shape functions there.

        Parameters
        ----------
        k
            The index of the located point.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            The degrees of freedom and the interpolation vector.
        """

        nDof = self.nParentNodes * self.nDim
        return np.arange(k * nDof, (k + 1) * nDof), self._shapeFunctionsOfLocated[k]

    def interpolationMatrixOfLocatedPoints(self) -> csr_matrix:
        """The shape functions :math:`N^s(\\xi_q)` of the located points, each over its own copy of the nodes of its
        parent face; see :meth:`ContactPoints.interpolationMatrixOfLocatedPoints`.

        Returns
        -------
        scipy.sparse.csr_matrix
            The block diagonal matrix of the shape functions.
        """

        nLocated = len(self._shapeFunctionsOfLocated)
        return csr_matrix(
            (
                self._shapeFunctionsOfLocated.ravel(),
                np.arange(nLocated * self.nParentNodes),
                np.arange(0, nLocated * self.nParentNodes + 1, self.nParentNodes),
            ),
            shape=(nLocated, nLocated * self.nParentNodes),
        )

    def searchLayout(self) -> dict[str, np.ndarray]:
        """The slave cells and the quadrature rule identify the contact points in a checkpoint.

        Returns
        -------
        dict[str, numpy.ndarray]
            The element numbers of the slave facets (the element faces with ``integration='wholeFace'``), the number
            of quadrature points per facet, and the Gauss points per direction of an integration over whole faces.
        """

        layout = {
            "slaveFacets": np.array([facet.elNumber for facet in self.facets], dtype=np.int64),
            "nQuadraturePoints": np.array([self.nQuadraturePoints], dtype=np.int64),
        }
        if self.integration == "wholeFace":
            layout["gaussPointsPerDirection"] = np.array([self.gaussPointsPerDirection], dtype=np.int64)
        return layout
