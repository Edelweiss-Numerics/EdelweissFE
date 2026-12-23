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
Geometry-only contact surface elements, attached to the existing nodes of a deformable body's boundary. They carry no
material, no volume, and no independent DOFs of their own -- they only expose the geometry of a piece of the body's
surface as a function of their nodes' ordinary displacement DOFs, which are shared with (and driven by) whatever real
element(s) also reference those nodes. Two kinds share one base, :class:`ContactSurfaceElementBase`:

* the flat *contact facets* (:class:`Tria3ContactFacet`, :class:`Line2ContactFacet`), which tile an element face,
  used by the node- and segment-based contact constraints;
* the *whole-face contact elements* (:class:`ContactElement`), which keep a whole element face with its mid-side
  nodes, and provide its shape functions' quadrature, mass matrix and dual basis.
"""

from abc import abstractmethod

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve

from edelweissfe.elements.base.baseelement import BaseElement
from edelweissfe.points.node import Node
from edelweissfe.utils.facetcontactgeometry import facetNormalAndMeasure
from edelweissfe.utils.isoparametricshapes import MIDSIDE_NODE_CORNERS
from edelweissfe.utils.parentfacegeometry import (
    PARENT_FACE_PARAMETRIC_COORDS,
    parentFaceAreaElement,
    parentFaceQuadratureRule,
    parentFaceShapeFunctions,
    parentFaceTangents,
)


class ContactSurfaceElementBase(BaseElement):
    """Base class of the geometry-only contact surface elements: a piece of a body's surface, with no material, no
    state and no kernels. Subclasses set ``_nNodes``, ``_domainSize`` and ``_ensightType`` (as class attributes, or in
    their constructor before calling this one's) and say whether they are a whole element face.
    """

    _nNodes = None
    _domainSize = None
    _ensightType = None

    def __init__(self, elementType: str, elNumber: int):
        self._elType = elementType
        self._elNumber = elNumber
        self._nDof = self._nNodes * self._domainSize
        self._fields = [["displacement"] for _ in range(self._nNodes)]
        self._dofIndicesPermutation = np.arange(self._nDof, dtype=int)
        self._hasMaterial = True  # dummy: this element carries no material, see setMaterial()
        self._nodes = []

    @property
    @abstractmethod
    def isWholeFace(self) -> bool:
        """Whether this element is a whole element face, with all of its nodes (:class:`ContactElement`), rather than
        a flat facet cut from one (:class:`ContactFacetElementBase`)."""

    @property
    def elNumber(self) -> int:
        return self._elNumber

    @property
    def elType(self) -> str:
        return self._elType

    @property
    def nNodes(self) -> int:
        return self._nNodes

    @property
    def nodes(self) -> list[Node]:
        return self._nodes

    @property
    def nDof(self) -> int:
        return self._nDof

    @property
    def fields(self) -> list[list[str]]:
        return self._fields

    @property
    def hasKernels(self) -> bool:
        # A contact surface element carries geometry, not a material; see BaseElement.hasKernels.
        return False

    @property
    def dofIndicesPermutation(self) -> np.ndarray:
        return self._dofIndicesPermutation

    @property
    def ensightType(self) -> str:
        return self._ensightType

    @property
    def visualizationNodes(self) -> list[Node]:
        return self._nodes

    @property
    def hasMaterial(self) -> bool:
        return self._hasMaterial

    def setNodes(self, nodes: list[Node]):
        if len(nodes) != self._nNodes:
            raise ValueError(f"{self._elType} requires {self._nNodes} nodes, got {len(nodes)}.")
        self._nodes = nodes
        self._referenceCoordinates = np.array([n.coordinates for n in self._nodes])

    def setProperties(self, elementProperties: np.ndarray):
        if len(elementProperties):
            raise ValueError(f"{self._elType} does not accept any element properties.")

    def initializeElement(self):
        self._referenceCoordinates = np.array([n.coordinates for n in self._nodes])

    def setMaterial(self, materialName: str, materialProperties: np.ndarray):
        raise ValueError(
            f"{self._elType} is a geometry-only contact surface element and cannot be assigned a material "
            "-- do not reference its element set in a *material/*section definition."
        )

    def setInitialCondition(self, stateType: str, values: np.ndarray):
        pass

    def computeDistributedLoad(
        self,
        loadType: str,
        P: np.ndarray,
        K: np.ndarray,
        faceID: int,
        load: np.ndarray,
        U: np.ndarray,
        time: float,
        dT: float,
    ):
        pass

    def computeKernels(self, K: np.ndarray, P: np.ndarray, U: np.ndarray, dU: np.ndarray, time: float, dT: float):
        pass

    def computeKernelsExplicit(self, P: np.ndarray, U: np.ndarray, dU: np.ndarray, time: float, dT: float):
        pass

    def computeLumpedInertia(self, M: np.ndarray):
        M[:] = 0.0

    def computeCriticalTimeStepForExplicitDynamics(self, Q: np.ndarray) -> float:
        return 1e99

    def computeInternalEnergy(self) -> float:
        return 0.0

    def computeBodyForce(
        self, P: np.ndarray, K: np.ndarray, load: np.ndarray, U: np.ndarray, time: float, dTime: float
    ):
        pass

    def getStateVars(self) -> np.ndarray:
        """This element carries no state from one increment to the next.

        Returns
        -------
        np.ndarray
            An empty buffer.
        """

        return np.empty(0)

    def setStateVars(self, values: np.ndarray):
        """Nothing to restore: this element carries no state.

        Parameters
        ----------
        values
            The empty buffer :meth:`getStateVars` returned.
        """

    def acceptLastState(self):
        pass

    def resetToLastValidState(self):
        pass

    def getResultArray(self, result: str, quadraturePoint: int, getPersistentView: bool = True) -> np.ndarray:
        raise ValueError(f"{self._elType} does not provide a result named '{result}'.")

    def getCoordinatesAtCenter(self) -> np.ndarray:
        return np.mean(self._referenceCoordinates, axis=0)

    def getCoordinatesAtQuadraturePoints(self) -> np.ndarray:
        return self.getCoordinatesAtCenter()[np.newaxis, :]

    def getNumberOfQuadraturePoints(self) -> int:
        return 1


class ContactFacetElementBase(ContactSurfaceElementBase):
    """Base class for flat contact facet elements. Subclasses only need to set the class
    attributes ``_nNodes``, ``_domainSize`` and ``_ensightType``.
    """

    #: Neutral default, so the property is well-defined before initializeElement() runs.
    _weightTransform = None

    #: The parent element face this facet tiles, stamped by the surface element generator; see
    #: setParentFace. None until stamped, which is what the integrated contact formulation checks.
    _parentFaceType = None
    _parentElement = None
    _parentFaceNodes = None
    _vertexParametricCoords = None

    @property
    def isWholeFace(self) -> bool:
        return False

    def initializeElement(self):
        super().initializeElement()
        self._weightTransform = None

        # Default per-node tributary area shares: an equal split of the facet's measure (the surface
        # element generator may override these).
        _, measure = facetNormalAndMeasure(self._referenceCoordinates)
        self._nodalAreaShares = np.full(self._nNodes, measure / self._nNodes)

    @property
    def nodalAreaShares(self) -> np.ndarray:
        """Per-node tributary area shares of this facet (aligned with ``nodes``); summing them
        over all facets of a surface yields each node's consistent tributary area for a uniform
        pressure."""

        return self._nodalAreaShares

    def setNodalAreaShares(self, shares: np.ndarray):
        self._nodalAreaShares = np.asarray(shares, dtype=float)

    def setParentFace(
        self, faceType: str, parentElement: BaseElement, parentFaceNodes: list, vertexParametricCoords: np.ndarray
    ):
        """Record the element face this facet was cut from.

        This is what an integrated (Gauss-point-to-segment) contact formulation needs and a
        node-based one does not: it lets a quadrature point on this facet be located in the *parent
        face's* parametric space and the pressure there be distributed with the parent face's own --
        for a serendipity face, partly negative -- shape functions. See
        :mod:`~edelweissfe.utils.parentfacegeometry`.

        Parameters
        ----------
        faceType
            The parent face's canonical type, a key of
            :data:`~edelweissfe.utils.parentfacegeometry.PARENT_FACE_PARAMETRIC_COORDS`.
        parentElement
            The element the face belongs to, whose section says how thick the body is in a plane model.
        parentFaceNodes
            The parent face's nodes, in that canonical ordering. A superset of this facet's own
            nodes.
        vertexParametricCoords
            The parametric coordinates of *this facet's* nodes in the parent face, shape
            ``(nNodes, domainSize - 1)`` and aligned with ``nodes``.
        """

        self._parentFaceType = faceType
        self._parentElement = parentElement
        self._parentFaceNodes = list(parentFaceNodes)
        self._vertexParametricCoords = np.asarray(vertexParametricCoords, dtype=float)

    @property
    def parentFaceType(self) -> str | None:
        """The parent face's canonical type, or None if this facet was never stamped."""

        return self._parentFaceType

    @property
    def parentElement(self) -> BaseElement | None:
        """The element whose face this facet tiles, or None if this facet was never stamped."""

        return self._parentElement

    @property
    def parentFaceNodes(self) -> list | None:
        """The parent face's nodes in canonical order, or None if this facet was never stamped."""

        return self._parentFaceNodes

    @property
    def vertexParametricCoords(self) -> np.ndarray | None:
        """This facet's own nodes' parametric coordinates in the parent face, aligned with
        ``nodes``; a quadrature point at barycentric ``b`` sits at ``b @ vertexParametricCoords``.
        None if this facet was never stamped."""

        return self._vertexParametricCoords

    @property
    def weightTransform(self) -> np.ndarray | None:
        """The linear map applied to this facet's contact-point interpolation weights before they
        distribute a slave force to this facet's nodes, or ``None`` for the plain (barycentric)
        distribution.

        ``None`` -- not an identity matrix -- is the neutral value, so the overwhelmingly common
        case costs a comparison rather than a matrix product per slave and per increment. The map
        is column-stochastic (its columns sum to one), so the transformed weights remain a
        partition of unity and the transferred force is unchanged in magnitude; only its
        distribution among the facet's nodes changes. See the surface element generator's
        ``nodalWeights`` option for the one map currently in use."""

        return self._weightTransform

    def setWeightTransform(self, transform: np.ndarray | None):
        """Install (or clear, with ``None``) this facet's weight transform.

        Parameters
        ----------
        transform
            A column-stochastic ``(nNodes, nNodes)`` map, or ``None`` for the plain barycentric
            distribution.
        """

        if transform is None:
            self._weightTransform = None
            return

        transform = np.asarray(transform, dtype=float)
        if transform.shape != (self._nNodes, self._nNodes):
            raise ValueError(
                f"{self._elType}: a weight transform must be ({self._nNodes}, {self._nNodes}), "
                f"got {transform.shape}."
            )
        if not np.allclose(transform.sum(axis=0), 1.0):
            raise ValueError(
                f"{self._elType}: a weight transform must be column-stochastic (columns summing "
                "to one), otherwise it would not preserve the transferred force."
            )
        self._weightTransform = transform

    def getResultArray(self, result: str, quadraturePoint: int, getPersistentView: bool = True) -> np.ndarray:
        """Only reference-configuration diagnostics are available here (this element never
        updates any state from the current solution) -- the contact constraint itself computes
        current-configuration normals/positions directly from the live solution vector."""

        normal, measure = facetNormalAndMeasure(self._referenceCoordinates)
        if result == "normal":
            return normal
        if result in ("area", "length"):
            return np.array([measure])
        raise ValueError(f"{self._elType} does not provide a result named '{result}'.")


class Tria3ContactFacet(ContactFacetElementBase):
    """A flat, 3-node triangular contact facet (3D)."""

    _nNodes = 3
    _domainSize = 3
    _ensightType = "tria3"


class Line2ContactFacet(ContactFacetElementBase):
    """A flat, 2-node linear contact facet (2D)."""

    _nNodes = 2
    _domainSize = 2
    _ensightType = "bar2"


#: The shape (the Ensight name, see :mod:`~edelweissfe.utils.isoparametricshapes`) of each whole-face contact element
#: type. The shape is the element's parent face: its node order, its shape functions and its parametric coordinates.
SHAPE_OF_CONTACT_ELEMENT = {
    "CONLINE2": "bar2",
    "CONLINE3": "bar3",
    "CONQUAD4": "quad4",
    "CONQUAD8": "quad8",
    "CONQUAD9": "quad9",
    "CONTRI3": "tria3",
    "CONTRI6": "tria6",
}


class ContactElement(ContactSurfaceElementBase):
    """A whole element face of a contact surface, with all of its nodes (``CONLINE2``, ``CONLINE3`` in 2D;
    ``CONQUAD4``, ``CONQUAD8``, ``CONQUAD9``, ``CONTRI3``, ``CONTRI6`` in 3D).

    Unlike the flat facets it keeps the face's mid-side nodes, and hence its curvature. Its shape is its
    :attr:`ensightType`, whose shape functions are those of :mod:`~edelweissfe.utils.isoparametricshapes`, reached
    through :func:`~edelweissfe.utils.parentfacegeometry.parentFaceShapeFunctions`. The element adds what a constraint
    needs to integrate over the face: a quadrature rule, the mass matrix of its (transformed) shape functions, and the
    dual basis biorthogonal to them.

    Parameters
    ----------
    elementType
        One of the keys of :data:`SHAPE_OF_CONTACT_ELEMENT`, in any case.
    elNumber
        The element number.
    """

    def __init__(self, elementType: str, elNumber: int):
        shape = SHAPE_OF_CONTACT_ELEMENT.get(elementType.upper())
        if shape is None:
            raise ValueError(
                f"'{elementType}' is not a whole-face contact element type; available: "
                f"{', '.join(SHAPE_OF_CONTACT_ELEMENT)}."
            )
        parametricCoords = PARENT_FACE_PARAMETRIC_COORDS[shape]
        self._ensightType = shape
        self._nNodes = len(parametricCoords)
        self._domainSize = parametricCoords.shape[1] + 1
        super().__init__(elementType, elNumber)

    @property
    def isWholeFace(self) -> bool:
        return True

    def getQuadraturePoints(self) -> tuple[np.ndarray, np.ndarray]:
        """The quadrature rule of the face
        (:func:`~edelweissfe.utils.parentfacegeometry.parentFaceQuadratureRule`), exact for the products
        :math:`N_a N_b` of its shape functions of order :math:`p` on an affine face, i.e. to degree :math:`2p`: Gauss
        with :math:`p + 1` points per direction on the lines and quadrilaterals, the 3-point (linear) or the 6-point
        (quadratic) rule on the triangles.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            The parametric points, shape ``(nPoints, nLocalDim)``, and their weights.
        """

        # The order of the shape functions is the number of distinct node coordinates along a parametric direction,
        # less one.
        order = len(np.unique(PARENT_FACE_PARAMETRIC_COORDS[self._ensightType][:, 0])) - 1
        return parentFaceQuadratureRule(self._ensightType, 2 * order)

    def getCoordinatesAtQuadraturePoints(self) -> np.ndarray:
        points, _ = self.getQuadraturePoints()
        return parentFaceShapeFunctions(self._ensightType, points) @ self._referenceCoordinates

    def getNumberOfQuadraturePoints(self) -> int:
        return len(self.getQuadraturePoints()[1])

    def getBasisTransformation(self) -> np.ndarray:
        """The basis transformation :math:`\\mathbf{T}_e` of the second-order faces, :math:`\\tilde{N} = \\mathbf{T}_e
        N`, on which the dual basis is built.

        The contributions of the mid-side nodes are shifted to their adjacent corner nodes,

        .. math::

            \\tilde{N}_\\mathrm{corner} = N_\\mathrm{corner} + \\alpha \\sum N_\\mathrm{adjacent\\ mid}, \\qquad
            \\tilde{N}_\\mathrm{mid} = (1 - 2 \\alpha) N_\\mathrm{mid},

        which keeps the partition of unity and makes the integrals of the corner functions positive, as the dual basis
        requires (Popp, Wohlmuth, Gee & Wall 2012, Section 4.4.1, Eq. 4.5). Without it the corner integrals are
        :math:`-A/12` (``CONQUAD8``) and 0 (``CONTRI6``). ``CONLINE3`` has positive integrals already; the
        transformation makes its corner functions pointwise non-negative, which matters where a face is covered only in
        part.

        :math:`\\alpha = 1/3`, the value Farah 2018, Section 6.2.3.2, uses for the analogous transformation of tet10
        elements (with :math:`\\alpha < 1/2`); Popp et al. 2012 suggest 1/5 and give the conditions :math:`\\alpha > 0`
        (tri6) and :math:`\\alpha > 1/8` (quad8) for undistorted elements, which both values satisfy. Its use for
        contact surfaces is this implementation's choice; 1/3 is taken because the minimum of the transformed quad8
        corner function over the element is :math:`-1/324` at :math:`\\alpha = 1/3`, against :math:`-0.0706` at
        :math:`\\alpha = 1/5`, which matters for partially covered faces.

        ``CONQUAD9`` and the linear types get the identity: the quad9 shape functions satisfy the positivity condition
        already (Popp et al. 2012).

        Returns
        -------
        numpy.ndarray
            :math:`\\mathbf{T}_e`, shape ``(nNodes, nNodes)``; its columns sum to one.
        """

        T_e = np.eye(self._nNodes)
        cornersOfMidsideNodes = MIDSIDE_NODE_CORNERS.get(self._ensightType)
        if cornersOfMidsideNodes is None:
            return T_e

        alpha = 1.0 / 3.0
        nCorners = self._nNodes - len(cornersOfMidsideNodes)
        for k, (c1, c2) in enumerate(cornersOfMidsideNodes):
            mid = nCorners + k
            T_e[mid, mid] = 1.0 - 2.0 * alpha
            T_e[c1, mid] = alpha
            T_e[c2, mid] = alpha
        return T_e

    def computeLocalMassMatrices(self, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The mass matrix of the transformed shape functions, :math:`M_{e,ab} = \\int \\tilde{N}_a \\tilde{N}_b \\,
        d\\Gamma`, the diagonal :math:`D_{e,aa} = \\int \\tilde{N}_a \\, d\\Gamma`, and the coefficients
        :math:`\\mathbf{A}_e = \\mathbf{D}_e \\mathbf{M}_e^{-1} \\mathbf{T}_e` of the dual shape functions
        :math:`\\Phi = \\mathbf{A}_e N` over the whole face (:meth:`getQuadraturePoints`). They are biorthogonal to the
        transformed basis, :math:`\\int \\Phi_a \\tilde{N}_b \\, d\\Gamma = \\delta_{ab} \\int \\tilde{N}_a \\,
        d\\Gamma` (Wohlmuth 2000; Popp, Wohlmuth, Gee & Wall 2012, Section 4), and reproduce a constant,
        :math:`\\sum_a \\Phi_a = 1` on the face.

        Parameters
        ----------
        coords
            The node coordinates of the face, shape ``(nNodes, nDim)``.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
            :math:`\\mathbf{M}_e`, :math:`\\mathbf{D}_e` and :math:`\\mathbf{A}_e`, each of shape ``(nNodes, nNodes)``.

        Raises
        ------
        ValueError
            If :math:`\\mathbf{M}_e` is not positive definite, as for a face degenerated to zero area: a dual basis
            does not exist then, and no other matrix in its place would be biorthogonal.
        """

        T_e = self.getBasisTransformation()
        points, weights = self.getQuadraturePoints()
        N_t = parentFaceShapeFunctions(self._ensightType, points) @ T_e.T
        dGamma = weights * parentFaceAreaElement(parentFaceTangents(self._ensightType, points, coords))

        M_e = N_t.T @ (dGamma[:, None] * N_t)
        D_e = np.diag(dGamma @ N_t)
        try:
            factor = cho_factor(M_e)
        except LinAlgError as error:
            raise ValueError(
                f"{self._elType} {self._elNumber}: the mass matrix of the face is not positive definite (a "
                "degenerate face?), so it has no dual basis."
            ) from error
        A_e = D_e @ cho_solve(factor, T_e)
        return M_e, D_e, A_e


def checkFacetsOnly(surfaceElements: list, setName: str, constraintName: str):
    """Refuse a contact surface of whole element faces (:class:`ContactElement`, ``facets=wholeFace``) for a
    constraint that works on flat facets.

    Parameters
    ----------
    surfaceElements
        The contact surface elements.
    setName
        The name of their element set, for the error message.
    constraintName
        The name of the constraint, for the error message.
    """

    wholeFaces = [element.elNumber for element in surfaceElements if element.isWholeFace]
    if wholeFaces:
        raise ValueError(
            f"Constraint '{constraintName}': surface '{setName}' holds whole element faces (element {wholeFaces[0]} "
            f"and {len(wholeFaces) - 1} more, facets=wholeFace), but this constraint works on flat contact facets; "
            "generate the surface with facets=triangulated."
        )
