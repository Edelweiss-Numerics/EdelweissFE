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
The contact points of a node-based contact formulation: the nodes of a slave surface, each standing for its tributary
area.
"""

import numpy as np
from scipy.sparse import csr_matrix, identity

from edelweissfe.constraints.base.contactpoints import ContactPoints, outOfPlaneExtentAt
from edelweissfe.generators.surfaceelementgenerator import (
    assignParentElements,
    axisymmetricNodalAreaShares,
)
from edelweissfe.models.femodel import FEModel
from edelweissfe.models.modelchange import ModelChange
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.utils.facetcontactgeometry import FacetedSurface, facetNormalAndMeasure
from edelweissfe.utils.meshtools import currentNodeCoordinates


def tributaryAreasOfSlaveNodes(slaveFacets: list, model: FEModel) -> tuple[list, np.ndarray]:
    """The unique nodes of slave contact facets and the area each stands for, in the reference configuration, as the
    elements integrate: the sum over its incident facets of its share :math:`s_{s,f}` of the measure of each facet
    (``nodalAreaShares``, set by the surface element generator) times the out-of-plane extent of the body at the node
    on that facet's element, :math:`A_s = \\sum_f b_f(\\boldsymbol{X}_s)\\, s_{s,f}`
    (:func:`~edelweissfe.constraints.base.contactpoints.outOfPlaneExtentAt`): a node between elements of two
    thicknesses stands for its share of the area of each. In an axisymmetric model a node stands for its consistent
    share of the rings its facets sweep, :math:`A_s = \\sum_f \\int_f N_s\\, 2 \\pi R \\, \\mathrm{d}s`
    (:func:`~edelweissfe.generators.surfaceelementgenerator.axisymmetricNodalAreaShares`), rather than for its
    circumference times its share of the length, :math:`2 \\pi R_s\\, s_{s,f}`, which differs from it by
    :math:`\\pi L (R_b - R_a) / 3` at the node :math:`a` of a linear facet of length :math:`L` and leaves a node on
    the axis without area.

    Parameters
    ----------
    slaveFacets
        The slave contact facet elements.
    model
        The model, with the sections of the elements the facets bound. A facet without its element gets the one
        that contains it (:func:`~edelweissfe.generators.surfaceelementgenerator.assignParentElements`).

    Returns
    -------
    tuple[list, numpy.ndarray]
        The nodes, in first-encounter order (the order of the generator's '<prefix>_nodes' node set), and their
        tributary areas. A node with a zero share (``nodalWeights=serendipityOptimal``) is kept, inert, so that the
        order is unaffected.
    """

    assignParentElements(slaveFacets, model)
    nodesOnFacets = [
        (facet, node, share) for facet in slaveFacets for node, share in zip(facet.nodes, facet.nodalAreaShares)
    ]
    extents = outOfPlaneExtentAt(
        np.array([node.coordinates for _, node, _ in nodesOnFacets]).reshape(len(nodesOnFacets), model.domainSize),
        [facet.parentElement for facet, _, _ in nodesOnFacets],
        model,
    )

    tributaryAreaOfSlaveNode = {}
    if model.axisymmetric:
        # The consistent ring areas int N_a 2 pi R ds of each facet rather than the nodal circumference times the
        # length share: exact for the ring a linear (or quadratic) edge sweeps, also with a node on the axis. The
        # extents above only refuse a node below the axis.
        for facet, ringShares in zip(slaveFacets, axisymmetricNodalAreaShares(slaveFacets)):
            for node, share in zip(facet.nodes, ringShares):
                tributaryAreaOfSlaveNode[node] = tributaryAreaOfSlaveNode.get(node, 0.0) + share
        return list(tributaryAreaOfSlaveNode.keys()), np.array(list(tributaryAreaOfSlaveNode.values()))

    for (_, node, share), extent in zip(nodesOnFacets, extents):
        tributaryAreaOfSlaveNode[node] = tributaryAreaOfSlaveNode.get(node, 0.0) + share * extent
    return list(tributaryAreaOfSlaveNode.keys()), np.array(list(tributaryAreaOfSlaveNode.values()))


class ContactPointsAtSlaveNodes(ContactPoints):
    """The nodes of a slave surface, used as contact points.

    A node is its own contact point: its interpolation vector is :math:`c = [1]`, it sits at
    :math:`\\boldsymbol{X} + \\boldsymbol{U}` (its origin :math:`\\boldsymbol{X}`, its total displacement
    :math:`\\boldsymbol{U}`), and it stands for its tributary area (:func:`tributaryAreasOfSlaveNodes`), measured
    from the model when the nodes are taken: times the thickness in a plane model, the area of its share of the rings
    in an axisymmetric model. A located node takes itself into the block of the constraint, once.

    Parameters
    ----------
    slaveSurface
        The element set of contact facet elements forming the slave surface.
    model
        The model, whose elements the areas are measured as.
    constraintName
        The name of the owning constraint, for error messages.
    """

    def __init__(self, slaveSurface: ElementSet, model: FEModel, constraintName: str):
        self.setName = slaveSurface.name
        self._constraintName = constraintName
        self.facets = list(slaveSurface)
        self.slaveNodes, self.areas = tributaryAreasOfSlaveNodes(self.facets, model)
        self.axisymmetric = model.axisymmetric
        self.nPoints = len(self.slaveNodes)
        self._referenceCoordinates = np.array([node.coordinates for node in self.slaveNodes])
        self.locatePoints(np.zeros(0, dtype=int))

    @property
    def surfaceNodes(self) -> list:
        """The slave nodes, in the order of the surface element generator's '<prefix>_nodes' node set.

        Returns
        -------
        list
            The nodes.
        """

        return self.slaveNodes

    def describe(self) -> str:
        """The number of slave nodes, for the journal.

        Returns
        -------
        str
            The description.
        """

        return f"{self.nPoints} slave nodes"

    def finiteElementNodes(self) -> set:
        """The slave nodes.

        Returns
        -------
        set
            The nodes.
        """

        return set(self.slaveNodes)

    def currentPointCoordinates(self, model: FEModel) -> np.ndarray:
        """The current coordinates of the slave nodes.

        Parameters
        ----------
        model
            The model tree, holding the displacement field.

        Returns
        -------
        numpy.ndarray
            The coordinates, of shape (nPoints, nDim).
        """

        return currentNodeCoordinates(self.slaveNodes, model, self._referenceCoordinates)

    def locatePoints(self, points: np.ndarray) -> list:
        """Locate the given nodes: each takes itself into the block.

        Parameters
        ----------
        points
            The indices of the slave nodes to locate, ascending.

        Returns
        -------
        list
            The nodes.
        """

        self._referenceCoordinatesOfLocated = self._referenceCoordinates[points]
        return [self.slaveNodes[p] for p in points]

    def originsOfLocatedPoints(self) -> np.ndarray:
        """:math:`\\boldsymbol{X}`, the reference coordinates of the located nodes.

        Returns
        -------
        numpy.ndarray
            The coordinates, of shape (nLocated, nDim).
        """

        return self._referenceCoordinatesOfLocated

    def displacementsOfLocatedPoints(self, U: np.ndarray, dU: np.ndarray) -> np.ndarray:
        """:math:`\\boldsymbol{U}`, the total displacement of the located nodes.

        Parameters
        ----------
        U
            The total displacement of the slave part of the block; the nodes move with it.
        dU
            The increment of the slave part of the block; unused.

        Returns
        -------
        numpy.ndarray
            The displacements, of shape (nLocated, nDim).
        """

        return U.reshape(self._referenceCoordinatesOfLocated.shape)

    def addForceResidual(self, P: np.ndarray, points: np.ndarray, forces: np.ndarray, directions: np.ndarray):
        """Add :math:`f\\, n` at each given node; see :meth:`ContactPoints.addForceResidual`.

        Parameters
        ----------
        P
            The slave part of the residual contribution; augmented.
        points
            The located nodes that carry a force.
        forces
            The forces of their springs.
        directions
            The unit directions of their springs.
        """

        P.reshape(self._referenceCoordinatesOfLocated.shape)[points] += forces[:, None] * directions

    def interpolationOfLocatedPoint(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The degrees of freedom of a located node, and :math:`c = [1]`.

        Parameters
        ----------
        k
            The index of the located node.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            The degrees of freedom and the interpolation vector.
        """

        nDim = self._referenceCoordinates.shape[1]
        return np.arange(k * nDim, (k + 1) * nDim), np.ones(1)

    def interpolationMatrixOfLocatedPoints(self) -> csr_matrix:
        """The identity: every located node is its own point; see
        :meth:`ContactPoints.interpolationMatrixOfLocatedPoints`.

        Returns
        -------
        scipy.sparse.csr_matrix
            The identity over the located nodes.
        """

        return identity(len(self._referenceCoordinatesOfLocated), format="csr")

    def searchLayout(self) -> dict[str, np.ndarray]:
        """The labels of the slave nodes identify the contact points in a checkpoint.

        Returns
        -------
        dict[str, numpy.ndarray]
            The node labels.
        """

        return {"slaveNodes": np.array([node.label for node in self.slaveNodes], dtype=np.int64)}

    def nodalNormalForces(self, normalForces: np.ndarray) -> np.ndarray:
        """The normal force at each slave node, positive when repelled.

        Parameters
        ----------
        normalForces
            The normal force of each node (negative in compression).

        Returns
        -------
        numpy.ndarray
            The normal force at each slave node.
        """

        return -normalForces

    def isTouchedBy(self, model: FEModel, change: ModelChange) -> bool:
        """Whether a change of the mesh touched the source elements of the slave surface.

        Parameters
        ----------
        model
            The model tree, holding the recipes of the generated contact facet sets.
        change
            The change of the mesh.

        Returns
        -------
        bool
            True if the slave nodes must be regenerated.
        """

        recipe = model.contactFacetRecipes.get(self.setName)
        return recipe is not None and change.touchesSurface(recipe[0])

    def regenerated(self, model: FEModel) -> "ContactPointsAtSlaveNodes":
        """The slave nodes of the regenerated slave facets.

        Parameters
        ----------
        model
            The model tree, holding the regenerated facet set.

        Returns
        -------
        ContactPointsAtSlaveNodes
            The new contact points.
        """

        return ContactPointsAtSlaveNodes(model.elementSets[self.setName], model, self._constraintName)

    def referenceNormals(self) -> np.ndarray:
        """The outward unit normal at each slave node in the reference configuration: the direction of its
        angle-weighted pseudonormal (:class:`~edelweissfe.utils.facetcontactgeometry.FacetedSurface`), the sum of the
        normals of the facets around it, each weighted with the facet's angle at the node. It does not depend on how
        the faces are split into facets.

        A node has one normal only where the surface is smooth. At a crease -- where facets meet whose normals differ
        by more than :data:`~edelweissfe.utils.facetcontactgeometry.cosOfSmoothNormalChangeLimit` allows, e.g. an edge
        where a base and a side meet, or the two sides of a thin plate -- the faces have several, and a single normal
        with the area of all of them would be wrong; such a node is refused.

        Returns
        -------
        numpy.ndarray
            The normals, of shape (nPoints, nDim).

        Raises
        ------
        ValueError
            If a node lies on a crease.
        """

        indexOfNode = {node: i for i, node in enumerate(self.slaveNodes)}
        nodesOfFacet = np.array([[indexOfNode[node] for node in facet.nodes] for facet in self.facets])
        coordinatesOfFacet = self._referenceCoordinates[nodesOfFacet]
        normalOfFacet, _ = facetNormalAndMeasure(coordinatesOfFacet)
        features = FacetedSurface(nodesOfFacet).features(coordinatesOfFacet, normalOfFacet)

        # Two segments of a 2D surface that face opposite ways over the same nodes cancel exactly; no facet turns away
        # from a zero pseudonormal, so it is no crease to FacetedSurface (in 3D their edge is one).
        lengths = np.linalg.norm(features.pseudonormalOfVertex, axis=1)
        withoutASingleNormal = features.vertexIsCrease | (lengths == 0.0)
        if withoutASingleNormal.any():
            node = self.slaveNodes[np.flatnonzero(withoutASingleNormal)[0]]
            raise ValueError(
                f"Constraint '{self._constraintName}': node {node.label} of '{self.setName}' lies on a crease, where "
                "faces with different normals meet, so it has no single normal. Take the quadrature points "
                "(contactPoints=quadraturePoints), each with the normal of its own facet, or one constraint per face."
            )
        return features.pseudonormalOfVertex / lengths[:, None]

    def referenceCoordinates(self) -> np.ndarray:
        """:math:`\\boldsymbol{X}`, the reference coordinates of all slave nodes.

        Returns
        -------
        numpy.ndarray
            The coordinates, of shape (nPoints, nDim).
        """

        return self._referenceCoordinates
