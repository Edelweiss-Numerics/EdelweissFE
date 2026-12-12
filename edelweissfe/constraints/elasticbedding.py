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
#  Paul Hofer Paul.Hofer@uibk.ac.at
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
An elastic bedding (Winkler foundation) of a surface of the body: springs per unit area that hold the surface to the
fixed ground, along its normal with the bedding modulus :math:`k_n` and along its tangents with :math:`k_t`.

The bedding is defined on a ``*surface``. It generates the contact facets of the surface itself
(:func:`~edelweissfe.generators.surfaceelementgenerator.buildContactFacets`, under the name of the constraint) and acts
at their contact points (:mod:`~edelweissfe.constraints.base.contactpoints`): the quadrature points of the faces, or
the nodes with their tributary areas. Each point stands for its area :math:`A_p`, times the thickness in a plane model
and the circumference in an axisymmetric one, so the moduli are per unit area of the surface of the body.

.. code-block:: edelweiss
    :caption: Example

    *constraint, type=elasticBedding, name=subgrade
        surface=bottom
        normalModulus=5e-2
        tangentialModulus=1e-2
        tension=False
"""

from dataclasses import dataclass

import numpy as np

from edelweissfe.constraints.base.constraintbase import ConstraintBase
from edelweissfe.constraints.base.contactpoints import (
    ContactPoints,
    dofsOfNodes,
    refusePointsMadeForAnotherKindOfModel,
)
from edelweissfe.constraints.base.forcesonlyexplicitevaluation import (
    ForcesOnlyExplicitEvaluation,
)
from edelweissfe.constraints.base.penaltylaw import LinearPenaltyLaw
from edelweissfe.constraints.base.penaltysprings import PenaltySprings
from edelweissfe.constraints.base.surfacecontactpenaltyschema import (
    contactPointsOnFacets,
)
from edelweissfe.generators.surfaceelementgenerator import buildContactFacets
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.models.meshdependent import MeshDependent
from edelweissfe.numerics.systemmatrixcontributor import localEntriesOfSubBlocks
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.facetcontactgeometry import rowDot, tangentDirections
from edelweissfe.utils.parentfacegeometry import facetQuadratureRule
from edelweissfe.utils.schema import buildSchemaFromOptions, schemaField


@dataclass(frozen=True)
class ElasticBeddingSchema:
    """The options of an elastic bedding. ``surface``, ``contactPoints``, ``nQuadraturePoints``, ``triangulation`` and
    ``nodalWeights`` say where the springs sit; ``normalModulus``, ``tangentialModulus`` and ``tension`` how stiff they
    are and when they act; ``normal`` along which direction."""

    surface: str | None = schemaField(
        description="The *surface (element faces) that is bedded; the constraint generates its contact facets.",
        dtype=str,
        default=None,
        required=True,
    )
    normalModulus: float | None = schemaField(
        description="The bedding modulus k_n: normal pressure per unit normal displacement (force/length^3); positive.",
        dtype=float,
        default=None,
        required=True,
    )
    tangentialModulus: float = schemaField(
        description="The shear bedding modulus k_t: tangential traction per unit tangential displacement "
        "(force/length^3); 0 for a pure Winkler bedding.",
        dtype=float,
        default=0.0,
    )
    tension: bool = schemaField(
        description="True: the springs act in tension and compression. False: they act only while the surface is "
        "pressed into the bedding, and the surface lifts off freely.",
        dtype=bool,
        default=True,
    )
    contactPoints: str = schemaField(
        description="Where the springs sit: 'quadraturePoints' (nQuadraturePoints quadrature points on each facet, "
        "distributed with the shape functions of the parent face) or 'nodes' (the nodes, each standing for its "
        "tributary area).",
        dtype=str,
        default="quadraturePoints",
    )
    nQuadraturePoints: int = schemaField(
        description="The number of quadrature points per facet: 1, 3 or 6 for a Tria3 facet (3D), 1, 2 or 3 for a "
        "Line2 facet (2D); unused with contactPoints=nodes.",
        dtype=int,
        default=3,
    )
    triangulation: str = schemaField(
        description="The facets of higher-order faces: 'corner' (their corner nodes) or 'midside' (including their "
        "midside nodes, more accurate on curved faces).",
        dtype=str,
        default="corner",
    )
    nodalWeights: str = schemaField(
        description="The tributary areas of the nodes with contactPoints=nodes: 'facetConsistent' or "
        "'serendipityOptimal' (requires triangulation=midside).",
        dtype=str,
        default="facetConsistent",
    )
    normal: str = schemaField(
        description="The normal of the springs: 'surface' (the outward normal of the surface in the reference "
        "configuration) or a fixed direction that points out of the surface everywhere, e.g. '0, -1, 0' for a bedding "
        "below the body.",
        dtype=str,
        default="surface",
    )


class BeddingLaw(LinearPenaltyLaw):
    """The normal spring of a bedding with tension: the linear contact law, closed at every gap, so that it acts in
    tension and in compression."""

    def isClosed(self, gap: float | np.ndarray) -> bool | np.ndarray:
        return np.full(np.shape(gap), True)


class TensionlessBeddingLaw(LinearPenaltyLaw):
    """The normal spring of a bedding without tension: the linear contact law, closed also at a gap of zero. The surface
    rests on the bedding in the reference configuration, so the springs act from the start, and a bedding that is the
    only support of the body holds it already in the first iteration."""

    def isClosed(self, gap: float | np.ndarray) -> bool | np.ndarray:
        return gap <= 0.0


class Constraint(ForcesOnlyExplicitEvaluation, ConstraintBase, MeshDependent):
    """An elastic bedding of a surface of the body.

    Springs
    -------
    A contact point :math:`p` with the interpolation vector :math:`\\boldsymbol{c}_p`, the area :math:`A_p` and the
    outward unit normal :math:`\\boldsymbol{n}_p` of the surface moves by :math:`\\boldsymbol{u}_p = \\boldsymbol{c}_p
    \\cdot \\boldsymbol{U}` from where it rests, in the reference configuration. The ground's normal at it is
    :math:`\\boldsymbol{d}_p = -\\boldsymbol{n}_p`, and its gap

    .. math::
        g_p = \\boldsymbol{d}_p \\cdot \\boldsymbol{u}_p

    is negative where the surface is pressed into the bedding. The point carries a normal spring along
    :math:`\\boldsymbol{d}_p` with the stiffness :math:`k_n A_p` and the stretch :math:`g_p`, and, for :math:`k_t > 0`,
    a tangential spring along every unit tangent :math:`\\boldsymbol{t}_{p,i}` of the surface
    (:func:`~edelweissfe.utils.facetcontactgeometry.tangentDirections`) with the stiffness :math:`k_t A_p` and the
    stretch :math:`\\boldsymbol{t}_{p,i} \\cdot \\boldsymbol{u}_p`. A spring with the force :math:`f = k\\, s` and the
    gradient :math:`\\boldsymbol{a} = \\boldsymbol{c}_p \\otimes \\boldsymbol{e}` of its stretch along its direction
    :math:`\\boldsymbol{e}` adds

    .. math::
        P \\mathrel{+{=}} f\\, \\boldsymbol{a} , \\qquad K \\mathrel{+{=}} k\\, \\boldsymbol{a} \\otimes \\boldsymbol{a} ,

    with :math:`k_n = k_t` an isotropic spring :math:`k_n A_p\\, \\boldsymbol{u}_p`.

    The normal spring follows the linear contact law
    (:class:`~edelweissfe.constraints.base.penaltylaw.LinearPenaltyLaw`), closed at every gap (:class:`BeddingLaw`),
    or with ``tension=False`` closed also at rest (:class:`TensionlessBeddingLaw`): it then acts only while
    :math:`g_p \\leq 0`, and the tangential springs of the point act only then as well. The bedding is then nonlinear, and its stiffness jumps
    where a point lifts off.

    Limitations
    -----------
    - Small displacements: the points rest in the reference configuration, and the normals and tangents are those of
      the reference configuration; they do not rotate with the surface.
    - No history: a tangential spring measures the displacement from the reference configuration, also after a point
      lifted off and was pressed into the bedding again elsewhere (``tension=False``).
    - The normal at a quadrature point is the normal of its flat facet; at a node, the direction of the angle-weighted
      pseudonormal of the facets around it. A node on a crease -- an edge where bedded faces meet at an angle, e.g. a
      footing bedded on its base and its sides -- would need one normal per face and is refused; the quadrature points
      (the default) each take the normal of their own facet.

    Degrees of freedom
    ------------------
    Every contact point is located once, with its own copy of the nodes it acts on, and the block of the constraint is
    one dense sub-block per point; the points act on equally many nodes, as both kinds of points of finite elements
    do. A refinement of the elements of the surface regenerates the facets (the model
    modifier :mod:`~edelweissfe.modelmodifiers.surfacefacets.surfacefacets`) and the points (:meth:`refresh`).

    Parameters
    ----------
    name
        The name of this constraint.
    model
        The model tree.
    contactPoints
        The points of the surface the springs sit at.
    journal
        The journal instance.
    configuration
        The options of the constraint, see :class:`ElasticBeddingSchema`. Its ``surface``, ``contactPoints``,
        ``nQuadraturePoints``, ``triangulation`` and ``nodalWeights`` say which points an input file builds
        (:meth:`fromConstraintDefinition`); here they are given.
    """

    #: Option schema for this constraint, per OptionSchemaProvider.
    schema = ElasticBeddingSchema

    #: Carries nothing from one increment to the next: the springs rest in the reference configuration.
    checkpointedState = {}

    #: Journal sender tag.
    identification = "ElasticBedding"

    def __init__(
        self,
        name: str,
        model: FEModel,
        contactPoints: ContactPoints,
        journal: Journal,
        *,
        configuration: ElasticBeddingSchema = ElasticBeddingSchema(),
    ):
        super().__init__(name, model)

        self.name = name
        self.nDim = model.domainSize
        self._lastSeenTopologyVersion = model.topology.version
        model.topology.registerMeshDependent(self)

        if not configuration.normalModulus > 0.0:
            raise ValueError(f"Constraint '{name}': normalModulus must be positive, not {configuration.normalModulus}.")
        if not configuration.tangentialModulus >= 0.0:
            raise ValueError(
                f"Constraint '{name}': tangentialModulus must not be negative, not {configuration.tangentialModulus}."
            )
        self.normalModulus = configuration.normalModulus
        self.tangentialModulus = configuration.tangentialModulus
        self.tension = configuration.tension
        self.normalLaw = BeddingLaw() if self.tension else TensionlessBeddingLaw()
        self._fixedNormal = self._parseNormal(configuration.normal)

        refusePointsMadeForAnotherKindOfModel(contactPoints, model, name)
        self.slave = contactPoints
        self._locateAllPoints()

        journal.message(
            f"elastic bedding '{name}': {self.slave.describe()}, k_n={self.normalModulus}, "
            f"k_t={self.tangentialModulus}, tension={self.tension}",
            self.identification,
        )

    @classmethod
    def fromConstraintDefinition(
        cls,
        name: str,
        definition: dict,
        model: FEModel,
        journal: Journal,
        subKeywordOptions: dict[str, list[dict]] | None = None,
    ) -> "Constraint":
        """Build this constraint from a parsed ``*constraint`` definition: generate the contact facets of the surface,
        named after the constraint (``<name>_facets``, ``<name>_nodes``), and take the contact points the option
        ``contactPoints`` chooses on them. See :class:`~edelweissfe.constraints.base.constraintbase.ConstraintBase`
        for why this is separate from ``__init__``."""

        configuration = buildSchemaFromOptions(cls.schema, definition, subKeywordOptions)

        if configuration.surface not in model.surfaces:
            raise ValueError(f"Constraint '{name}': surface '{configuration.surface}' is not defined.")
        for setName in (f"{name}_facets", f"{name}_nodes"):
            if setName in model.elementSets or setName in model.nodeSets:
                raise ValueError(
                    f"Constraint '{name}': the set '{setName}' for the facets of its surface exists already; rename "
                    "the constraint."
                )
        if configuration.contactPoints.lower() == "quadraturepoints":
            try:
                nNodesOfAFacet = model.domainSize  # a Line2 facet in 2D, a Tria3 facet in 3D
                facetQuadratureRule(nNodesOfAFacet, configuration.nQuadraturePoints)
            except ValueError as error:
                raise ValueError(f"Constraint '{name}': {error}") from error

        try:
            facetsSetName, _ = buildContactFacets(
                model, configuration.surface, name, configuration.triangulation, configuration.nodalWeights, journal
            )
        except ValueError as error:
            raise ValueError(f"Constraint '{name}': {error}") from error

        contactPoints = contactPointsOnFacets(
            configuration.contactPoints,
            model.elementSets[facetsSetName],
            configuration.nQuadraturePoints,
            model,
            name,
        )
        return cls(name, model, contactPoints, journal, configuration=configuration)

    def _parseNormal(self, normal: str) -> np.ndarray | None:
        """The fixed outward normal the option ``normal`` gives, as a unit vector; None for 'surface'.

        Parameters
        ----------
        normal
            The option: 'surface', or the components of a direction, separated by commas.

        Returns
        -------
        numpy.ndarray or None
            The unit normal, or None.
        """

        if normal.strip().lower() == "surface":
            return None
        try:
            direction = np.array([float(component) for component in normal.split(",")])
        except ValueError as error:
            raise ValueError(
                f"Constraint '{self.name}': normal '{normal}' is neither 'surface' nor a direction."
            ) from error
        length = np.linalg.norm(direction)
        if len(direction) != self.nDim or not np.isfinite(length) or length == 0.0:
            raise ValueError(
                f"Constraint '{self.name}': normal '{normal}' must be a finite, nonzero direction with {self.nDim} "
                "components."
            )
        return direction / length

    def _locateAllPoints(self):
        """Locate every contact point in the block, and set up its springs: the normal and the tangents of the
        surface at it, and their stiffness."""

        nPoints = self.slave.nPoints
        if nPoints == 0:
            raise ValueError(f"Constraint '{self.name}': its surface has no faces.")

        self._nodes = self.slave.locatePoints(np.arange(nPoints))
        interpolations = [self.slave.interpolationOfLocatedPoint(k) for k in range(nPoints)]
        self._dofsOfPoints = [dofsOfNodes(nodes, self.nDim) for nodes, _ in interpolations]
        self._interpolations = np.array([c for _, c in interpolations])

        normals = self.slave.referenceNormals()
        if self._fixedNormal is not None:
            # a fixed normal must point out of the surface, or a tensionless bedding lets the body fall through it
            pointsInto = np.flatnonzero(normals @ self._fixedNormal <= 0.0)
            if len(pointsInto):
                raise ValueError(
                    f"Constraint '{self.name}': the fixed normal {self._fixedNormal} points into the body or along its "
                    f"surface at {len(pointsInto)} of its {nPoints} points; it must point out of the surface everywhere."
                )
            normals = np.broadcast_to(self._fixedNormal, (nPoints, self.nDim))
        self._groundNormals = -normals
        self._tangents = np.array([tangentDirections(normal) for normal in normals])
        self._normalStiffness = self.normalModulus * self.slave.areas
        self._tangentialStiffness = self.tangentialModulus * self.slave.areas

        # The results of the last evaluation, per point.
        self._normalForces = np.zeros(nPoints)
        self._forcesOnTheBody = np.zeros((nPoints, self.nDim))

    @property
    def nodes(self) -> list:
        return self._nodes

    @property
    def fields(self) -> list:
        return [["displacement"]] * len(self._nodes)

    @property
    def nDof(self) -> int:
        return self.nDim * len(self._nodes)

    @property
    def nPoints(self) -> int:
        """The number of contact points."""
        return self.slave.nPoints

    def refresh(self, model: FEModel, change) -> bool:
        """Take the contact points of the regenerated facets if ``change`` touched the surface (a refinement of its
        elements)."""

        if not self.slave.isTouchedBy(model, change):
            return False
        self.slave = self.slave.regenerated(model)
        refusePointsMadeForAnotherKindOfModel(self.slave, model, self.name)
        self._locateAllPoints()
        return True

    def localEntriesOfBlock(self) -> tuple[np.ndarray, np.ndarray]:
        """One dense sub-block per contact point, over the degrees of freedom of its own copy of its nodes."""
        return localEntriesOfSubBlocks([(dofs, dofs) for dofs in self._dofsOfPoints])

    def shapeBlock(self, values: np.ndarray) -> np.ndarray:
        """The sub-blocks of the points, (nPoints, nDofOfAPoint, nDofOfAPoint)."""
        nDofOfAPoint = len(self._dofsOfPoints[0])
        return values.reshape((self.nPoints, nDofOfAPoint, nDofOfAPoint))

    def _springs(self, displacements: np.ndarray) -> list[PenaltySprings]:
        """The springs of the bedding at the displacements of the points, see the class docstring: first the normal
        springs, then the tangential springs along each tangent.

        Parameters
        ----------
        displacements
            The displacements of the points from the reference configuration, (nPoints, nDim).

        Returns
        -------
        list[PenaltySprings]
            The springs; empty if no point is pressed into the bedding (``tension=False``).
        """

        gaps = rowDot(self._groundNormals, displacements)
        springs = self.normalLaw.springs(self._normalStiffness, gaps, self._groundNormals)
        if not springs or self.tangentialModulus == 0.0:
            return springs

        acting = springs[0].points
        for i in range(self.nDim - 1):
            tangents = self._tangents[acting, i]
            springs.append(
                PenaltySprings.linear(
                    acting, tangents, self._tangentialStiffness[acting], rowDot(tangents, displacements[acting])
                )
            )
        return springs

    def computeKernels(
        self,
        U_np: np.ndarray,
        dU: np.ndarray,
        P: np.ndarray,
        K: np.ndarray | None,
        timeStep: TimeStep,
    ):
        """Add the residual contribution of the springs, the negative of their forces on the nodes, and their tangent
        unless ``K`` is None (explicit runs)."""

        self._normalForces[:] = 0.0
        self._forcesOnTheBody[:] = 0.0

        springs = self._springs(self.slave.changesFromTheOriginsOfLocatedPoints(U_np, dU, self.nDim))
        if springs:
            self._normalForces[springs[0].points] = springs[0].forces

        for spring in springs:
            self.slave.addForceResidual(P, spring.points, spring.forces, spring.directions)
            self._forcesOnTheBody[spring.points] -= spring.forces[:, None] * spring.directions
            if K is not None:
                # a = c (x) e, the gradient of the stretch over the nodes of the point
                gradients = (self._interpolations[spring.points, :, None] * spring.directions[:, None, :]).reshape(
                    (len(spring.points), -1)
                )
                K[spring.points] += spring.stiffness[:, None, None] * gradients[:, :, None] * gradients[:, None, :]

    @property
    def totalNormalForce(self) -> float:
        """The sum of the normal forces of the last evaluation, negative in compression."""
        return float(self._normalForces.sum())

    def getNormalPressures(self) -> np.ndarray:
        """The normal pressure of the bedding at each contact point (positive in compression), of the last
        evaluation, ordered like the contact points (for quadrature points: by facet and quadrature point)."""
        return self.slave.normalPressures(self._normalForces)

    def getTractions(self) -> np.ndarray:
        """The traction of the bedding on the body at each contact point, its force per area, (nPoints, nDim), of the
        last evaluation."""
        return self.slave.perArea(self._forcesOnTheBody)
