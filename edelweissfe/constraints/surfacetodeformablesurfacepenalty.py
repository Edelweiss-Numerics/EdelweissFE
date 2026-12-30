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
A penalty based unilateral contact constraint between the contact points of a slave body and a deformable master
surface, whose force is distributed with the *parent element face* shape functions of the master -- for every kind of
contact point: the quadrature points of the faces of finite elements (a Gauss-point-to-segment, GPTS, formulation) and
the nodes of finite elements. What a kind of point contributes -- how it moves, which nodes its force goes to, the area
it stands for -- is its :class:`~edelweissfe.constraints.base.contactpoints.ContactPoints`; everything else is written
once, here.

Why the quadrature points exist alongside :mod:`~edelweissfe.constraints.nodetodeformablesurfacepenalty`: a
node-based penalty scheme cannot transmit a correct pressure across a *serendipity* (quad8/hexa20)
face, and no choice of nodal weights can repair it. The consistent nodal loads of a uniform
pressure :math:`p` on a quad8 face of area :math:`A` are :math:`-pA/12` at the corners and
:math:`+pA/3` at the midsides -- the corner load is *tensile*, while a unilateral spring can only
push. The discrete solution resolves that contradiction by opening the corner gaps: on a matched
hexa20 patch test all corner nodes lift off, carrying no load, and the transmitted force falls ~1.7%
short with a visibly undulating interface. See issue #112.

Integrating instead removes the contradiction at its root. The pressure is evaluated *pointwise*
at quadrature points, where it is non-negative as physics requires, and is then distributed with
the parent face's own shape functions, so the nodal force at node :math:`a`,

.. math::
    f_a = \\sum_q w_q \\, J_q \\, p_q \\, N_a(\\xi_q) ,

is negative wherever :math:`N_a` is -- a tensile *nodal* force arising from a non-negative
*pressure field*, with no unilateral condition ever imposed at a corner node. Note that quadrature
alone would achieve nothing: the flat facets' own linear shape functions are non-negative, so
distributing with those would leave the corners lifting off exactly as before. The parent-face
basis (:mod:`~edelweissfe.utils.parentfacegeometry`) is the load-bearing half of the formulation.

Scope of this implementation: normal penalty contact under ``sliding=small``, frictionless or with Coulomb friction
(``mu``), for both the implicit and the explicit solver path. The springs come from an exchangeable law
(:mod:`~edelweissfe.constraints.base.penaltylaw`), which owns what differs between laws; the constraint owns
everything the laws share, also the stick points of friction (:ref:`contact-friction`). Augmented Lagrange is *not*
implemented (the node-based constraint has it). With the law ``type=tied`` the same constraint *ties* its points to the
master surface instead, in every direction, with the gap or overlap at the pairing as the state at rest -- e.g. two
independently meshed bodies, see :ref:`contact-tie`. ``sliding=finite`` is rejected rather than approximated, see
:class:`Constraint`.

What this formulation does *not* fix: pointwise enforcement at quadrature points still
over-constrains a non-matching interface, and the integrand is discontinuous inside a slave facet
wherever the assigned master facet changes, so that quadrature error does not vanish under
refinement of the rule. Exactness on non-matching meshes requires segment clipping and weak
enforcement through a multiplier field -- mortar. This is the strictly weaker, strictly simpler
member of that family, and it is what the corner-liftoff defect actually calls for.
"""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from scipy.spatial import cKDTree

from edelweissfe.config.phenomena import phenomena
from edelweissfe.constraints.base.constraintbase import ConstraintBase
from edelweissfe.constraints.base.contactpoints import (
    ContactPoints,
    dofsOfNodes,
    refusePointsMadeForAnotherKindOfModel,
)
from edelweissfe.constraints.base.contactpointsonslavesurface import (
    checkFacetsCarryParentFaces,
)
from edelweissfe.constraints.base.forcesonlyexplicitevaluation import (
    ForcesOnlyExplicitEvaluation,
)
from edelweissfe.constraints.base.frozencontactsearch import FrozenContactSearch
from edelweissfe.constraints.base.penaltylaw import (
    CoulombFrictionPenaltyLaw,
    penaltyLawsAndTheTie,
)
from edelweissfe.constraints.base.penaltysprings import (
    PenaltySprings,
    SpringGradientOnOwnNodes,
    SpringGradientOnSharedNodes,
    addBoundOfAbsoluteCouplingOfSprings,
    addBoundOfAbsoluteStiffnessOfSprings,
    smallestGapsWithin,
)
from edelweissfe.constraints.base.surfacecontactpenaltyschema import (
    SurfaceContactPenaltySchema,
    contactPointsOfTheSlaveSurface,
    penaltyLawOfTheOptions,
)
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.models.meshdependent import MeshDependent
from edelweissfe.numerics.systemmatrixcontributor import localEntriesOfSubBlocks
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.solvers.base.criticaltimestep import NextIncrement
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.facetcontactgeometry import (
    FacetedSurface,
    FacetSearch,
    carriedWithTheFacets,
    closestFacets,
    facetNormalAndMeasure,
    rowDot,
)
from edelweissfe.utils.meshtools import currentNodeCoordinates, currentNodeDisplacements
from edelweissfe.utils.parentfacegeometry import (
    parentFaceShapeFunctions,
    sizesOfParentFaces,
)
from edelweissfe.utils.schema import (
    buildSchemaFromOptions,
    schemaField,
    subKeywordField,
)

#: The fraction of the search distance beyond which the depth at which a point enters contact is reported: a point
#: that enters that deep between two updates of the connectivity has almost outrun the search.
_entryDepthWarningFraction = 0.5

#: The most steps a point in contact walks over the master in one update of the connectivity, see
#: :meth:`Constraint._closestFacetsOnThisSideOfTheConvexCreases`. Every step goes to a closer facet, so the walk ends
#: anyway; it takes about as many steps as the point passed rings of facets since the last update, one or two when the
#: connectivity is updated often enough. A point that needs more has moved over much of the master between two
#: updates: it keeps the facet of the last step, and the update is reported, as it then pairs differently when it is
#: repeated (a resumed step repeats it).
maximumStepsOfThePairingWalk = 16


class ContactState(IntEnum):
    """Where a contact point stands with respect to the master surface, as of the last update of the connectivity.
    :ref:`contact-one-constraint` has a table of the states, :ref:`contact-corners` a sketch of the regions beyond the
    boundary of the master."""

    #: No facet within the search distance, or the point lies beside the master body: beyond the extension of the
    #: master, and deeper below the plane of its last facet than the extension is long.
    FREE = 0
    #: A facet within the search distance, the point outside of it: the point is seen before it touches.
    APPROACHING = 1
    #: The point lies inside the master body by the geometric gap, seen outside before or overlapping it within the
    #: search distance at the first update, and is pushed back out through its paired facet. Whether it carries a force
    #: is the law's: its gap less an initial overlap it does not count (see
    #: :attr:`Constraint.numberOfPointsWithASpring`).
    IN_CONTACT = 2
    #: The point lies inside the master body without having been seen outside of it before: it has tunnelled through
    #: the search distance between two updates of the connectivity, or it overlaps the master deeper than the search
    #: distance at the first update. It gets no force (the closest facet is no indication of the way out), and the
    #: constraint reports it. It stays so until it is seen outside within the search distance: deeper inside than the
    #: search distance it is out of sight, and deep beside the master body the surface does not say that it is outside.
    FOUND_INSIDE = 3
    #: The point is paired once, with a material point of the master surface, for good: it is tied to it (a law that
    #: pairs once, :attr:`~edelweissfe.constraints.base.penaltylaw.PenaltyLaw.pairsOnce`: the tie).
    TIED = 4
    #: The point lies within the search distance, but beyond the extension of the master
    #: (:meth:`~edelweissfe.utils.facetcontactgeometry.FacetedSurface.beyondTheExtension`): it has no master under it
    #: and is not paired. It is above the plane of the last facet, or below it no deeper than the extension is long, and
    #: so counts as seen outside of the master body: back over the master, it enters contact.
    BEYOND_THE_MASTER = 5


#: The states of a point seen outside of the master body: if the next update has it inside, it came through the surface.
_statesSeenOutside = (ContactState.APPROACHING, ContactState.BEYOND_THE_MASTER)


@dataclass(frozen=True)
class TieOfThePoints:
    """What a tie has decided for its contact points, independent of the mesh of the master, and what a new mesh hands
    on (see :ref:`contact-tie`): which points are tied, the material point of the master each one is
    tied to, and how far each one is displaced from rest at the last accepted state.

    Attributes
    ----------
    tied
        Which points are tied, a mask over all points.
    masterPoints
        The master point of each tied point, in the reference configuration, (nTied, nDim).
    displacementsFromRest
        The displacement of each tied point from rest at the last accepted state, (nTied, nDim).
    """

    tied: np.ndarray
    masterPoints: np.ndarray
    displacementsFromRest: np.ndarray


def affineInterpolationAlongASurface(points: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The weights that interpolate a field given at points of a surface onto other points of it: at each point of
    ``at``, the value of the affine function of the position along the surface that fits the field at the
    :math:`3^{n_\\mathrm{dim} - 1}` nearest ``points`` best, in the least-squares sense. The position along the surface
    is measured in the plane that fits those points best, along their principal directions. The interpolation is
    exact for a uniform field, and for a linear one on a flat surface; otherwise its error is of second order in the
    spacing of the points, from the change of the gradient of the field and the curvature of the surface, within a
    smooth part of the surface. At an edge or a corner of the surface, the nearest points may lie on faces on either
    side of it, the plane that fits them best does not describe the surface there, and the error is of first order.

    Parameters
    ----------
    points
        Where the field is given, (nPoints, nDim).
    at
        Where it is wanted, (nAt, nDim).

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The neighbours of each point of ``at`` among ``points`` and their weights, both (nAt, nNeighbours): the field
        at ``at[i]`` is ``sum_j weights[i, j] * field[neighbours[i, j]]``.
    """

    nDim = points.shape[1]
    nNeighbours = min(len(points), 3 ** (nDim - 1))
    if not len(at):
        return np.zeros((0, nNeighbours), dtype=np.intp), np.zeros((0, nNeighbours))

    _, neighbours = cKDTree(points).query(at, k=nNeighbours)
    neighbours = np.asarray(neighbours).reshape((len(at), nNeighbours))
    patch = points[neighbours]
    centre = patch.mean(axis=1)
    _, _, principalDirections = np.linalg.svd(patch - centre[:, None, :])
    alongTheSurface = principalDirections[:, : nDim - 1, :]

    # the affine basis [1, s] at the neighbours and at the point, s the position along the surface
    basisAtTheNeighbours = np.concatenate(
        (np.ones((len(at), nNeighbours, 1)), np.einsum("akd,asd->aks", patch - centre[:, None, :], alongTheSurface)),
        axis=2,
    )
    basisAtThePoint = np.concatenate(
        (np.ones((len(at), 1)), np.einsum("ad,asd->as", at - centre, alongTheSurface)), axis=1
    )
    weights = np.einsum("ab,abk->ak", basisAtThePoint, np.linalg.pinv(basisAtTheNeighbours))
    return neighbours, weights


class ContactStiffnessView:
    """Provides structured 2-D sub-views for the sparse stiffness matrix slice of :class:`Constraint`.

    Each located contact point couples the nodes its interpolation vector acts on to the nodes of its assigned master
    facet's parent face, and to nothing else, and each field only with itself -- so the contribution is one dense
    square block per tied field and located point, over that point's own ``[slave nodes, master parent face nodes]``,
    zero while the point has no spring: the blocks of the displacement first, then those of every tied scalar field
    (:class:`TiedFieldInTheBlock`).

    Attributes
    ----------
    blocks : list[numpy.ndarray]
        One view per tied field and located contact point, of shape ``(m, m)`` with
        ``m = (nSlaveNodesOfThePoint + nMasterParentNodes) * nComponents``.
    """

    def __init__(self, flat_array: np.ndarray, blockSizes: list[int]):
        """Carve the flat value slice into one dense square block per located contact point.

        Parameters
        ----------
        flat_array
            This constraint's slice of the global VIJ value array.
        blockSizes
            The DOF count ``m`` of each block, in assembly order.
        """

        self.blocks = []
        offset = 0
        for m in blockSizes:
            self.blocks.append(flat_array[offset : offset + m * m].reshape((m, m)))
            offset += m * m


@dataclass(frozen=True)
class TiedFieldInTheBlock:
    """Where a field the constraint acts on sits in its block: the displacement, and every tied scalar field after it
    (see :ref:`a nonlocal field across the tie <contact-tie-fields>`). Each field holds all nodes of the block -- the
    slave nodes, then the parent face nodes of the master facets, point after point --, node by node, with its
    components per node; and each located point has one dense block of the tangent per field."""

    #: The number of components of the field per node: :math:`n_\\mathrm{dim}` for the displacement, one for a scalar
    #: field.
    nComponents: int
    #: Its degrees of freedom at the slave nodes.
    slave: slice
    #: Its degrees of freedom at the parent face nodes of the master facets.
    master: slice
    #: The index of the dense block of the tangent of the first located point, in this field.
    firstBlock: int


@dataclass(frozen=True)
class TiedFieldSchema:
    """The options of a single ``>>tiedField`` block: a scalar field the tie holds equal across the interface, with
    the penalty per unit area :math:`\\kappa = \\beta D / h` of its own (see :ref:`a nonlocal field across the tie
    <contact-tie-fields>`)."""

    field: str | None = schemaField(
        description="The scalar field, e.g. 'nonlocal damage' or 'temperature'.",
        dtype=str,
        default=None,
        required=True,
    )
    gradientCoefficient: float | None = schemaField(
        description="The coefficient D of the term D grad(phi) . grad(delta phi) of the field's balance as the "
        "elements integrate it: the squared nonlocal radius l^2 for the nonlocal field of gradient-enhanced elements "
        "and particles, the conductivity for the temperature; where the two sides differ, the larger.",
        dtype=float,
        default=None,
        required=True,
    )
    penaltyFactor: float = schemaField(
        description="The factor beta of the penalty per unit area beta * D / h, h the size of the master face. The "
        "jump of the field across the tie is then 1/beta of the change of the field over one master face; a larger "
        "beta closes it further and lowers the critical time step of the field.",
        dtype=float,
        default=10.0,
    )


@dataclass(frozen=True)
class SurfaceToDeformableSurfacePenaltySchema(SurfaceContactPenaltySchema):
    """The options this constraint accepts: the shared slave-side and penalty options of
    :class:`~edelweissfe.constraints.base.surfacecontactpenaltyschema.SurfaceContactPenaltySchema`,
    plus the master surface and the kind of contact points. ``penalty`` here is an interface stiffness modulus per
    unit area exactly as in the node-based constraint, multiplied by the area each contact point stands for.
    """

    masterSurface: str | None = schemaField(
        description="The element set of contact facet elements (Tria3ContactFacet/Line2ContactFacet) "
        "forming the master surface.",
        dtype=str,
        default=None,
        required=True,
    )
    initialOverlap: str = schemaField(
        description="What an overlap of a contact point found at the first contact search stands for. 'pushApart': a "
        "real interference fit (a groove cut smaller than the thread), pushed apart -- at once, or over "
        "initialOverlapRampTime. 'adjust': an error of the geometry (flat faces standing for a curved surface): the "
        "overlap is kept as a stress-free offset of the point's gap for good, so that the point touches the master at "
        "the start without a force, and a point that separates and comes back meets the surface where it touched it. "
        "Not with type=tied, which keeps any gap or overlap at the pairing as the state at rest.",
        dtype=str,
        default="pushApart",
    )
    initialOverlapRampTime: float = schemaField(
        description="With initialOverlap=pushApart: the time over which the overlap found at the first contact "
        "search is pushed apart: it is taken out of the gap at first and fed back in smoothly (starting and ending "
        "at rest) over this time. 0: pushed apart at once.",
        dtype=float,
        default=0.0,
    )
    contactType: str = schemaField(
        description="The penalty law: 'linear' (linear force, constant stiffness with jump), 'quadratic' "
        "(quadratic force, linear stiffness) or 'tabular' (the pressures of pressureOverclosureTable), or 'tied': the "
        "contact points are tied to the master surface, in "
        "tension and compression and in every direction, by linear springs of the penalty stiffness; each point is "
        "paired once, at the first contact search, and the gap or overlap it has then is the state at rest. "
        "searchDistance is then the distance within which points are tied, once: a point beyond it is never tied.",
        dtype=str,
        default="linear",
        optionName="type",
    )
    tiedFields: tuple[TiedFieldSchema, ...] = subKeywordField(
        description="With type=tied: a scalar field the tie holds equal across the interface besides the "
        "displacement, which it always ties; one block per field. The nodes of both sides must carry the displacement "
        "as well: the temperature of heat-transfer elements, whose nodes carry no displacement, cannot be tied.",
        schema=TiedFieldSchema,
        optionName="tiedField",
    )
    mu: float = schemaField(
        description="The Coulomb friction coefficient: a point in contact is held by tangential springs until their "
        "force reaches mu times its normal force, and slips from there on (see the theory, Coulomb friction with large "
        "sliding). 0: frictionless. Not with type=tied, which never slides.",
        dtype=float,
        default=0.0,
    )
    tangentPenalty: float | None = schemaField(
        description="With mu > 0: the penalty stiffness per unit area of the tangential springs, positive. Defaults to "
        "the normal penalty, which has the unit of a tangential one with type=linear only: give it with type=quadratic. "
        "Refused without mu > 0.",
        dtype=float,
        default=None,
    )


class Constraint(FrozenContactSearch, ForcesOnlyExplicitEvaluation, ConstraintBase, MeshDependent):
    """
    Penalty based unilateral contact between the contact points of a slave body and a deformable master surface, or a
    tie of the two (``type=tied``), distributed with the master's parent element face shape functions. The theory is
    in :ref:`contact-one-constraint` and the sections after it; this documents what the class holds and does.

    A contact point :math:`p` moves with its interpolation vector :math:`c` over the nodes it acts on
    (:mod:`~edelweissfe.constraints.base.contactpoints`) and stands for an area :math:`A_p`. Under ``sliding=small``,
    every update of the connectivity freezes, per paired point, the master facet, the parametric location
    :math:`\\xi_m` of the closest point in that facet's parent face and the direction :math:`\\bar{n}` of the gap (the
    facet's normal, or the gradient of the signed distance at a crease: :ref:`contact-corners`). The gap
    :math:`g = \\bar{n} \\cdot \\boldsymbol{d}` is the normal part of the displacement of the point from rest,
    :math:`\\boldsymbol{d} = \\boldsymbol{x}_p - N^m(\\xi_m) \\cdot x^m - \\boldsymbol{r}_0`, measured from the origins
    (:ref:`contact-origins`), with the resting offset :math:`\\boldsymbol{r}_0` of a tie or the stick point of
    friction (zero for contact). It is linear in the displacements, with the constant gradient :math:`w = [c, -N^m]
    \\otimes \\bar{n}`.

    The law (:mod:`~edelweissfe.constraints.base.penaltylaw`, :ref:`contact-law`) puts springs at the located points,
    from their gaps, normals, areas and displacements from rest, and says how they are paired; everything else is this
    class's, the same for every law: the contact points, the search and the pairing (:ref:`contact-one-constraint`),
    an initial overlap (``initialOverlap``, :ref:`contact-initial-overlap`), the force and the tangent of the springs,
    the bound of their stiffness for ``NED``'s critical time step, the state of the points in a checkpoint, and the
    outputs, taken from the springs of the last evaluation (:meth:`getTractions`, :meth:`getNormalPressures`, the
    resultants, the stored energy, :meth:`numberOfPointsWithASpring`). The state of each point is a
    :class:`ContactState`. The tie (``type=tied``) pairs once and holds its points in every direction
    (:ref:`contact-tie`; it is not the ``tie`` constraint, :ref:`contact-two-ties`).

    **Tied scalar fields.** The tie also holds the scalar fields of its ``>>tiedField`` blocks
    (:class:`TiedFieldSchema`) -- the nonlocal field of gradient-enhanced bodies -- equal across the interface (:ref:`a
    nonlocal field across the tie <contact-tie-fields>`): one more spring of the law per point and field, along its one
    component, stretched by the jump :math:`[\\bar{N}] = \\bar{N}^0_p + c \\cdot \\bar{\\boldsymbol{n}} - N^m \\cdot
    \\bar{\\boldsymbol{n}}^m`, of the stiffness :math:`\\kappa A_p` with :math:`\\kappa = \\beta\\, D / h`, the factor
    :math:`\\beta` (``penaltyFactor``) and the coefficient :math:`D` of the field's gradient term
    (``gradientCoefficient``) of its block, and the size :math:`h` of the master face. Each field holds all nodes of the
    block in a part of its own, and each field couples only with itself (:class:`TiedFieldInTheBlock`). Its springs
    enter the force, the tangent and the bound of the stiffness; they store no mechanical energy, and the outputs are
    those of the displacement springs alone. The displacement is always tied, so the nodes of both sides carry it
    besides the tied fields: the temperature of heat-transfer elements, whose nodes carry no displacement, cannot be
    tied.

    The class is a :class:`~edelweissfe.models.meshdependent.MeshDependent`: a new mesh of either side rebuilds that
    side
    (:meth:`refresh`), keeps the states and the offsets of the points and hands a tie on (:class:`TieOfThePoints`);
    regenerated points are paired as at the first update. In a plane or an axisymmetric model the areas are those of
    the section's thickness or of the rings (:ref:`contact-out-of-plane`); the constraint refuses points made for a
    model of another kind. ``sliding=finite`` is rejected: it would need the gap of a point against a *curved*
    quadratic surface, an iterative sub-problem of its own.

    The methods follow the order of a first reading: after the construction, (1) the gap and the springs at the paired
    points, (2) the pairing, (3) an initial overlap, and (4) the bound of the stiffness for the critical time step.

    Parameters
    ----------
    name
        The name of this constraint.
    model
        The model tree.
    contactPoints
        The contact points of the slave side.
    masterSurface
        The element set of contact facet elements forming the master surface.
    journal
        The journal instance.
    configuration
        The options this constraint accepts, see :class:`SurfaceToDeformableSurfacePenaltySchema`. Its
        ``slaveSurface``, ``nQuadraturePoints`` and ``contactPoints`` say which contact points an input file builds
        (:meth:`fromConstraintDefinition`); here they are given.
    """

    #: Option schema for this constraint, per OptionSchemaProvider.
    schema = SurfaceToDeformableSurfacePenaltySchema

    #: The contact searches for the surface it touches.
    connectivityChangesWithMotion = True

    #: Journal sender tag: short and class-level, so that the fixed-width sender column never truncates it.
    identification = "SurfaceContact"

    def __init__(
        self,
        name: str,
        model: FEModel,
        contactPoints: ContactPoints,
        masterSurface: ElementSet,
        journal: Journal,
        *,
        configuration: SurfaceToDeformableSurfacePenaltySchema = SurfaceToDeformableSurfacePenaltySchema(),
    ):
        super().__init__(name, model)

        self.name = name
        self.journal = journal
        self._lastSeenTopologyVersion = model.topology.version
        model.topology.registerMeshDependent(self)

        self.nDim = model.domainSize

        self._masterSurfaceSetName = masterSurface.name

        self.law = penaltyLawOfTheOptions(configuration, penaltyLawsAndTheTie, name)
        if configuration.mu < 0.0:
            raise ValueError(f"Constraint '{name}': the friction coefficient mu must not be negative.")
        if configuration.tangentPenalty is not None and not configuration.mu > 0.0:
            raise ValueError(f"Constraint '{name}': tangentPenalty is the stiffness of friction; it needs mu > 0.")
        if configuration.mu > 0.0:
            if self.law.pairsOnce:
                raise ValueError(
                    f"Constraint '{name}': a law that pairs once (type={self.law.name}) never slides; mu is for "
                    "contact."
                )
            tangentPenalty = configuration.tangentPenalty
            if tangentPenalty is None:
                tangentPenalty = configuration.penalty
            if tangentPenalty is None:
                raise ValueError(
                    f"Constraint '{name}': friction with type={self.law.name} needs a tangentPenalty: there is no "
                    "penalty it could default to."
                )
            try:
                self.law = CoulombFrictionPenaltyLaw(self.law, configuration.mu, tangentPenalty)
            except ValueError as error:
                raise ValueError(f"Constraint '{name}': {error}") from error

        self.sliding = configuration.sliding.lower()
        if self.sliding != "small":
            raise ValueError(
                f"Constraint sliding '{self.sliding}' is not supported by "
                "surfaceToDeformableSurfacePenalty: only 'small' is implemented. Finite sliding "
                "would require the exact gap gradient and Hessian against a curved quadratic "
                "surface, whose closest-point projection is itself an iterative sub-problem."
            )

        self.searchDistance = configuration.searchDistance

        initialOverlap = configuration.initialOverlap.lower()
        if initialOverlap not in ("pushapart", "adjust"):
            raise ValueError(
                f"Constraint '{name}': initialOverlap '{configuration.initialOverlap}' is not supported. Use "
                "'pushApart' or 'adjust'."
            )
        #: True if an overlap at the first contact search is kept as a stress-free offset of the gap for good
        #: (``initialOverlap=adjust``), False if it is pushed apart (``pushApart``).
        self.adjustsTheInitialOverlap = initialOverlap == "adjust"
        self.initialOverlapRampTime = configuration.initialOverlapRampTime
        if self.initialOverlapRampTime < 0.0:
            raise ValueError("The initial overlap ramp time must not be negative.")
        if self.adjustsTheInitialOverlap and self.initialOverlapRampTime > 0.0:
            raise ValueError(
                f"Constraint '{name}': an adjusted initial overlap is never pushed apart; it has no ramp time "
                "(initialOverlapRampTime is for initialOverlap=pushApart)."
            )
        if self.law.pairsOnce and (self.adjustsTheInitialOverlap or self.initialOverlapRampTime > 0.0):
            raise ValueError(
                f"Constraint '{name}': a law that pairs once (type={self.law.name}) keeps the gap or overlap of its "
                "points at the pairing as the state at rest; initialOverlap and initialOverlapRampTime are for laws "
                "that pair anew in every search."
            )
        # The time of the first contact search, from which the initial overlap is offset; None before it, and
        # without an offset (an overlap pushed apart at once).
        self._initialOverlapTime = None

        refusePointsMadeForAnotherKindOfModel(contactPoints, model, name)

        #: The scalar fields the tie holds equal across the interface besides the displacement, each with the
        #: coefficient :math:`D` of its gradient term and the factor :math:`\\beta` of its penalty per unit area
        #: :math:`\\beta D / h` (see :ref:`a nonlocal field across the tie <contact-tie-fields>`), in the order of
        #: their parts of the block.
        self.tiedFields = configuration.tiedFields
        self._checkTiedFields()

        self.slave = contactPoints
        # The energy friction has dissipated up to the last accepted state (see dissipatedEnergy).
        self._dissipatedEnergy = 0.0
        self._boundaryCrossingReported = False
        self._buildMaster(masterSurface)
        self._resetContactPoints()
        self._resetPairing()

        self.journal.message(
            f"contact '{self.name}': {self.slave.describe()}, {len(self.facetElements)} master facets, "
            f"sliding={self.sliding}, type={self.law.name}",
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
        """Build this constraint from a parsed ``*constraint`` definition, with the contact points the option
        ``contactPoints`` chooses on the slave surface. See
        :class:`~edelweissfe.constraints.base.constraintbase.ConstraintBase` for why this is
        separate from ``__init__``."""
        configuration = buildSchemaFromOptions(cls.schema, definition, subKeywordOptions)
        return cls(
            name,
            model,
            contactPointsOfTheSlaveSurface(configuration, model, name),
            model.elementSets[configuration.masterSurface],
            journal,
            configuration=configuration,
        )

    def _checkTiedFields(self):
        """Refuse tied fields the tie cannot hold: each must be a scalar field
        (:data:`~edelweissfe.config.phenomena.phenomena`) other than the displacement, which the tie always ties, named
        once, with a positive coefficient :math:`D` and a positive factor :math:`\\beta`; and only a law that pairs
        once ties them (see :ref:`a nonlocal field across the tie <contact-tie-fields>`).

        Raises
        ------
        ValueError
            If a tied field is refused.
        """

        def refuse(tiedField: TiedFieldSchema, why: str):
            raise ValueError(f"Constraint '{self.name}': >>tiedField, field={tiedField.field}: {why}.")

        scalarFields = sorted(field for field, kind in phenomena.items() if kind == "scalar")
        named = set()
        for tiedField in self.tiedFields:
            if tiedField.field == "displacement":
                refuse(
                    tiedField, "the displacement is always tied; >>tiedField names the scalar fields tied besides it"
                )
            if phenomena.get(tiedField.field) != "scalar":
                refuse(tiedField, f"not a scalar field; the scalar fields are {', '.join(scalarFields)}")
            if tiedField.field in named:
                refuse(tiedField, "the field is named in two >>tiedField blocks")
            if not tiedField.gradientCoefficient > 0.0:
                refuse(
                    tiedField,
                    "gradientCoefficient must be positive: a field without a gradient term has no flux to carry across "
                    "the tie",
                )
            if not tiedField.penaltyFactor > 0.0:
                refuse(tiedField, "penaltyFactor must be positive")
            if not self.law.pairsOnce:
                refuse(tiedField, f"only a tie (type=tied) ties scalar fields; type={self.law.name} touches")
            named.add(tiedField.field)

    def _buildMaster(self, masterSurface: ElementSet):
        """Build (or rebuild) everything cached about the master surface: its facets and their parent faces, the
        master nodes, each once, and the facets as rows of indices into them.

        Parameters
        ----------
        masterSurface
            The element set of master contact facets.
        """

        self.facetElements = list(masterSurface)

        checkFacetsCarryParentFaces(self.facetElements, "master", self._masterSurfaceSetName, self.name)

        parentFaceTypes = {facet.parentFaceType for facet in self.facetElements}
        if len(parentFaceTypes) > 1:
            raise ValueError(
                f"Constraint '{self.name}': the master surface '{self._masterSurfaceSetName}' mixes parent faces "
                f"{sorted(parentFaceTypes)}; a single element type is required."
            )
        self._masterParentFaceType = parentFaceTypes.pop() if parentFaceTypes else None

        masterParentNodes = {node for facet in self.facetElements for node in facet.parentFaceNodes}
        if not masterParentNodes.isdisjoint(self.slave.finiteElementNodes()):
            raise ValueError(
                f"Constraint '{self.name}': the contact points and the master surface "
                f"'{self._masterSurfaceSetName}' share nodes -- self-contact is not supported."
            )

        indexOfMasterNode = {}
        for facet in self.facetElements:
            for node in facet.nodes:
                indexOfMasterNode.setdefault(node, len(indexOfMasterNode))
        self._masterNodes = list(indexOfMasterNode)
        self._referenceCoordinatesOfMasterNodes = np.array([node.coordinates for node in self._masterNodes])
        self._masterNodesOfFacet = np.array(
            [[indexOfMasterNode[node] for node in facet.nodes] for facet in self.facetElements], dtype=np.intp
        ).reshape((len(self.facetElements), self.nDim))
        self._masterFacets = FacetedSurface(self._masterNodesOfFacet)

        self._vertexParametricCoordsOfFacet = np.array([facet.vertexParametricCoords for facet in self.facetElements])
        self._masterParentRefCoords = np.array(
            [[node.coordinates for node in facet.parentFaceNodes] for facet in self.facetElements]
        )
        self.nMasterParentNodes = self._masterParentRefCoords.shape[1] if self.facetElements else 0
        # The size h of each master face, in the penalty of a tied scalar field (see :ref:`a nonlocal field across the
        # tie <contact-tie-fields>`).
        self._sizesOfMasterFaces = (
            sizesOfParentFaces(self._masterParentFaceType, self._masterParentRefCoords)
            if self.facetElements
            else np.zeros(0)
        )

    def _resetContactPoints(self):
        """Size what the pairing learns about each contact point for the current contact points, which have not been
        searched yet: their states and the offsets of an initial overlap. It belongs to the points, so a new mesh of
        the master keeps it (see :ref:`contact-one-constraint`)."""

        nPoints = self.slave.nPoints

        self._stateOfPoint = np.full(nPoints, ContactState.FREE, dtype=np.int8)
        self._searchedBefore = False
        self._deepestEntryReported = 0.0

        # The overlap of each point at the first contact search (zero or negative), recorded if it is not pushed apart
        # at once: the gap does not count it, for good (adjusted) or until the ramp has fed it in (pushed apart).
        self._initialOverlap = np.zeros(nPoints)

        # For a law that pairs once: the displacement of each point from rest at the last accepted state (zero for a
        # point not tied), promoted in acceptLastState; and the tie a new mesh handed on to the points, until the next
        # update of the connectivity ties them by it (see :ref:`contact-tie`).
        self._displacementsFromRestAtTheLastAcceptedState = np.zeros((nPoints, self.nDim))
        self._tieHandedOver = None

    def _resetPairing(self):
        """Unpair every contact point from the master: no facet, no frozen projection, no resting offset, nothing
        located."""

        nPoints = self.slave.nPoints

        # The frozen projection, refreshed in every update of the connectivity: the assigned master facet (-1 if
        # none), the parent face shape functions of the closest point within that facet's parent face, and the
        # facet's unit normal.
        self._assignedFacetIdx = np.full(nPoints, -1, dtype=np.intp)
        self._frozenMasterShapeFunctions = np.zeros((nPoints, self.nMasterParentNodes))
        self._frozenNormals = np.zeros((nPoints, self.nDim))

        # Where each point rests relative to the master point it is paired with: zero for a law that pairs anew in
        # every search (the point rests on its master point), the vector from its master point to it at the pairing
        # for a law that pairs once, the one to its stick point for a law that keeps stick points (friction).
        self._restingOffset = np.zeros((nPoints, self.nDim))
        # For a law that keeps stick points: the coordinates of the facet of each point when it was paired, from which
        # the next update tells how its stick point has moved with the master.
        self._facetsAtThePairing = np.zeros((nPoints, self.nDim, self.nDim))
        # Whether the frozen projections are on the master as it is: not after a new mesh, until the next update pairs
        # the points.
        self._projectionsOnTheMaster = False

        # The gap of every point at the last evaluation, as the law sees it, for output.
        self._gapCurrent = np.zeros(nPoints)

        self._locatePairedPoints()
        self._lastReportedActivity = None

    @property
    def nodes(self) -> list:
        return self._nodes * (1 + len(self.tiedFields))

    @property
    def fields(self) -> list:
        return [
            [field]
            for field in ["displacement"] + [tiedField.field for tiedField in self.tiedFields]
            for _ in range(len(self._nodes))
        ]

    @property
    def nDof(self) -> int:
        return (self.nDim + len(self.tiedFields)) * len(self._nodes)

    @property
    def nPoints(self) -> int:
        """The number of contact points."""
        return self.slave.nPoints

    @property
    def slaveSurfaceNodes(self) -> list:
        """The nodes of an FE slave surface, see
        :attr:`~edelweissfe.constraints.base.contactpoints.ContactPoints.surfaceNodes`."""
        return self.slave.surfaceNodes

    @property
    def stateOfPoints(self) -> np.ndarray:
        """The :class:`ContactState` of every contact point, as of the last update of the connectivity.

        Returns
        -------
        numpy.ndarray
            The states.
        """

        return self._stateOfPoint

    @property
    def numberOfPointsFoundInside(self) -> int:
        """The number of contact points found inside the master body without having been seen outside of it, which
        get no force (:attr:`ContactState.FOUND_INSIDE`); a point counts until it is seen outside again.

        Returns
        -------
        int
            The number.
        """

        return int(np.count_nonzero(self._stateOfPoint == ContactState.FOUND_INSIDE))

    # --- 1. The gap and the springs: what an evaluation computes at the paired points ---------------------------------

    def _locatePairedPoints(self):
        """Locate the paired points in the block: the nodes their contact points act on (the slave part), then, point
        after point, the parent face nodes of their master facets (the master part). Their frozen projections, and
        where they are relative to their master points at the zero solution of the block (see :ref:`contact-origins`),
        are gathered into arrays, once per update of the connectivity, so that an
        evaluation is a fixed handful of array operations rather than a loop over the points.
        """

        located = np.flatnonzero(self._assignedFacetIdx >= 0)
        self._locatedPoints = located
        self.withinReach = bool(len(located))

        slaveNodes = self.slave.locatePoints(located)
        facets = self._assignedFacetIdx[located]
        masterNodes = [node for f in facets for node in self.facetElements[f].parentFaceNodes]
        self._nodes = slaveNodes + masterNodes
        self._nSlaveNodes = len(slaveNodes)
        self._fieldsInTheBlock = self._tiedFieldsInTheBlock()

        self._masterShapeFunctionsOfLocated = self._frozenMasterShapeFunctions[located]
        self._normalsOfLocated = self._frozenNormals[located]
        self._initialOverlapOfLocated = self._initialOverlap[located]
        self._restingOffsetOfLocated = self._restingOffset[located]
        # Where the points are relative to their master points when the solution of the block is zero: from the
        # origins of the points and the reference configuration of the master, once per location.
        masterReferenceCoordinatesOfLocated = self._masterParentRefCoords[facets].reshape(
            (len(located), self.nMasterParentNodes, self.nDim)
        )
        self._relativePositionsAtZeroSolutionOfLocated = self.slave.originsOfLocatedPoints() - np.einsum(
            "ai,aij->aj", self._masterShapeFunctionsOfLocated, masterReferenceCoordinatesOfLocated
        )
        self._areasOfLocated = self.slave.areas[located]
        # Every tied scalar field: its penalty per unit area beta D / h times the area of each point, and its values at
        # the origins of the points (see :ref:`a nonlocal field across the tie <contact-tie-fields>`), which change only
        # when the points are located anew -- particles, at the configuration of an update.
        self._scalarPenaltyTimesAreaOfLocated = [
            tiedField.penaltyFactor
            * tiedField.gradientCoefficient
            / self._sizesOfMasterFaces[facets]
            * self._areasOfLocated
            for tiedField in self.tiedFields
        ]
        self._valuesAtTheOriginsOfLocated = [
            self.slave.valuesOfAFieldAtTheOriginsOfLocatedPoints(tiedField.field) for tiedField in self.tiedFields
        ]
        # For a law that pairs once: the displacements from rest of the located points at the last evaluation, which
        # acceptLastState promotes; none yet at these points.
        self._displacementsFromRestOfLocatedAtTheLastEvaluation = None
        # For a law that keeps stick points: the slips of the located points at the last evaluation, which
        # acceptLastState adds to their stick points; none yet at these points.
        self._slipsOfLocatedAtTheLastEvaluation = None
        self._blockSizes = None
        # The springs of the last evaluation, at these located points: what the outputs report.
        self._springs = []

    def _tiedFieldsInTheBlock(self) -> list[TiedFieldInTheBlock]:
        """Where the displacement and each tied scalar field sit in the block, for the nodes as located now.

        Returns
        -------
        list[TiedFieldInTheBlock]
            The displacement first, then the tied scalar fields in their order.
        """

        nNodes, nLocated = len(self._nodes), len(self._locatedPoints)
        fieldsInTheBlock, start = [], 0
        for index, nComponents in enumerate([self.nDim] + [1] * len(self.tiedFields)):
            endOfTheSlave = start + nComponents * self._nSlaveNodes
            fieldsInTheBlock.append(
                TiedFieldInTheBlock(
                    nComponents,
                    slice(start, endOfTheSlave),
                    slice(endOfTheSlave, start + nComponents * nNodes),
                    index * nLocated,
                )
            )
            start += nComponents * nNodes
        return fieldsInTheBlock

    def _activeBlockSizes(self) -> list[int]:
        """The DOF count of each dense block (per tied field and located contact point), in assembly order; cached per update of the
        connectivity, since the implicit path asks for it twice per evaluation."""

        if self._blockSizes is None:
            self._blockSizes = [len(dofs) for dofs in self._dofsOfLocatedPoints()]
        return self._blockSizes

    def _dofsOfLocatedPoints(self) -> list[np.ndarray]:
        """Per tied field and located point, in the order of the dense blocks of the tangent, the point's degrees of
        freedom of the field in the block: those of its slave nodes, then those of the parent face nodes of its master
        facet."""

        nodesOfLocated = [self.slave.interpolationOfLocatedPoint(k)[0] for k in range(len(self._locatedPoints))]
        dofs = []
        for field in self._fieldsInTheBlock:
            nMasterDof = self.nMasterParentNodes * field.nComponents
            dofs += [
                np.concatenate(
                    (
                        field.slave.start + dofsOfNodes(nodes, field.nComponents),
                        field.master.start + k * nMasterDof + np.arange(nMasterDof),
                    )
                )
                for k, nodes in enumerate(nodesOfLocated)
            ]
        return dofs

    def localEntriesOfBlock(self) -> tuple[np.ndarray, np.ndarray]:
        """One dense block per tied field and located contact point, row by row, over its slave and master DOFs."""
        return localEntriesOfSubBlocks([(dofs, dofs) for dofs in self._dofsOfLocatedPoints()])

    def shapeBlock(self, values: np.ndarray) -> ContactStiffnessView:
        return ContactStiffnessView(values, self._activeBlockSizes())

    def computeKernels(
        self,
        U_np: np.ndarray,
        dU: np.ndarray,
        P: np.ndarray,
        K: ContactStiffnessView | None,
        timeStep: TimeStep,
    ):
        """Add the residual contribution of the penalty springs at the located points, and the tangent unless ``K``
        is None.

        All located points are evaluated at once: their displacements from rest, from the origins
        (:meth:`_displacementsFromRestOfLocatedPoints`), the springs the law puts there
        (:meth:`_springsOfLocatedPoints`: the contact's one along :math:`\\bar{n}` at every closed point, the tie's one
        along every axis at every point, the tangential ones of friction at every closed point), and the forces of the
        springs on the nodes (:meth:`_addForcesOfSprings`); then the springs of every tied scalar field
        (:meth:`_springsOfATiedScalarField`). Kept are the springs, for the outputs, and what :meth:`acceptLastState`
        promotes if this is the evaluation at the accepted configuration: the displacements from rest of a law that
        pairs once, the slips of a law that keeps stick points.
        """

        self._springs = []
        located = self._locatedPoints
        if not len(located):
            return

        displacementsFromRest = self._displacementsFromRestOfLocatedPoints(U_np, dU)
        gaps, springs, slips = self._springsOfLocatedPoints(displacementsFromRest, timeStep)
        for spring in springs:
            self._addForcesOfSprings(P, K, spring, self._fieldsInTheBlock[0])
        for index, field in enumerate(self._fieldsInTheBlock[1:]):
            for spring in self._springsOfATiedScalarField(index, U_np, dU):
                self._addForcesOfSprings(P, K, spring, field)

        # What the outputs report.
        self._springs = springs
        self._gapCurrent[located] = gaps
        # What the acceptance of the increment promotes, if this is the evaluation at the accepted configuration.
        if self.law.pairsOnce:
            self._displacementsFromRestOfLocatedAtTheLastEvaluation = displacementsFromRest
        if self.law.keepsStickPoints:
            self._slipsOfLocatedAtTheLastEvaluation = slips

    def acceptLastState(self):
        """Promote what the last evaluation, the one at the accepted configuration (see
        :meth:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.acceptLastState`), changed of the state of
        the points, which a checkpoint holds. For a law that pairs once, the displacements from rest, which a new mesh
        hands on (see :ref:`contact-tie`). For a law that keeps stick points, the slips, which move the stick points,
        and on which the springs do the work :attr:`dissipatedEnergy` (see :ref:`contact-friction`). An iterate, or an
        increment that is cut back, is never promoted."""

        if self._displacementsFromRestOfLocatedAtTheLastEvaluation is not None:
            self._displacementsFromRestAtTheLastAcceptedState[self._locatedPoints] = (
                self._displacementsFromRestOfLocatedAtTheLastEvaluation
            )
        if self._slipsOfLocatedAtTheLastEvaluation is not None:
            slips, self._slipsOfLocatedAtTheLastEvaluation = self._slipsOfLocatedAtTheLastEvaluation, None
            self._dissipatedEnergy += float(rowDot(self._springForcesOfLocatedPoints(), slips).sum())
            self._restingOffset[self._locatedPoints] += slips
            self._restingOffsetOfLocated = self._restingOffset[self._locatedPoints]

    def _displacementsFromRestOfLocatedPoints(self, U_np: np.ndarray, dU: np.ndarray) -> np.ndarray:
        """The displacements of the located points from where they rest,
        :math:`\\boldsymbol{d} = \\boldsymbol{x}_p - N^m \\cdot x^m - \\boldsymbol{r}_0`, told from the origins (see :ref:`contact-origins`): the displacement from rest
        at the zero solution of the block, the same in every evaluation until the
        points are located anew, plus the difference of the displacements of the points and of their master points
        (:meth:`_changesRelativeToTheMasterPointsOfLocatedPoints`). The resting offset :math:`\\boldsymbol{r}_0` is
        zero for contact, where a contact point rests on its master point; where the point was tied for a law that
        pairs once; and its stick point for a law that keeps one (friction, :ref:`contact-friction`).

        Parameters
        ----------
        U_np
            The solution of the constraint's block.
        dU
            The increment of the constraint's block.

        Returns
        -------
        numpy.ndarray
            The displacements from rest, (nLocated, nDim).
        """

        displacementsFromRestAtZeroSolution = (
            self._relativePositionsAtZeroSolutionOfLocated - self._restingOffsetOfLocated
        )
        return displacementsFromRestAtZeroSolution + self._changesRelativeToTheMasterPointsOfLocatedPoints(
            self._fieldsInTheBlock[0], U_np, dU
        )

    def _changesRelativeToTheMasterPointsOfLocatedPoints(
        self, field: TiedFieldInTheBlock, U_np: np.ndarray, dU: np.ndarray
    ) -> np.ndarray:
        """How far a field the constraint acts on has changed at the located points relative to their master points
        since the zero solution of the block: :math:`c \\cdot \\boldsymbol{u} - N^m \\cdot U^m`, the changes of the
        field at the points from their origins less its values at their master points, which carry the total and ride
        the *curved* parent surfaces (see the class docstring on why the master point must not be taken on the flat
        facet instead). For the displacement, the relative displacements; for a tied scalar field, its jump less the
        value at the origins of the points (see :ref:`a nonlocal field across the tie <contact-tie-fields>`).

        Parameters
        ----------
        field
            The field, where it sits in the block: the displacement or a tied scalar field.
        U_np
            The solution of the constraint's block.
        dU
            The increment of the constraint's block.

        Returns
        -------
        numpy.ndarray
            The relative changes, (nLocated, nComponents).
        """

        changesOfPoints = self.slave.changesFromTheOriginsOfLocatedPoints(
            U_np[field.slave], dU[field.slave], field.nComponents
        )
        valuesOfMasterPoints = np.einsum(
            "ai,aij->aj",
            self._masterShapeFunctionsOfLocated,
            U_np[field.master].reshape((len(self._locatedPoints), self.nMasterParentNodes, field.nComponents)),
        )
        return changesOfPoints - valuesOfMasterPoints

    def _springsOfATiedScalarField(self, index: int, U_np: np.ndarray, dU: np.ndarray) -> list[PenaltySprings]:
        """The springs that hold a tied scalar field across the tie: one at every located point, along the
        one component of the field, stretched by the jump of the field, :math:`[\\bar{N}] = \\bar{N}^0_p + c \\cdot
        \\bar{\\boldsymbol{n}} - N^m \\cdot \\bar{\\boldsymbol{n}}^m` -- its value at the origin of the point plus
        its change relative to the master point (:meth:`_changesRelativeToTheMasterPointsOfLocatedPoints`) --, of the
        stiffness :math:`\\kappa A_p`, :math:`\\kappa = \\beta D / h` with the coefficient :math:`D` of the field's
        gradient term (see :ref:`a nonlocal field across the tie <contact-tie-fields>`).

        Parameters
        ----------
        index
            The index of the field in :attr:`tiedFields`.
        U_np
            The solution of the constraint's block.
        dU
            The increment of the constraint's block.

        Returns
        -------
        list[PenaltySprings]
            The springs.
        """

        field = self._fieldsInTheBlock[1 + index]
        changes = self._changesRelativeToTheMasterPointsOfLocatedPoints(field, U_np, dU)
        jumps = self._valuesAtTheOriginsOfLocated[index][:, None] + changes
        alongTheField = np.ones_like(jumps)
        return [
            PenaltySprings.linear(
                np.arange(len(jumps)), alongTheField, self._scalarPenaltyTimesAreaOfLocated[index], jumps[:, 0]
            )
        ]

    def _springsOfLocatedPoints(
        self, displacementsFromRest: np.ndarray, timeStep: TimeStep | None, smallestGaps: np.ndarray | None = None
    ) -> tuple[np.ndarray, list[PenaltySprings], np.ndarray]:
        """The penalty springs the law puts at the located points, from their displacements from rest, and the slips
        of their stick points (zero but for a law that keeps stick points).

        What the constraint gives the law is the same for every law (:ref:`contact-law`): the area of each point,
        its frozen normal :math:`\\bar{n}`, its displacement from rest :math:`\\boldsymbol{d}`, and its gap
        :math:`g = \\bar{n} \\cdot \\boldsymbol{d}`, less the part of the initial overlap it does not count
        (:meth:`_gapsOfLocatedPoints`). Every one of them is affine in the displacements with a constant gradient, so
        the tangent is that of the springs alone.

        The force (:meth:`_addForcesOfSprings`), the bound of the stiffness
        (:meth:`addBoundOfAbsoluteStiffnessTimes`) and the outputs go through the same springs. The bound over the next
        increment gives the law the smallest gap of each point within it
        (:func:`~edelweissfe.constraints.base.penaltysprings.smallestGapsWithin`).

        Parameters
        ----------
        displacementsFromRest
            The displacements of the located points from rest, see :meth:`_displacementsFromRestOfLocatedPoints`.
        timeStep
            The time step of the evaluation, for the ramp of an initial overlap.
        smallestGaps
            The smallest gaps of the located points within the next increment, for the bound over it, which the law
            sees instead of those of ``displacementsFromRest``; None for the state now.

        Returns
        -------
        tuple
            The gaps the law sees (nLocated) of the located points, the springs, and the slips of the stick points,
            (nLocated, nDim).
        """

        gaps = self._gapsOfLocatedPoints(displacementsFromRest, timeStep) if smallestGaps is None else smallestGaps
        springs, slips = self.law.springsAndSlips(
            self._areasOfLocated, gaps, self._normalsOfLocated, displacementsFromRest
        )
        return gaps, springs, slips

    def _gapsOfLocatedPointsAt(self, U_np: np.ndarray, dU: np.ndarray, timeStep: TimeStep | None) -> np.ndarray:
        """The gaps of the located points as the law sees them at a state (:meth:`_gapsOfLocatedPoints`).

        Parameters
        ----------
        U_np
            The solution of the constraint's block.
        dU
            The increment of the constraint's block.
        timeStep
            The time step of the state.

        Returns
        -------
        numpy.ndarray
            The gaps.
        """

        return self._gapsOfLocatedPoints(self._displacementsFromRestOfLocatedPoints(U_np, dU), timeStep)

    def _gapsOfLocatedPoints(self, displacementsFromRest: np.ndarray, timeStep: TimeStep | None) -> np.ndarray:
        """The gaps of the located points as the law sees them: :math:`g = \\bar{n} \\cdot \\boldsymbol{d}`, less the
        part of the initial overlap not counted at the time of ``timeStep`` -- all of an adjusted one, the part of one
        pushed apart over a ramp time that the ramp has not fed in yet (see :ref:`contact-initial-overlap`).

        Parameters
        ----------
        displacementsFromRest
            The displacements of the located points from rest, see :meth:`_springsOfLocatedPoints`.
        timeStep
            The time step of the evaluation.

        Returns
        -------
        numpy.ndarray
            The gaps.
        """

        gaps = np.einsum("aj,aj->a", self._normalsOfLocated, displacementsFromRest)
        uncountedFraction = self._uncountedFractionOfInitialOverlapAt(timeStep)
        if uncountedFraction:
            gaps = gaps - uncountedFraction * self._initialOverlapOfLocated
        return gaps

    def _addForcesOfSprings(
        self, P: np.ndarray, K: ContactStiffnessView | None, springs: PenaltySprings, field: TiedFieldInTheBlock
    ):
        """Add the residual contribution of penalty springs at located points, each along a unit direction
        :math:`\\bar{n}` of the components of a field (the normal of a contact point, an axis of a tie, the one
        component of a tied scalar field), and their tangent unless ``K`` is None.

        The residual contribution is the negative of the force on the nodes, :math:`f\\, w` with
        :math:`w = [c, -N^m] \\otimes \\bar{n}`: the contact points distribute their part with their interpolation
        vectors, the master facets theirs with their parent face shape functions. The tangent is
        :math:`\\mathrm{d}f/\\mathrm{d}g \\; w \\otimes w`, and for coupled springs (friction that slips)
        :math:`k^c\\, w \\otimes w^c` besides, with :math:`w^c = [c, -N^m] \\otimes \\bar{n}^c`
        (:attr:`~edelweissfe.constraints.base.penaltysprings.PenaltySprings.couplingStiffness`).

        Parameters
        ----------
        P
            The residual contribution of the constraint; augmented.
        K
            The tangent of the constraint, one dense block per tied field and located point; augmented. None on the
            explicit path.
        springs
            The springs, see :meth:`_springsOfLocatedPoints` and :meth:`_springsOfATiedScalarField`.
        field
            The field the springs act on, where it sits in the block.
        """

        points, directions, forces, stiffness = springs.points, springs.directions, springs.forces, springs.stiffness
        self.slave.addForceResidual(P[field.slave], points, forces, directions)
        wMaster = ((-self._masterShapeFunctionsOfLocated[points])[:, :, None] * directions[:, None, :]).reshape(
            (len(points), -1)
        )
        P[field.master].reshape((len(self._locatedPoints), -1))[points] += forces[:, None] * wMaster

        if K is not None:
            # The tangent is only requested by the implicit path: one dense block per located point and field.
            for i, k in enumerate(points):
                slaveInterpolation = self.slave.interpolationOfLocatedPoint(k)[1]
                coefficients = np.concatenate((slaveInterpolation, -self._masterShapeFunctionsOfLocated[k]))
                w = np.outer(coefficients, directions[i]).ravel()
                K.blocks[field.firstBlock + k] += stiffness[i] * np.outer(w, w)
                if springs.couplingStiffness is not None:
                    wCoupled = np.outer(coefficients, springs.coupledDirections[i]).ravel()
                    K.blocks[field.firstBlock + k] += springs.couplingStiffness[i] * np.outer(w, wCoupled)

    def _sumOverTheSprings(self, termOfSprings) -> np.ndarray:
        """The sum of a vector over the springs of the last evaluation; zero without a spring.

        Parameters
        ----------
        termOfSprings
            The vector of one set of springs, a function of the :class:`PenaltySprings`.

        Returns
        -------
        numpy.ndarray
            The sum, (nDim).
        """

        terms = [termOfSprings(springs) for springs in self._springs]
        return sum(terms[1:], start=terms[0]) if terms else np.zeros(self.nDim)

    def _springForcesOfLocatedPoints(self) -> np.ndarray:
        """The force of the springs at each located point at the last evaluation, :math:`\\sum_s f_s
        \\boldsymbol{n}_s` over its springs: :math:`f_n \\bar{n}` of a closed contact point, :math:`k A_p
        \\boldsymbol{d}` of a tied one. The force on the point is its negative.

        Returns
        -------
        numpy.ndarray
            The forces, (nLocated, nDim).
        """

        forces = np.zeros((len(self._locatedPoints), self.nDim))
        for springs in self._springs:
            forces[springs.points] += springs.forces[:, None] * springs.directions
        return forces

    def _normalForcesOfPoints(self) -> np.ndarray:
        """The normal force of every contact point at the last evaluation: the component of the force of its springs
        along its frozen normal, negative in compression; zero where a point has no spring.

        Returns
        -------
        numpy.ndarray
            The normal forces, (nPoints).
        """

        normalForces = np.zeros(self.nPoints)
        normalForces[self._locatedPoints] = np.einsum(
            "aj,aj->a", self._normalsOfLocated, self._springForcesOfLocatedPoints()
        )
        return normalForces

    def _locatedPointsWithSprings(self) -> np.ndarray:
        """The located points with a spring at the last evaluation (indices into the located points), each once.

        Returns
        -------
        numpy.ndarray
            The points, ascending.
        """

        return np.unique(np.concatenate([springs.points for springs in self._springs] + [np.zeros(0, dtype=np.intp)]))

    @property
    def totalNormalForce(self) -> float:
        """The sum of the normal forces of the contact points at the last evaluation (see :meth:`getNormalPressures`),
        negative in compression.

        Returns
        -------
        float
            The force.
        """

        return float(self._normalForcesOfPoints().sum())

    @property
    def contactForceOnSlave(self) -> np.ndarray:
        """The resultant force of the springs on the contact points at the last evaluation, :math:`-\\sum f\\,
        \\boldsymbol{n}` over the springs.

        Returns
        -------
        numpy.ndarray
            The force.
        """

        return -self._sumOverTheSprings(lambda springs: (springs.forces[:, None] * springs.directions).sum(axis=0))

    @property
    def contactForceOnMaster(self) -> np.ndarray:
        """The resultant force of the springs on the master nodes at the last evaluation, the sum of the nodal forces
        :math:`f N^m_a \\boldsymbol{n}` over the springs; equal and opposite to :attr:`contactForceOnSlave` to
        round-off, since the parent face shape functions sum to one.

        Returns
        -------
        numpy.ndarray
            The force.
        """

        def onTheMaster(springs: PenaltySprings) -> np.ndarray:
            sumOfNm = self._masterShapeFunctionsOfLocated[springs.points].sum(axis=1)
            return ((springs.forces * sumOfNm)[:, None] * springs.directions).sum(axis=0)

        return self._sumOverTheSprings(onTheMaster)

    @property
    def penaltyEnergy(self) -> float:
        """The energy stored in the springs at the last evaluation, for an energy balance.

        Returns
        -------
        float
            The energy.
        """

        return float(sum(springs.energies.sum() for springs in self._springs))

    @property
    def dissipatedEnergy(self) -> float:
        """The energy friction has dissipated up to the last accepted state, :math:`\\sum \\mu |f_n|\\, \\Delta s` over
        the accepted increments (:ref:`contact-friction`); zero without friction.

        Returns
        -------
        float
            The energy.
        """

        return self._dissipatedEnergy

    @property
    def deepestPenetration(self) -> float:
        """The largest penetration of a contact point with a spring at the last evaluation, a positive length,
        measured as the law sees it (beyond an adjusted initial overlap); zero without one.

        Returns
        -------
        float
            The penetration.
        """

        points = self._locatedPoints[self._locatedPointsWithSprings()]
        return float(-self._gapCurrent[points].min()) if len(points) else 0.0

    @property
    def numberOfPointsWithASpring(self) -> int:
        """The number of contact points with a spring at the last evaluation: those that carried a force, the closed
        points of the contact law, every tied point of the tie. Not the points :attr:`ContactState.IN_CONTACT`: a point
        in contact at rest on an adjusted initial overlap has no spring.

        Returns
        -------
        int
            The number.
        """

        return len(self._locatedPointsWithSprings())

    def getNormalPressures(self) -> np.ndarray:
        """The current normal contact pressures (positive in compression), one per contact point: the normal force of
        its springs per unit of its area.

        Ordered like the contact points: for quadrature points, by slave facet and, within a facet, by quadrature
        point -- *not* by node, unlike the node-based constraint's accessor of the same name. A ``fromExpression``
        field output reading this therefore cannot be tied to a node set; use a reduction (``np.max``, ``np.mean``,
        ...) or :meth:`getSlaveNodalNormalForces` instead.
        """

        return self.slave.normalPressures(self._normalForcesOfPoints())

    def getTractions(self) -> np.ndarray:
        """The traction on each contact point at the last evaluation: the force of its springs on it per unit of the
        area it stands for, :math:`-\\sum f\\, \\boldsymbol{n} / A_p` -- :math:`-f_n \\bar{n} / A_p` in contact,
        :math:`-k \\boldsymbol{d}` in a tie --, with its normal and its tangential part; zero where a point has no
        spring or no area. Ordered like :meth:`getNormalPressures`.

        Returns
        -------
        numpy.ndarray
            The tractions, (nPoints, nDim).
        """

        forces = np.zeros((self.nPoints, self.nDim))
        forces[self._locatedPoints] = -self._springForcesOfLocatedPoints()
        return self.slave.perArea(forces)

    def getGaps(self) -> np.ndarray:
        """The current gap at each contact point (negative when penetrating) as the law sees it: along the normal
        frozen at the pairing, from where the point rests, less an initial overlap it does not count; ordered like
        :meth:`getNormalPressures`. For a tie, the normal part of the displacement from rest.

        A point with no assigned master facet reports 0, not a stale value from when it last had
        one -- see :meth:`_assignMasterFacets`. Returned as a copy, so a caller cannot change the state of the
        constraint.
        """

        return self._gapCurrent.copy()

    def getSlaveNodalNormalForces(self) -> np.ndarray:
        """The normal component of the contact force delivered to each slave surface node, for contact points on a
        slave surface of finite elements.

        Positive means pushed along the master's outward normal, i.e. repelled; **negative means
        pulled**, which is exactly the tensile corner load a serendipity face requires and a
        node-based scheme cannot produce. This is the accessor that demonstrates the formulation
        works, and the one a patch test should assert on.

        Ordered like the surface element generator's ``<prefix>_nodes`` node set of the slave
        surface (see :attr:`slaveSurfaceNodes`), so a ``fromExpression`` output over that set lines
        up. A parent-face node that is not itself a facet node -- possible only with
        ``triangulation=corner``, where the facets keep no midside nodes -- receives contact force
        but has no slot in that set, and is omitted here; use ``triangulation=midside`` for a
        complete picture.
        """

        return self.slave.nodalNormalForces(self._normalForcesOfPoints())

    # --- 2. The pairing: the master facet of every contact point, at every update of the connectivity -----------------

    def updateConnectivity(self, model: FEModel) -> bool:
        """Pair the contact points with the master surface at the configuration of the model, freeze their
        projections, and locate the paired points in the block (see :ref:`contact-one-constraint`). A law that pairs
        once pairs at the first update (:meth:`_tieAtTheFirstUpdate`), and after a new
        mesh by the tie it hands on (:meth:`_tieAgainAfterANewMesh`); see :ref:`contact-tie`.

        Called once per increment by the solver, before the discrete system is (re)built. The
        candidate search runs on the *flat* master facets, which keeps it robust; what is frozen from it is the
        parametric location of the closest point within the facet's *parent* face, from which the parent-face
        shape functions -- the ones that may go negative at a corner -- are evaluated. Which points are paired follows
        from their states (:meth:`_statesOfPoints`).

        Parameters
        ----------
        model
            The model, whose node field ``displacement`` places the master surface.

        Returns
        -------
        bool
            True if the nodes of the constraint changed.
        """

        if self.law.pairsOnce:
            if self._tieHandedOver is not None:
                return self._tieAgainAfterANewMesh(model)
            if not self._searchedBefore:
                return self._tieAtTheFirstUpdate(model)
            # A tied point stays with its master point; it is only located anew, for a kind of contact point whose
            # nodes change as it moves.
            return self._assignMasterFacets(self._assignedFacetIdx)

        coordinatesOfPoint = self.slave.currentPointCoordinates(model)
        coordinatesOfFacet, normalOfFacet, features = self._masterFacetsInTheConfigurationOf(model)
        facetCoords = list(coordinatesOfFacet)

        if self.law.keepsStickPoints:
            stickPoints = self._stickPointsInTheConfigurationOf(model, coordinatesOfPoint, coordinatesOfFacet)

        previousState = self._stateOfPoint
        firstSearch = not self._searchedBefore
        wasInContact = previousState == ContactState.IN_CONTACT

        # A point in contact looks for its closest facet however deep it is, and so does every point at the first
        # update, so that an overlap deeper than the search distance is found; every other point looks within the
        # search distance.
        searchedAtAnyDepth = wasInContact | firstSearch
        candidatesOfPoint = [None] * self.nPoints
        facetSearch = FacetSearch(facetCoords)
        for points, searchDistance in (
            (np.flatnonzero(searchedAtAnyDepth), None),
            (np.flatnonzero(~searchedAtAnyDepth), self.searchDistance),
        ):
            if len(points):
                for point, candidates in zip(
                    points, facetSearch.closestFacetCandidates(coordinatesOfPoint[points], searchDistance)
                ):
                    candidatesOfPoint[point] = candidates
        closestFacet, weights, distance = closestFacets(coordinatesOfPoint, facetCoords, candidatesOfPoint)

        withinTheSearchDistance = (
            np.ones(self.nPoints, dtype=bool) if self.searchDistance is None else distance <= self.searchDistance
        )
        reached = (closestFacet >= 0) & (searchedAtAnyDepth | withinTheSearchDistance)

        # The gap to the closest facet tells inside from outside, also at the edges and the vertices of a master that
        # is not convex.
        gap = np.zeros(self.nPoints)
        dGap_dPoint = np.zeros((self.nPoints, self.nDim))
        gap[reached], dGap_dPoint[reached] = self._masterFacets.gapsAndGradients(
            coordinatesOfPoint[reached],
            closestFacet[reached],
            weights[reached],
            coordinatesOfFacet,
            normalOfFacet,
            features,
        )
        penetrating = reached & (gap < 0.0)

        # A point in contact is pushed back out the way it came: it slides on over the master surface where that is
        # smooth and around a re-entrant crease, but does not move across a convex crease, onto the side of a corner
        # it is near or the far side of a thin master body.
        previousFacet = self._assignedFacetIdx
        mustStay = np.flatnonzero(penetrating & wasInContact)
        mustStay = mustStay[
            self._masterFacets.acrossAConvexCrease(
                previousFacet[mustStay], closestFacet[mustStay], coordinatesOfFacet, normalOfFacet
            )
        ]
        if len(mustStay):
            closestFacet[mustStay], weights[mustStay] = self._closestFacetsOnThisSideOfTheConvexCreases(
                coordinatesOfPoint[mustStay],
                previousFacet[mustStay],
                [candidatesOfPoint[point] for point in mustStay],
                coordinatesOfFacet,
                normalOfFacet,
            )
            gap[mustStay], dGap_dPoint[mustStay] = self._masterFacets.gapsAndGradients(
                coordinatesOfPoint[mustStay],
                closestFacet[mustStay],
                weights[mustStay],
                coordinatesOfFacet,
                normalOfFacet,
                features,
            )

        state = self._statesOfPoints(
            coordinatesOfPoint,
            closestFacet,
            weights,
            gap,
            penetrating,
            reached,
            withinTheSearchDistance,
            coordinatesOfFacet,
        )
        self._reportEntriesAndPointsFoundInside(previousState, state, gap, firstSearch)
        self._reportTheFirstCrossingOfTheBoundary(previousState, state, gap)
        self._stateOfPoint = state
        self._searchedBefore = True

        paired = (state == ContactState.APPROACHING) | (state == ContactState.IN_CONTACT)
        newAssignment = np.where(paired, closestFacet, -1)
        pairedFacet = newAssignment[paired]
        self._freezeProjections(paired, pairedFacet, weights[paired], dGap_dPoint[paired])
        hasChanged = self._assignMasterFacets(newAssignment)
        if self.law.keepsStickPoints:
            self._restAtTheStickPoints(stickPoints, coordinatesOfFacet, model)

        offsetsTheInitialOverlap = self.adjustsTheInitialOverlap or self.initialOverlapRampTime > 0.0
        if firstSearch and self._initialOverlapTime is None and offsetsTheInitialOverlap:
            self._recordTheInitialOverlap(model)

        return hasChanged

    def _statesOfPoints(
        self,
        coordinatesOfPoint: np.ndarray,
        closestFacet: np.ndarray,
        weights: np.ndarray,
        gap: np.ndarray,
        penetrating: np.ndarray,
        reached: np.ndarray,
        withinTheSearchDistance: np.ndarray,
        coordinatesOfFacet: np.ndarray,
    ) -> np.ndarray:
        """The :class:`ContactState` of every point in this update, from where it is now and from its state at the
        previous update.

        - A point *over the master* -- over a facet, or over the extension of the master beyond its boundary -- is
          approaching while it is outside and within the search distance. Inside, it is in contact if it was seen
          outside before (approaching, in contact, or beyond the master), and found inside if not. The first update
          takes the bodies as the model gives them: a point within the search distance counts as seen.
        - A point *beyond the extension* is not paired, whatever its gap to the plane of the last facet. Within the
          search distance, and not deeper below that plane than the extension is long, it is beyond the master, which
          counts as seen outside: a point in contact penetrates a little, and still does when it slides off. Deeper, it
          is beside the master body, where the surface does not say what is inside.
        - Every other point is free, or stays found inside if it was: it has not been seen outside.

        A point is seen outside only within the search distance, also where this update has searched it at any depth:
        the next one looks no farther, and repeated at the same configuration it has to give the same states.

        Parameters
        ----------
        coordinatesOfPoint
            The current coordinates of all points.
        closestFacet
            The facet of each point.
        weights
            The weights of its closest point in that facet.
        gap
            Its gap to the facet.
        penetrating
            Whether it lies inside by that gap.
        reached
            Whether the search found a facet for it; the four above hold only for these points.
        withinTheSearchDistance
            Whether its closest facet is within the search distance.
        coordinatesOfFacet
            The current coordinates of all master facets.

        Returns
        -------
        numpy.ndarray
            The states.
        """

        previousState = self._stateOfPoint
        firstSearch = not self._searchedBefore
        wasSeen = (previousState == ContactState.IN_CONTACT) | np.isin(previousState, _statesSeenOutside)
        if firstSearch:
            wasSeen |= withinTheSearchDistance

        beyondTheExtension = np.zeros(self.nPoints, dtype=bool)
        beyondTheExtension[reached] = self._masterFacets.beyondTheExtension(
            coordinatesOfPoint[reached], closestFacet[reached], weights[reached], coordinatesOfFacet
        )
        overTheMaster = reached & ~beyondTheExtension
        beyondTheMaster = beyondTheExtension & withinTheSearchDistance
        beyondTheMaster[beyondTheMaster] = gap[beyondTheMaster] >= -self._masterFacets.extensionLength(
            closestFacet[beyondTheMaster], coordinatesOfFacet
        )

        wasFoundInside = previousState == ContactState.FOUND_INSIDE
        state = np.where(wasFoundInside, ContactState.FOUND_INSIDE, ContactState.FREE).astype(np.int8)
        state[overTheMaster & ~penetrating & withinTheSearchDistance] = ContactState.APPROACHING
        state[beyondTheMaster] = ContactState.BEYOND_THE_MASTER
        state[overTheMaster & penetrating & wasSeen] = ContactState.IN_CONTACT
        state[overTheMaster & penetrating & ~wasSeen] = ContactState.FOUND_INSIDE
        return state

    def _closestFacetsOnThisSideOfTheConvexCreases(
        self,
        coordinatesOfPoints: np.ndarray,
        previousFacets: np.ndarray,
        candidatesOfPoints: list,
        coordinatesOfFacet: np.ndarray,
        normalOfFacet: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The facets of points in contact whose closest facet lies across a convex crease from their facet: each
        point walks over the master, step by step, until its facet no longer changes (see
        :ref:`contact-one-constraint`). A step goes from the facet to the closest of the facets around it (its patch,
        see
        :meth:`~edelweissfe.utils.facetcontactgeometry.FacetedSurface.patchOfFacet`) and of the point's candidates
        that do not lie across a convex crease from it.

        One step is not enough: a point that slid past several turns of the master since the last update reaches, in
        one step, only the facets on this side of the first. It would move on by one more step in every update, also
        in an update repeated at the same configuration -- a resumed step repeats one -- and pair differently from the
        uninterrupted run. At the facet where the walk ends, it pairs the same however often the update is repeated.

        Every step goes to a closer facet (or an equally close one listed earlier), so the walk ends; it is bounded by
        :data:`maximumStepsOfThePairingWalk`, and reaching the bound is reported.

        Parameters
        ----------
        coordinatesOfPoints
            The current coordinates of the points.
        previousFacets
            The facet each point was paired with.
        candidatesOfPoints
            The candidate facets of each point, see
            :meth:`~edelweissfe.utils.facetcontactgeometry.FacetSearch.closestFacetCandidates`.
        coordinatesOfFacet
            The coordinates of all master facets.
        normalOfFacet
            Their unit normals.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            The facet of each point and the weights of its closest point in that facet.
        """

        facetCoords = list(coordinatesOfFacet)
        facets = previousFacets.copy()
        weights = np.zeros((len(facets), coordinatesOfFacet.shape[1]))
        walking = np.arange(len(facets))
        for _ in range(maximumStepsOfThePairingWalk):
            onThisSide = []
            for k in walking:
                candidates = np.union1d(candidatesOfPoints[k], self._masterFacets.patchOfFacet(facets[k])).astype(
                    np.intp
                )
                across = self._masterFacets.acrossAConvexCrease(
                    np.full(len(candidates), facets[k]), candidates, coordinatesOfFacet, normalOfFacet
                )
                onThisSide.append(candidates[~across].tolist())
            nextFacets, weights[walking], _ = closestFacets(coordinatesOfPoints[walking], facetCoords, onThisSide)
            moved = nextFacets != facets[walking]
            facets[walking] = nextFacets
            walking = walking[moved]
            if not len(walking):
                return facets, weights

        self.journal.message(
            f"contact '{self.name}': {len(walking)} contact point(s) still moved on over the master after "
            f"{maximumStepsOfThePairingWalk} steps of the pairing; they keep the facet of the last step, and an update "
            "repeated at this configuration may pair them differently. Update the connectivity more often.",
            self.identification,
            level=1,
        )
        return facets, weights

    def _masterFacetsInTheConfigurationOf(self, model: FEModel) -> tuple[np.ndarray, np.ndarray, dict]:
        """The master facets in the configuration of the model: their coordinates, unit normals, and features (see
        :meth:`~edelweissfe.utils.facetcontactgeometry.FacetedSurface.features`).

        Parameters
        ----------
        model
            The model, whose node field ``displacement`` places the master surface.

        Returns
        -------
        tuple
            The coordinates of the facets (nFacets, nVerticesOfAFacet, nDim), their normals, and their features.
        """

        coordinatesOfFacet = currentNodeCoordinates(self._masterNodes, model, self._referenceCoordinatesOfMasterNodes)[
            self._masterNodesOfFacet
        ]
        normalOfFacet, _ = facetNormalAndMeasure(coordinatesOfFacet)
        return coordinatesOfFacet, normalOfFacet, self._masterFacets.features(coordinatesOfFacet, normalOfFacet)

    def _freezeProjections(self, paired: np.ndarray, facets: np.ndarray, weights: np.ndarray, dGap_dPoint: np.ndarray):
        """Freeze the projections of the paired points, and clear those of the others.

        The clamped barycentric weights locate the closest point in the flat facet; that location is mapped into the
        parent face's parametric space, and the parent face's shape functions are evaluated there. Frozen with them is
        the gradient of the gap with respect to the point, :math:`\\bar{n}`.

        Parameters
        ----------
        paired
            Which points are paired, a mask over all points.
        facets
            The facet of each paired point.
        weights
            The barycentric weights of the closest point of each paired point in its facet.
        dGap_dPoint
            The gradient of the gap of each paired point with respect to the point, a unit vector.
        """

        parametric = np.einsum("pa,pad->pd", weights, self._vertexParametricCoordsOfFacet[facets])
        self._frozenMasterShapeFunctions[:] = 0.0
        self._frozenNormals[:] = 0.0
        if len(facets):
            self._frozenMasterShapeFunctions[paired] = parentFaceShapeFunctions(self._masterParentFaceType, parametric)
            self._frozenNormals[paired] = dGap_dPoint
        self._projectionsOnTheMaster = True

    def _masterPointsInTheConfigurationOf(self, model: FEModel) -> tuple[np.ndarray, np.ndarray]:
        """Where the master points of the paired points are in the configuration of the model: the frozen parent face
        shape functions times the current coordinates of the parent face nodes. Without frozen projections on the
        master as it is (after a new mesh, before the next update), no point counts as paired.

        Parameters
        ----------
        model
            The model, whose node field ``displacement`` places the master surface.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Which points are paired, a mask over all points; and their master points, (nPoints, nDim), zero for the
            others.
        """

        paired = (self._assignedFacetIdx >= 0) & self._projectionsOnTheMaster
        points = np.flatnonzero(paired)
        facets = self._assignedFacetIdx[points]
        parentFaceNodes = [node for facet in facets for node in self.facetElements[facet].parentFaceNodes]
        coordinates = self._masterParentRefCoords[facets] + currentNodeDisplacements(
            parentFaceNodes, model, self.nDim
        ).reshape((len(points), self.nMasterParentNodes, self.nDim))
        masterPoints = np.zeros((self.nPoints, self.nDim))
        masterPoints[points] = np.einsum("ai,aij->aj", self._frozenMasterShapeFunctions[points], coordinates)
        return paired, masterPoints

    def _stickPointsInTheConfigurationOf(
        self, model: FEModel, coordinatesOfPoint: np.ndarray, coordinatesOfFacet: np.ndarray
    ) -> np.ndarray:
        """Where every point sticks in the configuration of the model, before it is paired anew. The stick point of a
        paired point is a point of the master, beside its master point by the resting offset, and moves with its facet
        (:func:`~edelweissfe.utils.facetcontactgeometry.carriedWithTheFacets`). A point that is not paired yet has not
        slid: it sticks where it is.

        Parameters
        ----------
        model
            The model, whose node field ``displacement`` places the master surface.
        coordinatesOfPoint
            The current coordinates of all points.
        coordinatesOfFacet
            The current coordinates of all master facets.

        Returns
        -------
        numpy.ndarray
            The stick points, (nPoints, nDim).
        """

        paired, masterPoints = self._masterPointsInTheConfigurationOf(model)
        stickPoints = coordinatesOfPoint.copy()
        stickPoints[paired] = masterPoints[paired] + carriedWithTheFacets(
            self._restingOffset[paired],
            self._facetsAtThePairing[paired],
            coordinatesOfFacet[self._assignedFacetIdx[paired]],
        )
        return stickPoints

    def _restAtTheStickPoints(self, stickPoints: np.ndarray, coordinatesOfFacet: np.ndarray, model: FEModel):
        """Rest every paired point at its stick point, seen from the master point it is paired with now: its resting
        offset is the tangential part of the way from there to the stick point, :math:`\\boldsymbol{r}_0 =
        (\\boldsymbol{I} - \\bar{\\boldsymbol{n}} \\otimes \\bar{\\boldsymbol{n}})\\, (\\boldsymbol{x}_s -
        \\boldsymbol{x}^m)`, so that its gap is the one of the new pairing (see :ref:`contact-friction`).

        Parameters
        ----------
        stickPoints
            Where the points stick (:meth:`_stickPointsInTheConfigurationOf`).
        coordinatesOfFacet
            The current coordinates of all master facets.
        model
            The model, whose node field ``displacement`` places the master surface.
        """

        paired, masterPoints = self._masterPointsInTheConfigurationOf(model)
        offsets, normals = stickPoints[paired] - masterPoints[paired], self._frozenNormals[paired]
        self._restingOffset[:] = 0.0
        self._restingOffset[paired] = offsets - rowDot(normals, offsets)[:, None] * normals
        self._restingOffsetOfLocated = self._restingOffset[self._locatedPoints]
        self._facetsAtThePairing[paired] = coordinatesOfFacet[self._assignedFacetIdx[paired]]

    def _tieAtTheFirstUpdate(self, model: FEModel) -> bool:
        """The first pairing of a law that pairs once (see :ref:`contact-tie`): every contact point
        within ``searchDistance`` of the master surface (every point, without a search distance), in the configuration
        of the model, is tied to the closest point of its closest facet, mapped onto the facet's parent face, and rests
        where it is. This decides, once, which points are tied and what to: a new mesh hands it on
        (:meth:`_tieAgainAfterANewMesh`).

        Parameters
        ----------
        model
            The model, whose node field ``displacement`` places both sides.

        Returns
        -------
        bool
            True if the nodes of the constraint changed.
        """

        coordinatesOfPoint = self.slave.currentPointCoordinates(model)
        masterSurface = self._masterFacetsInTheConfigurationOf(model)
        facetCoords = list(masterSurface[0])

        closestFacet, weights, distance = closestFacets(
            coordinatesOfPoint,
            facetCoords,
            FacetSearch(facetCoords).closestFacetCandidates(coordinatesOfPoint, self.searchDistance),
        )
        tied = closestFacet >= 0
        if self.searchDistance is not None:
            tied &= distance <= self.searchDistance

        hasChanged = self._tie(
            model,
            coordinatesOfPoint,
            masterSurface,
            tied,
            closestFacet[tied],
            weights[tied],
            np.zeros((np.count_nonzero(tied), self.nDim)),
        )

        nTied = int(np.count_nonzero(tied))
        largestGap = float(np.linalg.norm(self._restingOffset[tied], axis=1).max()) if nTied else 0.0
        self.journal.message(
            f"contact '{self.name}' (type={self.law.name}): {nTied}/{self.nPoints} points paired for good, largest gap "
            f"or overlap at rest {largestGap:.3e}",
            self.identification,
        )
        if nTied < self.nPoints and self.searchDistance is not None:
            self.journal.message(
                f"contact '{self.name}' (type={self.law.name}): {self.nPoints - nTied} point(s) farther than the "
                f"search distance ({self.searchDistance:.3e}) from the master surface are not paired, for good.",
                self.identification,
                level=1,
            )

        return hasChanged

    def _tieAgainAfterANewMesh(self, model: FEModel) -> bool:
        """Tie the points by the tie a new mesh handed on to them (:class:`TieOfThePoints`, see
        :ref:`contact-tie`): the points it ties, no others, whatever their distance to the master now; each
        one to the closest point of the master surface to its master point in the reference configuration, of the
        closest facet, mapped onto the facet's parent face; and displaced from rest as it was handed on.

        Parameters
        ----------
        model
            The model, whose node field ``displacement`` places both sides.

        Returns
        -------
        bool
            True if the nodes of the constraint changed.
        """

        handedOver, self._tieHandedOver = self._tieHandedOver, None
        facets, weights = self._closestPointsOfTheMasterAt(handedOver.masterPoints)
        return self._tie(
            model,
            self.slave.currentPointCoordinates(model),
            self._masterFacetsInTheConfigurationOf(model),
            handedOver.tied,
            facets,
            weights,
            handedOver.displacementsFromRest,
        )

    def _tie(
        self,
        model: FEModel,
        coordinatesOfPoint: np.ndarray,
        masterSurface: tuple,
        tied: np.ndarray,
        facets: np.ndarray,
        weights: np.ndarray,
        displacementsFromRest: np.ndarray,
    ) -> bool:
        """Tie the given points to the given points of the master facets, displaced from rest by
        ``displacementsFromRest`` in the configuration of the model: freeze their projections, locate them, and record
        their resting offsets :math:`\\boldsymbol{r}_0 = (\\boldsymbol{x}_p - N^m \\cdot x^m) - \\boldsymbol{d}`, with
        the relative position measured from the origins as an evaluation measures it (see :ref:`contact-origins`), so
        that the next evaluation at the model's state finds exactly ``d``.

        Parameters
        ----------
        model
            The model, whose node field ``displacement`` places both sides.
        coordinatesOfPoint
            The coordinates of all points in the configuration of the model.
        masterSurface
            The master facets in the configuration of the model (:meth:`_masterFacetsInTheConfigurationOf`).
        tied
            Which points are tied, a mask over all points.
        facets
            The facet of each tied point.
        weights
            The barycentric weights of its master point in that facet.
        displacementsFromRest
            The displacement from rest of each tied point, (nTied, nDim).

        Returns
        -------
        bool
            True if the nodes of the constraint changed.
        """

        _, dGap_dPoint = self._masterFacets.gapsAndGradients(coordinatesOfPoint[tied], facets, weights, *masterSurface)
        self._freezeProjections(tied, facets, weights, dGap_dPoint)
        self._stateOfPoint = np.where(tied, ContactState.TIED, ContactState.FREE).astype(np.int8)
        self._searchedBefore = True
        assignment = np.full(self.nPoints, -1, dtype=np.intp)
        assignment[tied] = facets
        hasChanged = self._assignMasterFacets(assignment)

        relativePositions = (
            self._relativePositionsAtZeroSolutionOfLocated
            + self._changesRelativeToTheMasterPointsOfLocatedPoints(
                self._fieldsInTheBlock[0], *self._solutionOfTheBlockInTheModel(model)
            )
        )
        self._restingOffset[tied] = relativePositions - displacementsFromRest
        self._restingOffsetOfLocated = self._restingOffset[self._locatedPoints]
        self._displacementsFromRestAtTheLastAcceptedState[tied] = displacementsFromRest
        return hasChanged

    def _tieOfThePoints(self) -> TieOfThePoints | None:
        """What the tie has decided for the current points: the tie a new mesh handed on to them, if they have not been
        tied by it yet, otherwise the points tied, their master points in the reference configuration, and their
        displacements from rest at the last accepted state. None before the first update, which decides it.

        Returns
        -------
        TieOfThePoints | None
            The tie of the points.
        """

        if self._tieHandedOver is not None:
            return self._tieHandedOver
        if not self._searchedBefore:
            return None
        tied = self._stateOfPoint == ContactState.TIED
        facets = self._assignedFacetIdx[tied]
        masterPoints = np.einsum(
            "ai,aij->aj",
            self._frozenMasterShapeFunctions[tied],
            self._masterParentRefCoords[facets].reshape((len(facets), self.nMasterParentNodes, self.nDim)),
        )
        return TieOfThePoints(tied, masterPoints, self._displacementsFromRestAtTheLastAcceptedState[tied])

    def _tieOfTheRegeneratedPoints(
        self, tieOfTheOldPoints: TieOfThePoints, originsOfTheOldPoints: np.ndarray
    ) -> TieOfThePoints:
        """The tie of regenerated contact points, from the tie of the points they replace, in the reference
        configuration: a new point is tied if the old point nearest to it was, and its master point and its
        displacement from rest are interpolated from the old tied points (:func:`affineInterpolationAlongASurface`).

        Parameters
        ----------
        tieOfTheOldPoints
            The tie of the old points.
        originsOfTheOldPoints
            Where the old points are in the reference configuration, (nOldPoints, nDim).

        Returns
        -------
        TieOfThePoints
            The tie of the current, regenerated points.
        """

        if not tieOfTheOldPoints.tied.any():
            nothing = np.zeros((0, self.nDim))
            return TieOfThePoints(np.zeros(self.nPoints, dtype=bool), nothing, nothing)

        origins = self.slave.referenceCoordinates()
        _, nearestOldPoint = cKDTree(originsOfTheOldPoints).query(origins)
        tied = tieOfTheOldPoints.tied[nearestOldPoint]
        neighbours, weights = affineInterpolationAlongASurface(
            originsOfTheOldPoints[tieOfTheOldPoints.tied], origins[tied]
        )

        def interpolated(values: np.ndarray) -> np.ndarray:
            return np.einsum("ak,akj->aj", weights, values[neighbours])

        return TieOfThePoints(
            tied, interpolated(tieOfTheOldPoints.masterPoints), interpolated(tieOfTheOldPoints.displacementsFromRest)
        )

    def _reportEntriesAndPointsFoundInside(
        self, previousState: np.ndarray, state: np.ndarray, gap: np.ndarray, firstSearch: bool
    ):
        """Report in the journal the points newly found inside the master body, and a point that enters contact
        deeper than any reported before, beyond half of the search distance.

        Parameters
        ----------
        previousState
            The states before this update.
        state
            The states after it.
        gap
            The gaps after it.
        firstSearch
            True at the first contact search of these contact points (the first update, or the update after they were
            regenerated), where a point found inside overlaps the master deeper than the search distance.
        """

        newlyFoundInside = (state == ContactState.FOUND_INSIDE) & (previousState != ContactState.FOUND_INSIDE)
        if newlyFoundInside.any():
            if firstSearch:
                how = (
                    "overlap the master body deeper than the search distance at the first contact search of these "
                    "contact points (the first update, or after they were regenerated)"
                )
                remedy = f"If the overlap is real, increase the search distance ({self.searchDistance:.3e})."
            else:
                how = (
                    "found inside the master body without having been seen outside of it: farther away than the search "
                    "distance at the previous update, or deep beside the master"
                )
                remedy = (
                    "Increase the search distance or reduce the time increment, or complete the master surface where "
                    "they came in: let it go on farther than the bodies slide, or add the side of the body."
                )
            self.journal.message(
                f"contact '{self.name}': {np.count_nonzero(newlyFoundInside)} contact point(s) {how}; "
                f"they get no force. {remedy}",
                self.identification,
                level=1,
            )

        entering = (state == ContactState.IN_CONTACT) & np.isin(previousState, _statesSeenOutside)
        if self.searchDistance is not None and entering.any():
            entryDepth = float(-gap[entering].min())
            if (
                entryDepth > _entryDepthWarningFraction * self.searchDistance
                and entryDepth > self._deepestEntryReported
            ):
                self._deepestEntryReported = entryDepth
                self.journal.message(
                    f"contact '{self.name}': a contact point entered {entryDepth:.3e} deep since the last update of the "
                    f"connectivity, more than {_entryDepthWarningFraction:.0%} of the search distance "
                    f"({self.searchDistance:.3e}): "
                    "points may soon tunnel through it unseen.",
                    self.identification,
                    level=1,
                )

    def _reportTheFirstCrossingOfTheBoundary(self, previousState: np.ndarray, state: np.ndarray, gap: np.ndarray):
        """Report in the journal, once, that points in contact have slid off the master over its boundary, or that
        points have come in over it into contact: the contact does not conserve the energy there (see
        :ref:`contact-corners`).

        Parameters
        ----------
        previousState
            The states before this update.
        state
            The states after it.
        gap
            The gaps after it.
        """

        if self._boundaryCrossingReported:
            return

        besideTheMaster = (state == ContactState.FREE) & (gap < 0.0)
        slidOff = (previousState == ContactState.IN_CONTACT) & (
            (state == ContactState.BEYOND_THE_MASTER) | besideTheMaster
        )
        cameIn = (previousState == ContactState.BEYOND_THE_MASTER) & (state == ContactState.IN_CONTACT)
        if slidOff.any() or cameIn.any():
            self._boundaryCrossingReported = True
            self.journal.message(
                f"contact '{self.name}': points cross the boundary of the master surface in contact "
                f"({np.count_nonzero(slidOff)} slid off, {np.count_nonzero(cameIn)} came in). The contact does not "
                "conserve the energy there: a point that slides off loses its spring, one that comes in gets the "
                "spring of its depth at once. Let the master surface go on farther than the bodies slide, make the "
                "longer body the master, or add the side of the body to the surface. This is reported once.",
                self.identification,
                level=1,
            )

    def _assignMasterFacets(self, newAssignment: np.ndarray) -> bool:
        """Assign each contact point its master facet (searched or restored), and locate the paired points."""

        hasChanged = not np.array_equal(newAssignment, self._assignedFacetIdx)
        self._assignedFacetIdx = newAssignment
        withASpringAtTheLastEvaluation = self.numberOfPointsWithASpring

        previousNodes = self._nodes
        self._locatePairedPoints()
        if self._nodes != previousNodes:
            hasChanged = True

        # A point that lost its facet has no gap: reset it to zero, so that getGaps() does not keep its last value.
        self._gapCurrent[newAssignment < 0] = 0.0

        # Assembly is paid per paired point, load is carried by the points with a spring (counted at the last force
        # evaluation). Reported only when it changes.
        activity = (len(self._locatedPoints), withASpringAtTheLastEvaluation)
        if activity != self._lastReportedActivity:
            self._lastReportedActivity = activity
            self.journal.message(
                f"contact '{self.name}': {activity[0]}/{self.nPoints} paired, {activity[1]} with a spring",
                self.identification,
                level=2,
            )

        return hasChanged

    def _searchLayout(self) -> dict[str, np.ndarray]:
        return self.slave.searchLayout() | {
            "masterFacets": np.array([facet.elNumber for facet in self.facetElements], dtype=np.int64),
        }

    def _frozenProjection(self) -> dict[str, np.ndarray]:
        return {
            "assignedFacetIdx": self._assignedFacetIdx,
            "stateOfPoint": self._stateOfPoint,
            "masterShapeFunctions": self._frozenMasterShapeFunctions,
            "normals": self._frozenNormals,
            "initialOverlap": self._initialOverlap,
            "restingOffset": self._restingOffset,
            "facetsAtThePairing": self._facetsAtThePairing,
            "displacementsFromRestAtTheLastAcceptedState": self._displacementsFromRestAtTheLastAcceptedState,
            "dissipatedEnergy": np.array([self._dissipatedEnergy]),
            # Empty before the first search.
            "initialOverlapTime": np.array([] if self._initialOverlapTime is None else [self._initialOverlapTime]),
        }

    def _adoptFrozenProjection(self, projection: dict[str, np.ndarray]) -> bool:
        self._stateOfPoint = np.array(projection["stateOfPoint"], dtype=np.int8)
        self._searchedBefore = True
        self._frozenMasterShapeFunctions = np.array(projection["masterShapeFunctions"]).reshape(
            self._frozenMasterShapeFunctions.shape
        )
        self._frozenNormals = np.array(projection["normals"]).reshape(self._frozenNormals.shape)
        self._projectionsOnTheMaster = True
        self._initialOverlap = np.array(projection["initialOverlap"]).reshape(self._initialOverlap.shape)
        self._restingOffset = np.array(projection["restingOffset"]).reshape(self._restingOffset.shape)
        self._facetsAtThePairing = np.array(projection["facetsAtThePairing"]).reshape(self._facetsAtThePairing.shape)
        # The state of the points the run goes on from: a new mesh hands it on, not what was evaluated since (a
        # fall-back), nor a tie handed on before (a resume, whose replay of the topology rebuilt the points).
        self._displacementsFromRestAtTheLastAcceptedState = np.array(
            projection["displacementsFromRestAtTheLastAcceptedState"]
        ).reshape(self._displacementsFromRestAtTheLastAcceptedState.shape)
        self._displacementsFromRestOfLocatedAtTheLastEvaluation = None
        self._slipsOfLocatedAtTheLastEvaluation = None
        self._dissipatedEnergy = float(np.asarray(projection["dissipatedEnergy"]).ravel()[0])
        self._tieHandedOver = None
        initialOverlapTime = np.asarray(projection["initialOverlapTime"]).ravel()
        self._initialOverlapTime = float(initialOverlapTime[0]) if len(initialOverlapTime) else None
        assignment = np.array(projection["assignedFacetIdx"], dtype=np.intp)
        if self.slave.locatedOnlyWhenConnected:
            # Located at the next update of the connectivity, once the entities of the points are connected.
            self._assignedFacetIdx = assignment
            return False
        return self._assignMasterFacets(assignment)

    def refresh(self, model: FEModel, change) -> bool:
        """Rebuild the sides ``change`` touched (see :ref:`contact-one-constraint`): the contact points are
        regenerated from their regenerated facets if touched, and the master surface is rebuilt from its facet set.

        The facets themselves were already regenerated in the topology-update phase by the implicit ``surfaceFacets``
        modifier; this constraint is a pure reader of the resulting element sets. What is cached about the surfaces is
        derived from the reference configuration and rebuilt wholesale. What the pairing has learnt about the points
        stays with them if only the master was retiled -- the facet of a paired point carried over to the facet of the
        new master where the old one lay -- and is lost with regenerated contact points (reported). A law that pairs
        once hands on what it decided for the points (:class:`TieOfThePoints`), to the same points after a new mesh of
        the master, interpolated onto the new points of a regenerated slave side. The update of the connectivity that
        follows every rebuild pairs the points anew: until then, no point is located.

        Parameters
        ----------
        model
            The model, whose element sets hold the regenerated facets.
        change
            The change of the mesh.

        Returns
        -------
        bool
            True if ``change`` touched either side.
        """

        masterRecipe = model.contactFacetRecipes.get(self._masterSurfaceSetName)
        touchedSlave = self.slave.isTouchedBy(model, change)
        touchedMaster = masterRecipe is not None and change.touchesSurface(masterRecipe[0])
        if not (touchedSlave or touchedMaster):
            return False

        # What a tie has decided for the points, taken before either side changes: it is handed on.
        tieOfThePoints = self._tieOfThePoints() if self.law.pairsOnce else None

        if touchedSlave:
            initialOverlap = self._initialOverlap
            originsOfTheOldPoints = self.slave.referenceCoordinates() if tieOfThePoints is not None else None
            self.slave = self.slave.regenerated(model)
            refusePointsMadeForAnotherKindOfModel(self.slave, model, self.name)
            lost = (
                f"; the offsets of their initial overlap (deepest {-initialOverlap.min():.3e}) are lost, and an "
                "overlap they still have is pushed apart at once"
                if initialOverlap.any()
                else ""
            )
            how = (
                "tied where the points they replace were tied, to the master points and displaced from rest as "
                "interpolated from them"
                if self.law.pairsOnce
                else "paired as at the first update, so a point that overlaps the master deeper than the search "
                "distance is found inside and loses its force"
            )
            self.journal.message(
                f"contact '{self.name}': the contact points were regenerated; they are {how}{lost}.",
                self.identification,
                level=1,
            )

        # Regenerated contact points, and the points of a law that pairs once, are paired from scratch: the contact as
        # at the first update, the tie by the tie handed on.
        pairedFromScratch = touchedSlave or self.law.pairsOnce

        # The paired points that are kept, and where their facets lay on the master (the centroids).
        keptPairedPoints = (
            np.flatnonzero(self._assignedFacetIdx >= 0) if not pairedFromScratch else np.zeros(0, np.intp)
        )
        whereTheirFacetsLay = self._referenceCoordinatesOfMasterNodes[
            self._masterNodesOfFacet[self._assignedFacetIdx[keptPairedPoints]]
        ].mean(axis=1)

        if self.law.keepsStickPoints and self._restingOffset.any():
            self.journal.message(
                f"contact '{self.name}': the stick points of the friction law are not handed on to a new mesh; the "
                "points stick where they are at the next update.",
                self.identification,
                level=1,
            )

        self._buildMaster(model.elementSets[self._masterSurfaceSetName])
        if pairedFromScratch:
            self._resetContactPoints()
        self._resetPairing()
        if tieOfThePoints is not None:
            self._tieHandedOver = (
                self._tieOfTheRegeneratedPoints(tieOfThePoints, originsOfTheOldPoints)
                if touchedSlave
                else tieOfThePoints
            )
        if len(keptPairedPoints):
            # Where the next update starts the walk of a point in contact, as from the facet of the previous update.
            self._assignedFacetIdx[keptPairedPoints], _ = self._closestPointsOfTheMasterAt(whereTheirFacetsLay)
        return True

    def _closestPointsOfTheMasterAt(self, referencePoints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The closest point of the master to each point, in the reference configuration: its facet, and its
        barycentric weights in it.

        Parameters
        ----------
        referencePoints
            The points, (nPoints, nDim).

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            The facets, (nPoints,), and the weights, (nPoints, nVerticesOfAFacet).
        """

        facetCoords = list(self._referenceCoordinatesOfMasterNodes[self._masterNodesOfFacet])
        if not len(referencePoints):
            return np.zeros(0, dtype=np.intp), np.zeros((0, self._masterNodesOfFacet.shape[1]))
        facets, weights, _ = closestFacets(
            referencePoints, facetCoords, FacetSearch(facetCoords).closestFacetCandidates(referencePoints, None)
        )
        return facets, weights

    # --- 3. An initial overlap: the part of it the gap does not count -------------------------------------------------

    def _recordTheInitialOverlap(self, model: FEModel):
        """Record the overlap of the paired points at the first contact search as the offsets of their gaps (see
        :ref:`contact-initial-overlap`), and report the deepest. The paired points are located; their gaps
        are measured as an evaluation measures them (:meth:`_displacementsFromRestOfLocatedPoints`), at the solution
        the model holds (:meth:`_solutionOfTheBlockInTheModel`), so that an adjusted overlap leaves a point at rest
        exactly.

        Parameters
        ----------
        model
            The model, whose node field ``displacement`` places both sides.
        """

        self._initialOverlapTime = model.time
        located = self._locatedPoints
        gaps = np.einsum(
            "aj,aj->a",
            self._normalsOfLocated,
            self._displacementsFromRestOfLocatedPoints(*self._solutionOfTheBlockInTheModel(model)),
        )
        self._initialOverlap[located] = np.minimum(gaps, 0.0)
        self._initialOverlapOfLocated = self._initialOverlap[located]

        overlapping = np.count_nonzero(self._initialOverlap)
        if overlapping:
            treatment = (
                "adjusted: kept as the state at rest"
                if self.adjustsTheInitialOverlap
                else f"pushed apart over {self.initialOverlapRampTime:.3e}"
            )
            self.journal.message(
                f"contact '{self.name}': {overlapping} point(s) overlap the master at the first search, the deepest by "
                f"{-self._initialOverlap.min():.3e}; {treatment}",
                self.identification,
            )

    def _solutionOfTheBlockInTheModel(self, model: FEModel) -> tuple[np.ndarray, np.ndarray]:
        """The solution of the block at the state of the model, as at an update of the connectivity, where the points
        are paired: taken from the model's displacement field, without an increment.

        Parameters
        ----------
        model
            The model, whose node field ``displacement`` places both sides.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            The solution and the (zero) increment of the block.
        """

        U = currentNodeDisplacements(self._nodes, model, self.nDim).ravel()
        return U, np.zeros_like(U)

    def _uncountedFractionOfInitialOverlapAt(self, timeStep: TimeStep | None) -> float:
        """The fraction of the initial overlap the gap does not count at the time of ``timeStep``. Adjusted: one, for
        good. Pushed apart: zero at once; over a ramp time one at the first contact search, zero after the ramp time,
        in between :math:`1 - s + \\sin(2 \\pi s) / (2 \\pi)` of the elapsed fraction :math:`s` of the ramp
        time, which starts and ends at rest.

        Parameters
        ----------
        timeStep
            The time step of the evaluation; without an initial overlap to ramp, it may be None.

        Returns
        -------
        float
            The fraction.
        """

        if self._initialOverlapTime is None:
            return 0.0
        if self.adjustsTheInitialOverlap:
            return 1.0
        if timeStep is None:
            return 0.0
        s = min(max((timeStep.totalTime - self._initialOverlapTime) / self.initialOverlapRampTime, 0.0), 1.0)
        return 1.0 - s + np.sin(2.0 * np.pi * s) / (2.0 * np.pi)

    # --- 4. The bound of the stiffness for the critical time step of NED ----------------------------------------------

    def addBoundOfAbsoluteStiffnessTimes(
        self,
        U_np: np.ndarray,
        dU: np.ndarray,
        weights: np.ndarray,
        bound: np.ndarray,
        timeStep: TimeStep,
        nextIncrement: NextIncrement | None = None,
    ):
        """Add the row sums of the absolute value of the stiffness of the springs, weighted by column; see
        :meth:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.addBoundOfAbsoluteStiffnessTimes`.

        The springs are those of the force (:meth:`_springsOfLocatedPoints`), over the next increment with the smallest
        gap of each point within it: a point that could close within it has its spring. A spring :math:`p` acts with the
        vector :math:`\\boldsymbol{a}_p = [c, -N^m] \\otimes \\bar{n}_p`, the gradient of its gap, along its direction
        :math:`\\bar{n}_p`, with the stiffness :math:`k_p = \\mathrm{d}f/\\mathrm{d}g` its law gives it (the one of the
        tangent, or the largest it can switch to within the increment, for friction); the bound is the one of every
        penalty spring (:func:`~edelweissfe.constraints.base.penaltysprings.addBoundOfAbsoluteStiffnessOfSprings`), with
        the contact points' interpolation over their slave nodes, which they may share (the points of a kind of another
        library, such as the faces of particles), and the parent face nodes of each point's master facet, a copy of its
        own per point. The points of finite elements have a copy of their own of their slave nodes as well.
        The tie's springs along different axes act on different components of the nodes, and the springs of a tied
        scalar field on the nodes' part of that field. The coupling of friction is bounded by
        :func:`~edelweissfe.constraints.base.penaltysprings.addBoundOfAbsoluteCouplingOfSprings`.
        """

        located = self._locatedPoints
        if not len(located):
            return

        smallestGaps = None
        if nextIncrement is not None:
            smallestGaps = smallestGapsWithin(nextIncrement, self._gapsOfLocatedPointsAt, U_np, dU, timeStep)
        _, springs, _ = self._springsOfLocatedPoints(
            self._displacementsFromRestOfLocatedPoints(U_np, dU), timeStep, smallestGaps
        )
        springsOfTheFields = [(springs, self._fieldsInTheBlock[0])] + [
            (self._springsOfATiedScalarField(index, U_np, dU), field)
            for index, field in enumerate(self._fieldsInTheBlock[1:])
        ]
        if not any(springsOfTheField for springsOfTheField, _ in springsOfTheFields):
            return

        slaveInterpolationOfLocated = self.slave.interpolationMatrixOfLocatedPoints()
        for springsOfTheField, field in springsOfTheFields:
            for spring in springsOfTheField:
                gradient = self._gradientAlong(spring.points, spring.directions, field, slaveInterpolationOfLocated)
                addBoundOfAbsoluteStiffnessOfSprings(bound, weights, spring.stiffnessOfTheBound, gradient)
                if spring.couplingStiffnessOfTheBound is not None:
                    addBoundOfAbsoluteCouplingOfSprings(
                        bound,
                        weights,
                        spring.couplingStiffnessOfTheBound,
                        gradient,
                        self._gradientAlong(
                            spring.points, spring.coupledDirections, field, slaveInterpolationOfLocated
                        ),
                    )

    def _gradientAlong(
        self, points: np.ndarray, directions: np.ndarray, field: TiedFieldInTheBlock, slaveInterpolationOfLocated
    ) -> list[SpringGradientOnSharedNodes | SpringGradientOnOwnNodes]:
        """The gradient :math:`[c, -N^m] \\otimes \\bar{n}` of a stretch of located points along given directions, in
        its two parts: over the slave nodes, which the points may share, and over the master nodes of each point.

        Parameters
        ----------
        points
            The located points.
        directions
            The direction of the stretch of each one.
        field
            The field that is stretched, where it sits in the block.
        slaveInterpolationOfLocated
            The interpolation matrix of all located points over the slave nodes.

        Returns
        -------
        list[SpringGradientOnSharedNodes | SpringGradientOnOwnNodes]
            The two parts.
        """

        dofsOfSlaveNodes = np.arange(field.slave.start, field.slave.stop).reshape((-1, field.nComponents))
        dofsOfMasterNodesOfLocated = np.arange(field.master.start, field.master.stop).reshape(
            (len(self._locatedPoints), self.nMasterParentNodes, field.nComponents)
        )
        return [
            SpringGradientOnSharedNodes(slaveInterpolationOfLocated[points], directions, dofsOfSlaveNodes),
            SpringGradientOnOwnNodes(
                -self._masterShapeFunctionsOfLocated[points], directions, dofsOfMasterNodesOfLocated[points]
            ),
        ]
