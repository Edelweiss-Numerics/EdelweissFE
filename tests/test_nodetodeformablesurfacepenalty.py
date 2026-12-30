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
"""The node-to-surface contact (:mod:`edelweissfe.constraints.nodetodeformablesurfacepenalty`): the bound of its
stiffness for ``NED``'s critical time step, from the springs of its force; and finite sliding across the seams of the
master facets."""

import numpy as np
import pytest
from _hexa20cube import twoBlockModel

import edelweissfe.utils.inputfileparser  # noqa: F401 bootstrap input language
from edelweissfe.constraints.base.constraintbase import ConstraintBase
from edelweissfe.constraints.nodetodeformablesurfacepenalty import (
    Constraint as NodeToSurfaceContact,
)
from edelweissfe.constraints.nodetodeformablesurfacepenalty import (
    NodeToDeformableSurfacePenaltySchema,
)
from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.journal.journal import Journal
from edelweissfe.solvers.base.criticaltimestep import NextIncrement
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.facetcontactgeometry import tria3Projection
from edelweissfe.utils.inputfileparser import parseInputFile


def _nodeToSurfaceContact(penetration=0.05, **options) -> NodeToSurfaceContact:
    """The slave nodes of the lower hexa20 cube's top face against the upper one's bottom face, searched once."""

    journal = Journal()
    model, slaveSurface, masterSurface = twoBlockModel(journal, penetration)
    configuration = NodeToDeformableSurfacePenaltySchema(penalty=1.0e4, searchDistance=1.0, **options)
    constraint = NodeToSurfaceContact(
        "theContact", model, slaveSurface, masterSurface, journal, configuration=configuration
    )
    constraint.updateConnectivity(model)
    return constraint


def _bounds(constraint, U: np.ndarray, dU: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The bound of the constraint, and the row sums of the absolute value of its tangent (the default of
    :class:`~edelweissfe.constraints.base.constraintbase.ConstraintBase`), weighted by random columns."""

    dU = np.zeros_like(U) if dU is None else dU
    weights = np.random.default_rng(3).uniform(0.5, 2.0, constraint.nDof)
    bound, ofTheTangent = np.zeros(constraint.nDof), np.zeros(constraint.nDof)
    constraint.addBoundOfAbsoluteStiffnessTimes(U, dU, weights, bound, None)
    ConstraintBase.addBoundOfAbsoluteStiffnessTimes(constraint, U, dU, weights, ofTheTangent, None)
    assert ofTheTangent.max() > 0.0
    return bound, ofTheTangent


def _slaveMovedBy(constraint, motion: np.ndarray) -> np.ndarray:
    """A vector of the block that moves every slave node by ``motion`` and holds the nodes of the facets."""

    dU = np.zeros(constraint.nDof)
    for _, pIdcs, _ in constraint._slavesWithAFacet():
        dU[pIdcs] = motion
    return dU


@pytest.mark.parametrize("contactType", ["linear", "quadratic"])
def test_without_friction_and_with_small_sliding_the_bound_is_the_tangent(contactType):
    """Without friction and with small sliding, the tangent of a slave node is its one normal spring,
    :math:`k\\, \\boldsymbol{a}_p \\otimes \\boldsymbol{a}_p`, on its own copy of the nodes of its facet: the bound from
    the springs is the row sum of the absolute tangent itself."""

    constraint = _nodeToSurfaceContact(contactType=contactType, sliding="small")
    U = 1e-3 * np.random.default_rng(0).standard_normal(constraint.nDof)
    bound, ofTheTangent = _bounds(constraint, U)
    np.testing.assert_allclose(bound, ofTheTangent, rtol=1e-12, atol=1e-12 * ofTheTangent.max())


def test_a_sticking_node_has_springs_along_the_tangent_plane():
    """With friction, a sticking slave node adds a spring of the tangential penalty along every direction of the
    tangent plane: the bound holds the row sums of the absolute tangent, normal and tangential."""

    constraint = _nodeToSurfaceContact(sliding="small", mu=0.3, tangentPenalty=2.0e4)
    bound, ofTheTangent = _bounds(constraint, np.zeros(constraint.nDof))
    assert np.all(bound >= ofTheTangent * (1 - 1e-12))
    withoutFriction, _ = _bounds(_nodeToSurfaceContact(sliding="small"), np.zeros(constraint.nDof))
    assert np.all(bound >= withoutFriction) and np.any(bound > 1.5 * withoutFriction)


def test_the_bound_holds_the_tangent_of_a_slipping_node():
    """Slid along the surface within the increment, every slave node slips: its tangent couples the tangential to the
    normal force, :math:`\\mu k\\, ([c, -N^m] \\otimes s) \\otimes \\boldsymbol{a}_p`, and is unsymmetric. The bound
    holds what the default bound of the tangent gives: in every row the larger of the row sums of its absolute value and
    of their mean with its column sums."""

    constraint = _nodeToSurfaceContact(sliding="small", mu=0.3, tangentPenalty=2.0e4)
    dU = _slaveMovedBy(constraint, np.array([0.03, 0.0, 0.01]))
    bound, ofTheTangent = _bounds(constraint, dU, dU)
    tangentialForces = np.linalg.norm(constraint._tangentialForceCurrent, axis=1)
    np.testing.assert_allclose(tangentialForces, 0.3 * -constraint._normalForceCurrent, rtol=1e-12)  # all slip
    assert np.all(bound >= ofTheTangent * (1 - 1e-12))


def test_the_bound_over_an_increment_that_deepens_the_contact_holds_the_tangent_of_a_slipping_node():
    """A node that slips now sticks at the smallest gap of the next increment, where the cone is three times as wide.
    The bound over that increment still holds the tangent now, with the coupling of slipping."""

    constraint = _nodeToSurfaceContact(sliding="small", mu=0.3, tangentPenalty=2.0e4)
    dU = _slaveMovedBy(constraint, np.array([0.01, 0.0, 0.005]))
    _, ofTheTangent = _bounds(constraint, dU, dU)
    timeStep = TimeStep(1, 0.1, 0.1, 0.1, 0.1, 0.1)
    deeper = _slaveMovedBy(constraint, np.array([0.0, 0.1, 0.0]))
    weights = np.random.default_rng(3).uniform(0.5, 2.0, constraint.nDof)
    bound = np.zeros(constraint.nDof)
    constraint.addBoundOfAbsoluteStiffnessTimes(
        dU, dU, weights, bound, timeStep, NextIncrement(deeper, np.zeros_like(dU), timeStep)
    )
    assert np.all(bound >= ofTheTangent * (1 - 1e-12))


@pytest.mark.parametrize("contactType", ["linear", "quadratic"])
def test_with_finite_sliding_the_bound_holds_the_geometric_stiffness(contactType):
    """With finite sliding the tangent adds the geometric stiffness, the normal force times the second derivative of
    the gap, :math:`f_n \\boldsymbol{H}`. At a penetration of 0.05 it is not negligible against the spring; the bound
    adds its absolute row sums and holds the tangent's, row by row."""

    constraint = _nodeToSurfaceContact(contactType=contactType, sliding="finite")
    bound, ofTheTangent = _bounds(constraint, np.zeros(constraint.nDof))
    assert np.all(bound >= ofTheTangent * (1 - 1e-12))
    assert np.any(bound > ofTheTangent * (1 + 1e-3))


@pytest.mark.parametrize("mu", [0.0, 0.3])
def test_over_the_next_increment_a_node_that_could_close_has_its_springs(mu):
    """The slave face lies 0.05 below the master face: open now, its bound is zero. Over a next increment in which
    the slave moves up by 0.1, from its velocity or from its acceleration, every slave node closes within it, and the
    bound over it is the one at its end, with the gradients of now (the same here, with small sliding); with friction
    the springs along the tangent plane come with it. Over one in which the slave moves up by 0.02, or down, no node
    closes (``NED``'s ``follow-critical-time-step``,
    :func:`~edelweissfe.constraints.base.penaltysprings.smallestGapsWithin`)."""

    constraint = _nodeToSurfaceContact(penetration=-0.05, sliding="small", mu=mu, tangentPenalty=2.0e4)
    zero = np.zeros(constraint.nDof)
    weights = np.random.default_rng(3).uniform(0.5, 2.0, constraint.nDof)
    timeStep = TimeStep(1, 0.1, 0.1, 0.1, 0.1, 0.1)

    def slaveMovedUpBy(motion: float) -> np.ndarray:
        return _slaveMovedBy(constraint, np.array([0.0, motion, 0.0]))

    def boundOver(nextIncrement: NextIncrement | None, U: np.ndarray = zero) -> np.ndarray:
        bound = np.zeros(constraint.nDof)
        constraint.addBoundOfAbsoluteStiffnessTimes(U, zero, weights, bound, timeStep, nextIncrement)
        return bound

    assert not boundOver(None).any()
    atTheEnd = boundOver(None, slaveMovedUpBy(0.1))
    assert atTheEnd[np.flatnonzero(slaveMovedUpBy(1.0))].min() > 0.0
    closing = boundOver(NextIncrement(slaveMovedUpBy(0.1), zero, timeStep))
    np.testing.assert_allclose(closing, atTheEnd, rtol=1e-12)
    accelerating = boundOver(NextIncrement(zero, slaveMovedUpBy(0.1), timeStep))
    np.testing.assert_allclose(accelerating, atTheEnd, rtol=1e-12)
    assert not boundOver(NextIncrement(slaveMovedUpBy(0.02), zero, timeStep)).any()
    assert not boundOver(NextIncrement(slaveMovedUpBy(-0.1), zero, timeStep)).any()


def test_slip_dissipates_mu_N_times_the_slip():
    """Slid by ``D`` in ten increments, every node slips by :math:`D - \\mu p / k_T`: the friction dissipates
    :math:`\\mu N` times that. An iterate that is not accepted, and an increment that is accepted twice, add nothing."""

    mu, tangentPenalty, D = 0.3, 2.0e4, 0.1
    constraint = _nodeToSurfaceContact(sliding="small", mu=mu, tangentPenalty=tangentPenalty)
    dU = _slaveMovedBy(constraint, np.array([0.1 * D, 0.0, 0.0]))
    for increment in range(1, 11):
        for iterate in (7.0 * dU, dU):
            constraint.computeKernels(
                (increment - 1) * dU + iterate, iterate, np.zeros(constraint.nDof), None, TimeStep(1, 0, 0, 0, 0, 0)
            )
        constraint.acceptLastState()
        constraint.acceptLastState()
    normalForce = -constraint.totalNormalForce
    pressure = normalForce / constraint.tributaryAreas.sum()
    np.testing.assert_allclose(
        constraint.dissipatedEnergy, mu * normalForce * (D - mu * pressure / tangentPenalty), rtol=1e-12
    )


@pytest.mark.parametrize("motion", [[1e-3, 0.0, 0.0], [-1e-3, 0.0, 2e-3]], ids=["x", "xz"])
def test_with_finite_sliding_a_node_off_its_facet_keeps_its_contact(motion):
    """The slave nodes lie on the nodes of the master face, on the seams of its facets, 0.05 deep. Moved along the
    face, some of them leave the facet they were assigned to; with finite sliding each keeps the gap to that facet's
    plane, here exactly the penetration, and the force of its penalty spring."""

    constraint = _nodeToSurfaceContact(contactType="linear", sliding="finite")
    U = _slaveMovedBy(constraint, np.array(motion))
    P = np.zeros(constraint.nDof)
    constraint.computeKernels(U, U, P, None, None)

    offTheirFacet = 0
    for s, pIdcs, fIdcs in constraint._slavesWithAFacet():
        facetCoords = constraint._referenceCoordsFacets[constraint._assignedFacetIdx[s]] + U[fIdcs].reshape((3, 3))
        _, _, inside = tria3Projection(constraint._referenceCoordsSlaves[s] + U[pIdcs], *facetCoords)
        offTheirFacet += not inside
    assert offTheirFacet > 0, "no slave node left its facet; the test exercises nothing"

    expected = constraint.law.penalty * constraint.tributaryAreas * -0.05
    np.testing.assert_allclose(constraint._normalForceCurrent, expected, rtol=1e-12)


_MATCHING_BLOCKS = {
    2: """
*job, name=seams, domain=2d
*modelGenerator, generator=planeRectQuad, name=lower
nX=4, nY=2, x0=0, y0=0, l=2, h=1, elType=CPE4, elProvider=edelweiss
*modelGenerator, generator=planeRectQuad, name=upper
nX=4, nY=2, x0=0, y0=1, l=2, h=1, elType=CPE4, elProvider=edelweiss
*section, name=section1, thickness=1.0, material=linearelastic, type=plane
lower_all
upper_all
""",
    3: """
*job, name=seams, domain=3d
*modelGenerator, generator=boxGen, name=lower
nX=2, nY=2, nZ=1, x0=0, y0=0, z0=0, lX=2, lY=2, lZ=1, elType=C3D8, elProvider=edelweiss
*modelGenerator, generator=boxGen, name=upper
nX=2, nY=2, nZ=1, x0=0, y0=0, z0=1, lX=2, lY=2, lZ=1, elType=C3D8, elProvider=edelweiss
*section, name=section1, material=linearelastic, type=solid
lower_all
upper_all
""",
}

#: Per spatial dimension: the faces in contact (slave, master), the fixed and the pressed node sets, the direction of
#: the press.
_MATCHING_FACES = {
    2: ("upper_bottom", "lower_top", "lower_bottom", "upper_top", 2),
    3: ("upper_back", "lower_front", "lower_back", "upper_front", 3),
}


def _pressedMatchingBlocks(tmp_path, domainSize: int, sliding: str):
    """Two blocks of linear elastic quads (2D) or hexahedra (3D) on a matching interface -- every slave node on a master
    node, on the seams of the master facets --, the upper one pressed onto the lower one by 0.01 in one increment."""

    slaveFace, masterFace, fixed, pressed, direction = _MATCHING_FACES[domainSize]
    fixAll = ", ".join(f"{i}=0.0" for i in range(1, domainSize + 1))
    press = ", ".join(f"{i}={-0.01 if i == direction else 0.0}" for i in range(1, domainSize + 1))
    deck = (
        """
*material, name=LinearElastic, id=linearelastic, provider=edelweiss
1.0e4, 0.3
*solver, solver=NIST, name=theSolver
"""
        + _MATCHING_BLOCKS[domainSize]
        + f"""
*modelGenerator, generator=surfaceElementGenerator, name=gen1
surface={slaveFace}, name=slaveSurf
*modelGenerator, generator=surfaceElementGenerator, name=gen2
surface={masterFace}, name=masterSurf
*constraint, name=contact, type=nodeToDeformableSurfacePenalty
slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=1e6, type=linear, searchDistance=1.0,
sliding={sliding}
*step, solver=theSolver
maxInc=1, minInc=1e-3, maxNumInc=10, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fix, nSet={fixed}, field=displacement, {fixAll}
>>dirichlet, name=press, nSet={pressed}, field=displacement, {press}
"""
    )
    path = tmp_path / f"seams{domainSize}d_{sliding}.inp"
    path.write_text(deck)
    model, _ = finiteElementSimulation(parseInputFile(str(path)), verbose=False, suppressPlots=True)
    return model


@pytest.mark.parametrize("domainSize", [2, 3])
def test_with_finite_sliding_a_matching_press_carries_the_load_of_small_sliding(tmp_path, domainSize):
    """On a matching interface, the press moves the slave nodes off the seams they lie on, by Poisson's expansion.
    With finite sliding the press converges, every slave node carries a force, and the blocks carry the load they carry
    with small sliding: the contact force and the reaction of the lower block are the same."""

    results = {}
    for sliding in ("finite", "small"):
        model = _pressedMatchingBlocks(tmp_path, domainSize, sliding)
        assert model.time == pytest.approx(1.0), f"the press did not converge with sliding={sliding}"
        contact = model.constraints["contact"]
        reaction = model.nodeFields["displacement"].subset(model.nodeSets[_MATCHING_FACES[domainSize][2]])["P"]
        results[sliding] = contact, reaction.sum(axis=0)[domainSize - 1]

    finite, finiteReaction = results["finite"]
    small, smallReaction = results["small"]
    assert np.all(finite._normalForceCurrent < 0.0), "a slave node carries no force"
    np.testing.assert_allclose(finite.totalNormalForce, small.totalNormalForce, rtol=1e-6)
    np.testing.assert_allclose(finiteReaction, smallReaction, rtol=1e-6)
    np.testing.assert_allclose(finiteReaction, -finite.totalNormalForce, rtol=1e-6)
