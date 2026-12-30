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
"""Coulomb friction of the surface contact (``surfaceToDeformableSurfacePenalty`` with ``mu > 0``): the friction law
(:class:`~edelweissfe.constraints.base.penaltylaw.CoulombFrictionPenaltyLaw`), the stick points the constraint keeps
and carries, and a block on a plane under a normal and a tangential load in an implicit and an explicit analysis.

The first part drives the constraint by hand, increment by increment, as a solver does: the connectivity is updated at
the accepted configuration (the points are paired anew), the constraint is evaluated at the new one and the state is
accepted. The lower of two hexa20 blocks (the slave) overlaps the upper one (the master) by ``OVERLAP``, so every
contact point carries the normal force :math:`k A_p\\, \\delta`, and its face is slid along the master.
"""

from pathlib import Path

import numpy as np
import pytest
import test_surfacetodeformablesurfacepenalty as surfaceContactTests
from _hexa20cube import _SIDE, _YMAX, twoBlockModel
from test_contact_restart_frozen_projection import _fields
from test_contact_restart_frozen_projection import _run as _runTheRestartDeck

import edelweissfe.utils.inputfileparser  # noqa: F401 bootstrap input language
from edelweissfe.constraints.base.constraintbase import ConstraintBase
from edelweissfe.constraints.base.penaltylaw import (
    CoulombFrictionPenaltyLaw,
    LinearPenaltyLaw,
)
from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.journal.journal import Journal
from edelweissfe.solvers.base.criticaltimestep import NextIncrement
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.facetcontactgeometry import rowDot
from edelweissfe.utils.inputfileparser import parseInputFile
from edelweissfe.utils.residualtangentcheck import (
    finiteDifferenceTangent,
    residualContributionAndTangent,
)
from edelweissfe.utils.rotations import rotationMatrixFromPseudoVector

#: The penalty per unit area, normal and tangential.
PENALTY = 1.0e4
#: The overlap of the two blocks: every point is pressed by PENALTY * OVERLAP per unit area.
OVERLAP = 0.01
#: The friction coefficient.
MU = 0.3
#: The elastic stretch of a point on the cone, mu p / k_t.
STRETCH_ON_THE_CONE = MU * OVERLAP
#: The round-off of a traction, against the normal pressure.
ATOL = 1e-12 * PENALTY * OVERLAP


class _Friction:
    """The two hexa20 blocks with friction, and the life cycle of the constraint as a solver drives it."""

    _constraint = surfaceContactTests.TestIntegratedSurfaceContact._constraint
    _addDisplacementField = surfaceContactTests.TestIntegratedSurfaceContact._addDisplacementField

    def __init__(self, contactPoints: str = "quadraturePoints", curvature: float = 0.0, **options):
        self.journal = Journal()
        self.model, slaveSurface, masterSurface = twoBlockModel(self.journal, OVERLAP)
        # both blocks bent alike along x, so that their faces match
        for node in self.model.nodes.values():
            node.coordinates[1] += curvature * (node.coordinates[0] - 0.5 * _SIDE) ** 2
        options = {"penalty": PENALTY, "mu": MU, "contactPoints": contactPoints} | options
        self.contact = self._constraint(self.model, slaveSurface, masterSurface, **options)
        self.field = self._addDisplacementField(self.model)
        self.slaveNodes = self.model.surfaces["slaveFace"][_YMAX][0].nodes

    def solution(self) -> np.ndarray:
        """The solution of the constraint's block at the state of the model."""

        return np.array([self.field["U"][self.field.indexOfNode(node)] for node in self.contact.nodes]).ravel()

    def evaluate(self) -> np.ndarray:
        """Evaluate the constraint at the state of the model (forces only), and return its residual contribution."""

        U = self.solution()
        P = np.zeros(self.contact.nDof)
        self.contact.computeKernels(U, np.zeros_like(U), P, None, None)
        return P

    def increment(self, slaveDisplacement, accept: bool = True):
        """One increment: pair the points at the accepted configuration, move the slave face to ``slaveDisplacement``
        (its nodes uniformly), evaluate, and accept."""

        self.contact.updateConnectivity(self.model)
        for node in self.slaveNodes:
            self.field["U"][self.field.indexOfNode(node)] = slaveDisplacement
        self.evaluate()
        if accept:
            self.contact.acceptLastState()

    def rotateBothBlocks(self, rotation: np.ndarray):
        """Turn both blocks, as they are now, about the origin."""

        for node in self.model.nodes.values():
            index = self.field.indexOfNode(node)
            self.field["U"][index] = rotation @ (node.coordinates + self.field["U"][index]) - node.coordinates

    @property
    def normalPressure(self) -> float:
        return PENALTY * OVERLAP

    def tangentialTractions(self) -> np.ndarray:
        """The tangential tractions on the points, (nPoints, 3): the x and z components (the normal is y)."""

        return self.contact.getTractions()[:, [0, 2]]


def test_a_point_sticks_within_the_cone_and_slips_on_it():
    """Slid by less than the stretch on the cone, every point is held where it sticks by the tangential spring, its
    traction :math:`-k_t\\, d_t`; slid further, it slips, its traction :math:`\\mu p` against its displacement from
    where it stuck, and its normal traction is untouched."""

    friction = _Friction()
    friction.increment([0.5 * STRETCH_ON_THE_CONE, -0.0, 0.0])
    nPoints = friction.contact.nPoints
    np.testing.assert_allclose(
        friction.tangentialTractions(), [[-PENALTY * 0.5 * STRETCH_ON_THE_CONE, 0.0]] * nPoints, rtol=1e-12, atol=ATOL
    )
    np.testing.assert_allclose(friction.contact.getNormalPressures(), friction.normalPressure)
    assert friction.contact.dissipatedEnergy == 0.0

    friction.increment([0.5 * STRETCH_ON_THE_CONE, 0.0, 3.0 * STRETCH_ON_THE_CONE])
    direction = np.array([0.5, 3.0]) / np.linalg.norm([0.5, 3.0])
    np.testing.assert_allclose(
        friction.tangentialTractions(),
        np.outer(np.ones(nPoints), -MU * friction.normalPressure * direction),
        rtol=1e-12,
    )
    np.testing.assert_allclose(friction.contact.getNormalPressures(), friction.normalPressure)


@pytest.mark.parametrize("contactPoints", ["quadraturePoints", "nodes"])
@pytest.mark.parametrize("slide", [0.3, 3.0], ids=["stick", "slip"])
def test_the_tangent_is_the_derivative_of_the_residual_contribution(contactPoints, slide):
    """``K == dP/dU`` by central differences, sticking and slipping; slipping, the coupling of the force on the cone to
    the gap makes it unsymmetric, as the theory says (:ref:`friction-tangent`)."""

    friction = _Friction(contactPoints)
    friction.increment([slide * STRETCH_ON_THE_CONE, 0.0, 0.2 * slide * STRETCH_ON_THE_CONE])
    contact = friction.contact
    U = friction.solution() + 1e-5 * np.random.default_rng(7).standard_normal(contact.nDof)
    dU = np.zeros_like(U)
    _, K = residualContributionAndTangent(contact, U, dU)
    dP_dU = finiteDifferenceTangent(contact, U, dU, h=1e-9)
    scale = np.abs(K).max()
    np.testing.assert_allclose(K, dP_dU, atol=1e-5 * scale)
    assert (np.abs(K - K.T).max() > 1e-3 * scale) == (slide > 1.0)


@pytest.mark.parametrize("slide", [0.3, 3.0], ids=["stick", "slip"])
def test_the_bound_holds_the_tangent_and_takes_the_stiffness_of_sticking(slide):
    """The bound of the stiffness the critical time step takes is at least the default bound of the tangent, the
    larger of the row sums of :math:`|K|` and of its symmetric part, in every row; and it is the same sticking and
    slipping, since a point that slips may stick within the next increment (the stiffness of sticking along every
    tangent direction, and the coupling of slipping also while it sticks). The increments are not accepted, so that
    the points slip at the state of the bound (an accepted slip puts them on the cone)."""

    friction = _Friction()
    friction.increment([slide * STRETCH_ON_THE_CONE, 0.0, 0.0], accept=False)
    contact = friction.contact
    U, dU = friction.solution(), np.zeros(contact.nDof)
    weights = np.random.default_rng(3).uniform(0.5, 2.0, contact.nDof)
    bound, ofTheTangent = np.zeros(contact.nDof), np.zeros(contact.nDof)
    contact.addBoundOfAbsoluteStiffnessTimes(U, dU, weights, bound, None)
    ConstraintBase.addBoundOfAbsoluteStiffnessTimes(contact, U, dU, weights, ofTheTangent, None)
    assert np.all(bound >= ofTheTangent * (1 - 1e-12))

    sticking = _Friction()
    sticking.increment([0.3 * STRETCH_ON_THE_CONE, 0.0, 0.0], accept=False)
    boundSticking = np.zeros(contact.nDof)
    sticking.contact.addBoundOfAbsoluteStiffnessTimes(sticking.solution(), dU, weights, boundSticking, None)
    # a point that sticks may slip within the next increment, and one that slips may stick: the same bound
    np.testing.assert_allclose(bound, boundSticking, rtol=1e-12)

    frictionless = _Friction(mu=0.0)
    frictionless.increment([slide * STRETCH_ON_THE_CONE, 0.0, 0.0])
    boundFrictionless = np.zeros(contact.nDof)
    frictionless.contact.addBoundOfAbsoluteStiffnessTimes(frictionless.solution(), dU, weights, boundFrictionless, None)
    assert np.all(bound >= boundFrictionless) and np.any(bound > 1.5 * boundFrictionless)


@pytest.mark.parametrize("contactPoints", ["quadraturePoints", "nodes"])
def test_the_bound_over_an_increment_that_deepens_the_contact_holds_the_tangent_of_slipping(contactPoints):
    """A point that slips now sticks at the smallest gap of the next increment, where the cone is three times as wide.
    The bound over that increment still holds the tangent now, with the coupling of slipping."""

    friction = _Friction(contactPoints)
    friction.increment([1.5 * STRETCH_ON_THE_CONE, 0.0, 0.7 * STRETCH_ON_THE_CONE], accept=False)
    contact = friction.contact
    U, zero = friction.solution(), np.zeros(contact.nDof)
    deeper = zero.reshape((-1, 3)).copy()
    deeper[: contact._nSlaveNodes, 1] = 2.0 * OVERLAP
    timeStep = TimeStep(1, 0.1, 0.1, 0.1, 0.1, 0.1)
    weights = np.random.default_rng(3).uniform(0.5, 2.0, contact.nDof)
    bound, ofTheTangent = np.zeros(contact.nDof), np.zeros(contact.nDof)
    contact.addBoundOfAbsoluteStiffnessTimes(
        U, zero, weights, bound, timeStep, NextIncrement(deeper.ravel(), zero, timeStep)
    )
    ConstraintBase.addBoundOfAbsoluteStiffnessTimes(contact, U, zero, weights, ofTheTangent, timeStep)
    assert np.all(bound >= ofTheTangent * (1 - 1e-12))


def test_a_point_held_under_a_constant_shear_does_not_creep():
    """Held at a slide within the cone, every point keeps its traction over the increments, although every update
    pairs it anew with the master point closest to it, which lies off its stick point by the stretch: the stick point
    is carried to the new master point, not reset. A stateless law would let it creep by the stretch in every
    increment."""

    friction = _Friction()
    held = [0.6 * STRETCH_ON_THE_CONE, 0.0, -0.3 * STRETCH_ON_THE_CONE]
    friction.increment(held)
    tractions = friction.tangentialTractions()
    np.testing.assert_allclose(
        tractions, [[-PENALTY * held[0], -PENALTY * held[2]]] * friction.contact.nPoints, rtol=1e-12, atol=ATOL
    )
    for _ in range(4):
        friction.increment(held)
        np.testing.assert_allclose(friction.tangentialTractions(), tractions, rtol=1e-12, atol=ATOL)
    assert friction.contact.dissipatedEnergy == 0.0


def test_slip_dissipates_mu_N_times_the_slip_and_reverses_through_the_stick_window():
    """Slid by ``D`` in increments larger than the stretch on the cone, every point slips by :math:`D - \\mu p / k_t`
    and dissipates :math:`\\mu p A_p` times that: the dissipated energy is :math:`\\mu N (D - \\mu p / k_t)`, and the
    springs store :math:`(\\mu N)^2 / (2 k_t A)`. Reversed, the points first unload through the stick window (the
    classical hysteresis): back by the stretch on the cone, they are free of tangential force, and they slip the other
    way only beyond twice that."""

    friction = _Friction()
    area = _SIDE**2
    normalForce = friction.normalPressure * area
    D = 0.0
    for _ in range(10):
        D += 2.0 * STRETCH_ON_THE_CONE
        friction.increment([D, 0.0, 0.0])
    np.testing.assert_allclose(friction.tangentialTractions()[:, 0], -MU * friction.normalPressure, rtol=1e-12)
    np.testing.assert_allclose(
        friction.contact.dissipatedEnergy, MU * normalForce * (D - STRETCH_ON_THE_CONE), rtol=1e-12
    )
    np.testing.assert_allclose(
        friction.contact.penaltyEnergy,
        0.5 * PENALTY * area * OVERLAP**2 + 0.5 * (MU * normalForce) ** 2 / (PENALTY * area),
        rtol=1e-12,
    )

    dissipated = friction.contact.dissipatedEnergy
    friction.increment([D - STRETCH_ON_THE_CONE, 0.0, 0.0])
    np.testing.assert_allclose(friction.tangentialTractions(), 0.0, atol=ATOL)
    assert friction.contact.dissipatedEnergy == dissipated
    friction.increment([D - 2.5 * STRETCH_ON_THE_CONE, 0.0, 0.0])
    np.testing.assert_allclose(friction.tangentialTractions()[:, 0], MU * friction.normalPressure, rtol=1e-12)
    np.testing.assert_allclose(
        friction.contact.dissipatedEnergy - dissipated, MU * normalForce * 0.5 * STRETCH_ON_THE_CONE, rtol=1e-12
    )


def test_the_stick_point_is_carried_over_the_facets_of_the_master():
    """Slid over the master, across facets, and then held: every point keeps the force on the cone, against the slide.
    Every update pairs it with another master point, of another facet for some; its stick point stays where it is in
    space. (The slide keeps every point over the master face, which is as large as the slave face.)"""

    friction = _Friction()
    pairingAtTheStart = friction.contact._assignedFacetIdx.copy()
    for D in np.linspace(0.025, 0.15, 6):
        friction.increment([D, 0.0, 0.5 * D])
    assert np.any(friction.contact._assignedFacetIdx != pairingAtTheStart)
    tractions = friction.tangentialTractions()
    direction = np.array([1.0, 0.5]) / np.linalg.norm([1.0, 0.5])
    np.testing.assert_allclose(
        tractions, np.outer(np.ones(friction.contact.nPoints), -MU * friction.normalPressure * direction), rtol=1e-9
    )
    for _ in range(3):
        friction.increment([0.15, 0.0, 0.075])
        np.testing.assert_allclose(friction.tangentialTractions(), tractions, rtol=1e-9, atol=1e-9 * PENALTY)


@pytest.mark.parametrize("contactPoints", ["quadraturePoints", "nodes"])
@pytest.mark.parametrize("slide", [0.6, 3.0], ids=["stick", "slip"])
@pytest.mark.parametrize("axis", [[0.0, 1.0, 0.0], [1.0, 2.0, -1.0]], ids=["aboutTheNormal", "aboutATiltedAxis"])
def test_the_friction_rotates_with_the_bodies(axis, slide, contactPoints):
    """Loaded in friction and paired anew, both bodies turn together by a large angle, without any relative motion.
    Paired anew in the turned configuration, every point carries its old traction, turned with the bodies: its stick
    point is a point of the master and moves with it."""

    friction = _Friction(contactPoints)
    held = [slide * STRETCH_ON_THE_CONE, 0.0, -0.5 * slide * STRETCH_ON_THE_CONE]
    friction.increment(held)
    friction.increment(held)
    tractions, dissipated = friction.contact.getTractions(), friction.contact.dissipatedEnergy
    assert np.linalg.norm(friction.tangentialTractions(), axis=1).min() > 0.5 * MU * friction.normalPressure

    rotation = rotationMatrixFromPseudoVector(np.deg2rad(40.0) * np.array(axis) / np.linalg.norm(axis))
    friction.rotateBothBlocks(rotation)
    friction.contact.updateConnectivity(friction.model)
    friction.evaluate()
    friction.contact.acceptLastState()
    np.testing.assert_allclose(friction.contact.getTractions(), tractions @ rotation.T, atol=1e3 * ATOL)
    np.testing.assert_allclose(friction.contact.dissipatedEnergy, dissipated, atol=1e-12)


def test_the_friction_rotates_with_the_bodies_without_a_new_pairing():
    """As above, about the normal and evaluated with the pairing of the start, where every point rests on its master
    point."""

    friction = _Friction()
    friction.increment([0.6 * STRETCH_ON_THE_CONE, 0.0, -0.3 * STRETCH_ON_THE_CONE])
    tractions = friction.contact.getTractions()
    rotation = rotationMatrixFromPseudoVector(np.deg2rad(40.0) * np.array([0.0, 1.0, 0.0]))
    friction.rotateBothBlocks(rotation)
    friction.evaluate()
    np.testing.assert_allclose(friction.contact.getTractions(), tractions @ rotation.T, atol=1e3 * ATOL)


@pytest.mark.parametrize("contactPoints", ["quadraturePoints", "nodes"])
def test_a_point_sticks_where_it_is_paired_first_on_a_curved_face(contactPoints):
    """Two blocks with matching curved faces, overlapping at the start and not moved: no point has slid, so none
    carries a tangential traction. The master point of a contact point is the closest point of the *flat* facet mapped
    onto the curved parent face, and lies beside the point, not only above it."""

    friction = _Friction(contactPoints, curvature=0.1)
    friction.evaluate()
    contact = friction.contact
    normals = contact._frozenNormals
    normalPressures = contact.getNormalPressures()
    assert np.ptp(normals[:, 0]) > 0.1 and np.all(normalPressures > 0.0)
    tangential = contact.getTractions() - rowDot(contact.getTractions(), normals)[:, None] * normals
    np.testing.assert_allclose(tangential, 0.0, atol=1e3 * ATOL)


def test_a_point_that_closes_beside_the_master_sticks_where_it_was_paired():
    """The slave face comes from beyond the search distance, shifted along the master so that some points overhang its
    edge, no farther than the master goes on beyond it, and closes in the increment in which it is paired first, straight
    along the normal: no point has slid, so none carries a tangential traction, also none beyond the edge, whose closest
    master point lies on the edge."""

    friction = _Friction(searchDistance=0.3 * _SIDE)
    shift = 0.1 * _SIDE
    friction.increment([shift, -0.5 * _SIDE, 0.0])
    friction.increment([shift, -0.1 * _SIDE, 0.0])
    assert friction.contact.numberOfPointsWithASpring == 0
    friction.increment([shift, 0.0, 0.0])
    assert friction.contact.numberOfPointsWithASpring == friction.contact.nPoints
    np.testing.assert_allclose(friction.tangentialTractions(), 0.0, atol=1e3 * ATOL)


def test_a_point_that_opens_forgets_its_stick_point():
    """A point that lifts off carries no force, and its stick point follows it: pressed back where it stuck, it carries
    no tangential force."""

    friction = _Friction()
    friction.increment([0.5 * STRETCH_ON_THE_CONE, 0.0, 0.0])
    friction.increment([0.5 * STRETCH_ON_THE_CONE, -2.0 * OVERLAP, 0.0])
    assert friction.contact.numberOfPointsWithASpring == 0
    friction.increment([0.5 * STRETCH_ON_THE_CONE, 0.0, 0.0])
    np.testing.assert_allclose(friction.tangentialTractions(), 0.0, atol=ATOL)
    np.testing.assert_allclose(friction.contact.getNormalPressures(), friction.normalPressure)


def test_after_a_new_mesh_of_the_master_a_point_sticks_where_it_is():
    """A new mesh of the master does not hand the stick points on: at the next update, every point sticks where it is,
    without a tangential traction. Its pressure and the energy dissipated so far stay, and a further slide loads the
    tangential springs from there."""

    class NewMeshOfTheMaster:
        def touchesSurface(self, surfaceName: str) -> bool:
            return surfaceName == "masterFace"

    friction = _Friction()
    contact = friction.contact
    friction.increment([3.0 * STRETCH_ON_THE_CONE, 0.0, 0.0])
    dissipated = contact.dissipatedEnergy
    assert dissipated > 0.0 and np.abs(friction.tangentialTractions()).max() > 0.9 * MU * friction.normalPressure

    contact.refresh(friction.model, NewMeshOfTheMaster())
    friction.increment([3.0 * STRETCH_ON_THE_CONE, 0.0, 0.0])
    np.testing.assert_allclose(friction.tangentialTractions(), 0.0, atol=1e3 * ATOL)
    np.testing.assert_allclose(contact.getNormalPressures(), friction.normalPressure)
    assert contact.dissipatedEnergy == dissipated

    friction.increment([3.5 * STRETCH_ON_THE_CONE, 0.0, 0.0])
    np.testing.assert_allclose(
        friction.tangentialTractions(),
        [[-PENALTY * 0.5 * STRETCH_ON_THE_CONE, 0.0]] * contact.nPoints,
        rtol=1e-9,
        atol=1e3 * ATOL,
    )


@pytest.mark.parametrize("law", ["clearance", "tabular"])
def test_a_point_slips_on_the_cone_of_a_law_that_closes_before_the_surfaces_touch(law, tmp_path):
    """Lifted off the master by the overlap, a point is at the gap OVERLAP, below the clearance 2 OVERLAP: it is pressed
    by PENALTY * OVERLAP, sticks while the slide is short, and slips with mu times this pressure. A table of pressures
    that is the same law gives the same."""

    if law == "clearance":
        options = {"clearance": 2 * OVERLAP}
    else:
        (tmp_path / "table.txt").write_text(f"0.0, {-2 * OVERLAP}\n{2 * OVERLAP * PENALTY}, 0.0\n")
        options = {
            "penalty": None,
            "tangentPenalty": PENALTY,
            "contactType": "tabular",
            "pressureOverclosureTable": str(tmp_path / "table.txt"),
        }
    friction = _Friction(**options)
    apart = np.array([0.0, -2 * OVERLAP, 0.0])
    friction.increment(apart)
    np.testing.assert_allclose(friction.contact.getNormalPressures(), friction.normalPressure, rtol=1e-9)

    along = np.array([1.0, 0.0, 0.0])
    for slide, traction in ((0.5, 0.5), (3.0, 1.0)):
        friction.increment(apart + slide * STRETCH_ON_THE_CONE * along)
        magnitudes = np.linalg.norm(friction.tangentialTractions(), axis=1)
        np.testing.assert_allclose(magnitudes, traction * MU * friction.normalPressure, rtol=1e-9)


def test_friction_with_a_table_needs_a_tangent_penalty(tmp_path):
    (tmp_path / "table.txt").write_text("0.0, 0.0\n100.0, 0.01\n")
    with pytest.raises(ValueError, match="needs a tangentPenalty"):
        _Friction(penalty=None, contactType="tabular", pressureOverclosureTable=str(tmp_path / "table.txt"))


def test_an_iterate_that_is_not_accepted_moves_no_stick_point():
    """Only the evaluation of an accepted increment moves the stick points: an iterate, or an increment cut back,
    leaves them where they were."""

    friction = _Friction()
    friction.increment([0.5 * STRETCH_ON_THE_CONE, 0.0, 0.0])
    tractions = friction.tangentialTractions()
    friction.increment([5.0 * STRETCH_ON_THE_CONE, 0.0, 0.0], accept=False)
    friction.increment([0.5 * STRETCH_ON_THE_CONE, 0.0, 0.0], accept=False)
    np.testing.assert_allclose(friction.tangentialTractions(), tractions, rtol=1e-12, atol=ATOL)
    assert friction.contact.dissipatedEnergy == 0.0


def test_a_checkpoint_continues_the_stick_points_and_the_dissipated_energy():
    """A constraint restored from a checkpoint has the stick points and the dissipated energy of the one that wrote it,
    and continues as it would have."""

    friction = _Friction()
    for D in (1.0, 2.0, 2.5):
        friction.increment([D * STRETCH_ON_THE_CONE, 0.0, 0.0])
    data = friction.contact.getRestartData()

    restored = _Friction()
    restored.increment([-3.0 * STRETCH_ON_THE_CONE, 0.0, 0.0])
    restored.field["U"][:] = friction.field["U"]
    restored.contact.setRestartData(data)
    assert restored.contact.dissipatedEnergy == friction.contact.dissipatedEnergy
    for each in (friction, restored):
        each.increment([2.0 * STRETCH_ON_THE_CONE, 0.0, 0.0])
    np.testing.assert_array_equal(restored.tangentialTractions(), friction.tangentialTractions())
    assert restored.contact.dissipatedEnergy == friction.contact.dissipatedEnergy


def test_the_explicit_forces_are_the_implicit_ones():
    friction = _Friction()
    friction.increment([3.0 * STRETCH_ON_THE_CONE, 0.0, STRETCH_ON_THE_CONE])
    U = friction.solution()
    P, PExplicit = np.zeros(friction.contact.nDof), np.zeros(friction.contact.nDof)
    friction.contact.computeKernels(U, np.zeros_like(U), P, None, None)
    friction.contact.computeKernelsExplicit(U, np.zeros_like(U), PExplicit, None)
    np.testing.assert_array_equal(PExplicit, P)


def test_friction_is_for_contact_with_a_non_negative_coefficient():
    with pytest.raises(ValueError, match="never slides"):
        _Friction(contactType="tied")
    with pytest.raises(ValueError, match="must not be negative"):
        _Friction(mu=-0.1)
    with pytest.raises(ValueError, match="Constraint '.*': The tangential penalty must be positive"):
        _Friction(tangentPenalty=0.0)
    with pytest.raises(ValueError, match="Constraint '.*': tangentPenalty .* needs mu > 0"):
        _Friction(mu=0.0, tangentPenalty=1.0e3)
    assert isinstance(_Friction().contact.law, CoulombFrictionPenaltyLaw)
    assert isinstance(_Friction(mu=0.0).contact.law, LinearPenaltyLaw)


def test_the_law_returns_to_the_cone_in_2d_and_3d():
    """The law alone, on single points: the elastic predictor within the cone, the force on the cone beyond it, the slip
    that puts the stick point there, and in 3D the transverse spring of the slip tangent, :math:`\\mu |f_n| / d`."""

    law = CoulombFrictionPenaltyLaw(LinearPenaltyLaw(10.0), 0.5, tangentPenalty=20.0)
    for normal, stretch in (([0.0, 1.0], [0.3, -0.1]), ([0.0, 0.0, 1.0], [0.3, 0.4, -0.1])):
        normal, stretch = np.array([normal]), np.array([stretch])
        gap = stretch @ normal[0]
        springs = law.springs(np.array([1.0]), gap, normal, stretch)
        normalForce = 10.0 * gap[0]
        tangential = stretch[0] - gap[0] * normal[0]
        length = np.linalg.norm(tangential)
        along = springs[1]
        np.testing.assert_allclose(along.directions[0], tangential / length)
        np.testing.assert_allclose(along.forces[0], 0.5 * -normalForce)
        np.testing.assert_allclose(along.stiffness[0], 0.0)
        np.testing.assert_allclose(along.couplingStiffness[0], -0.5 * 10.0)
        np.testing.assert_allclose(along.stiffnessOfTheBound[0], 20.0)
        np.testing.assert_allclose(along.couplingStiffnessOfTheBound[0], -0.5 * 10.0)
        springsWithTheSlips, slips = law.springsAndSlips(np.array([1.0]), gap, normal, stretch)
        np.testing.assert_array_equal(springsWithTheSlips[1].forces, along.forces)
        np.testing.assert_allclose(slips[0], (length - 0.5 * -normalForce / 20.0) * tangential / length)
        assert len(springs) == len(normal[0])
        if len(springs) == 3:
            np.testing.assert_allclose(springs[2].stiffness[0], 0.5 * -normalForce / length)

        withinTheCone = 0.01 * tangential + gap[0] * normal[0]
        _, along, *_ = law.springs(np.array([1.0]), gap, normal, withinTheCone[None, :])
        np.testing.assert_allclose(along.forces[0], 20.0 * 0.01 * length)
        np.testing.assert_allclose(along.stiffness[0], 20.0)
        assert along.couplingStiffness is None
        # it may slip within the next increment: the bound takes the coupling of slipping
        np.testing.assert_allclose(along.couplingStiffnessOfTheBound[0], -0.5 * 10.0)
        np.testing.assert_array_equal(law.springsAndSlips(np.array([1.0]), gap, normal, withinTheCone[None, :])[1], 0.0)

    with pytest.raises(TypeError, match="displacementsFromRest"):
        law.springs(np.array([1.0]), np.array([-0.1]), np.array([[0.0, 1.0]]))


# --- A block on a plane: the implicit and the explicit solver ----------------------------------------------------

_BLOCK_ON_A_PLANE = """
*material, name=LinearElastic, id=linearelastic, provider=edelweiss
{E}, 0.3, 1.0
*job, name=friction, domain=2d
*solver, solver={solver}, name=theSolver
{solverOptions}
*modelGenerator, generator=planeRectQuad, name=plane
nX=8
nY=1
x0=-1
y0=-0.5
l=4
h=0.5
elType=CPE4
elProvider=edelweiss
*modelGenerator, generator=planeRectQuad, name=block
nX=2
nY=2
x0=0
y0=0
l=0.6
h=0.6
elType=CPE4
elProvider=edelweiss
*modelGenerator, generator=surfaceElementGenerator, name=gen1
surface=block_bottom
name=slaveSurf
*modelGenerator, generator=surfaceElementGenerator, name=gen2
surface=plane_top
name=masterSurf
*section, name=section1, thickness=1.0, material=linearelastic, type=plane
plane_all
block_all
*constraint, name=contact, type=surfaceToDeformableSurfacePenalty
slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=1e5, type=linear, searchDistance=0.2, mu={mu}
{steps}
"""


def _blockOnAPlane(directory: Path, solver: str, solverOptions: str, steps: str, E: float = 1.8e4, mu: float = MU):
    path = directory / f"{solver}.inp"
    path.write_text(_BLOCK_ON_A_PLANE.format(solver=solver, solverOptions=solverOptions, steps=steps, E=E, mu=mu))
    model, _ = finiteElementSimulation(parseInputFile(str(path)), verbose=False, suppressPlots=True)
    return model


def _meanDisplacement(model, nodeSet: str) -> np.ndarray:
    field = model.nodeFields["displacement"]
    return np.mean([field["U"][field.indexOfNode(node)] for node in model.nodeSets[nodeSet]], axis=0)


def _implicitStep(maxInc: float, dragged: float, pressed: float) -> str:
    """A step of the implicit analysis: the bottom of the plane held, the top of the block moved by ``dragged`` along
    the plane and ``pressed`` into it over the step."""

    return f"""
*step, solver=theSolver
maxInc={maxInc}, minInc=1e-6, maxNumInc=100, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixPlane, nSet=plane_bottom, field=displacement, 1=0.0, 2=0.0
>>dirichlet, name=holdBlock, nSet=block_top, field=displacement, 1={dragged}, 2={pressed}
"""


def test_implicit_a_block_dragged_over_a_plane_slips_on_the_cone_and_sticks_when_held(tmp_path):
    """Pressed onto the plane by its top, the block is dragged by its top far beyond the stretch on the cone: every
    point slips, its tangential traction mu times its pressure, and the friction dissipates about mu N times the slip of
    the bottom of the block. Then it is held: in the first two increments the points, paired anew on the bent plane,
    settle (the normals and the stick points are those of the plane at the start of an increment); in six more
    increments, each pairing them anew, nothing changes: it does not creep, and nothing more is dissipated."""

    pressAndDrag = _implicitStep(0.5, 0.0, -0.002) + _implicitStep(0.1, 0.2, 0.0)
    dragged = _blockOnAPlane(tmp_path, "NIST", "", pressAndDrag)
    contact = dragged.constraints["contact"]
    pressures = contact.getNormalPressures()
    tractions = contact.getTractions()
    tangential = np.sqrt(np.einsum("ij,ij->i", tractions, tractions) - pressures**2)
    assert np.all(pressures > 0.0)
    np.testing.assert_allclose(tangential, MU * pressures, rtol=1e-8)
    np.testing.assert_allclose(contact.contactForceOnMaster, -contact.contactForceOnSlave, rtol=1e-12)
    normalForce = contact.totalNormalForce
    slip = _meanDisplacement(dragged, "block_bottom")[0] + MU * normalForce / (1e5 * 0.6)
    np.testing.assert_allclose(contact.dissipatedEnergy, MU * -normalForce * slip, rtol=2e-2)

    heldTwice = _blockOnAPlane(tmp_path, "NIST", "", pressAndDrag + _implicitStep(0.5, 0.0, 0.0))
    heldEightTimes = _blockOnAPlane(tmp_path, "NIST", "", pressAndDrag + _implicitStep(0.125, 0.0, 0.0))
    # the displacements to round-off, the forces to the tolerance of the Newton iteration
    for name, rtol in (("U", 1e-9), ("P", 1e-6)):
        np.testing.assert_allclose(
            heldEightTimes.nodeFields["displacement"][name],
            heldTwice.nodeFields["displacement"][name],
            rtol=rtol,
            atol=1e-12,
        )
    assert heldEightTimes.constraints["contact"].dissipatedEnergy == heldTwice.constraints["contact"].dissipatedEnergy
    assert heldTwice.constraints["contact"].dissipatedEnergy == contact.dissipatedEnergy


def test_explicit_a_pulled_block_slides_with_the_force_less_mu_N_and_a_pushed_one_sticks(tmp_path):
    """Pressed onto the plane by a force ``N`` and pulled along it by ``T``, both from the start: beyond the cone,
    :math:`T > \\mu N`, the momentum of the block grows by :math:`(T - \\mu N)\\, t`, its center moves by
    :math:`(T - \\mu N)\\, t^2 / (2 m)`, and the friction dissipates :math:`\\mu N` times the slip; within it, the
    block sticks. Every contact force acts on both sides, equal and opposite."""

    mass, N, duration = 0.36, 1.0, 1.0

    def pulledBy(T: float, amplitude: str) -> tuple:
        steps = f"""
*step, type=adaptiveForExplicitSimulations, solver=theSolver
maxInc=1, minInc=1e-12, maxNumInc=100000, maxIter=25, stepLength={duration}
>>dirichlet, name=fixPlane, nSet=plane_bottom, field=displacement, 1=0.0, 2=0.0
>>nodeforces, name=press, nSet=block_top, field=displacement, 2={-N / 3}, f(t)={amplitude}
>>nodeforces, name=pull, nSet=block_top, field=displacement, 1={T / 3}, f(t)={amplitude}
"""
        options = "courant-number=0.8\noutput-frequency=1000\ncontact-update-frequency=1"
        model = _blockOnAPlane(tmp_path, "NED", options, steps)
        return model, model.constraints["contact"]

    # Both at once, from the start: the block bounces on the normal springs, its normal force between 0 and 2 N, and
    # slips throughout, since T = 2 mu N; the normal force is N on average, by the balance of momentum normal to the
    # plane.
    T = 2.0 * MU * N
    model, contact = pulledBy(T, "1")
    # the center of the block: its nodes weighted by their lumped masses (corner, edge and inner of a 2 x 2 mesh)
    field = model.nodeFields["displacement"]
    weightOf = {1: 1.0, 2: 2.0, 4: 4.0}
    adjacent = {}
    for element in model.elementSets["block_all"]:
        for node in element.nodes:
            adjacent[node] = adjacent.get(node, 0) + 1
    centre = sum(weightOf[n] * field["U"][field.indexOfNode(node)] for node, n in adjacent.items()) / 16.0
    np.testing.assert_allclose(centre[0], (T - MU * N) * duration**2 / (2.0 * mass), rtol=2e-2)
    # the block rocks, pulled by its top: its bottom, which slips, lags behind its centre
    np.testing.assert_allclose(
        contact.dissipatedEnergy, MU * N * _meanDisplacement(model, "block_bottom")[0], rtol=2e-2
    )
    np.testing.assert_allclose(contact.contactForceOnMaster, -contact.contactForceOnSlave, rtol=1e-12, atol=1e-14)

    # Both ramped up together, slowly against the bounce: within the cone throughout, the block sticks.
    model, contact = pulledBy(0.25 * MU * N, "t")
    assert abs(_meanDisplacement(model, "block_bottom")[0]) < 1e-4
    assert contact.dissipatedEnergy < 1e-9 * MU * N


@pytest.mark.parametrize("constraintType", ["surfaceToDeformableSurfacePenalty", "nodeToDeformableSurfacePenalty"])
def test_an_explicit_run_with_friction_resumed_from_a_checkpoint_is_the_uninterrupted_one(constraintType, tmp_path):
    """The explicit contact of the restart tests of the contact (two blocks pressed together, the search every 7
    increments, checkpoints every increment), with friction: resumed at increment 250 of 300, it ends bitwise where the
    uninterrupted run ends; the history of the friction and the dissipated energy are in the checkpoint."""

    friction = "mu=0.3, tangentPenalty=5e4\n"
    reference = _runTheRestartDeck(tmp_path, "full", constraintType, 300, friction)

    writer = (
        f"*output, type=restart, name=restart\nwriteInterval=1, baseName={tmp_path / 'ckpt'}, numberOfFilesToKeep=1\n"
    )
    _runTheRestartDeck(tmp_path, "truncated", constraintType, 250, friction + writer)
    (checkpoint,) = tmp_path.glob("ckpt_*.h5")
    resumed = _runTheRestartDeck(
        tmp_path, "resumed", constraintType, 300, friction + f"*restart, readFrom={checkpoint}"
    )

    assert reference.constraints["contact"].dissipatedEnergy > 0.0
    assert resumed.constraints["contact"].dissipatedEnergy == reference.constraints["contact"].dissipatedEnergy
    resumedFields = _fields(resumed)
    for key, values in _fields(reference).items():
        assert np.array_equal(resumedFields[key], values), key
