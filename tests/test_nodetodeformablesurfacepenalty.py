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
"""Unit tests of the node-to-surface contact constraint (:mod:`edelweissfe.constraints.nodetodeformablesurfacepenalty`).

Its Coulomb friction is the shared law of :mod:`edelweissfe.utils.contactfriction`; what is checked here
is the node-to-surface mapping onto it -- the consistent tangent of the assembled residual in stick
and slip, and the friction cone in terms of the reported pressure and traction --, the augmented
Lagrangian at an open gap, the clearance and the pressure-overclosure table, and the bound of its
stiffness for ``NED``'s critical time step, from the springs of its force.
"""

import os
import tempfile
import unittest

import numpy as np
import pytest
from _hexa20cube import twoBlockModel  # noqa: E402  (tests/ is on sys.path)

import edelweissfe.utils.inputfileparser  # noqa: F401 bootstrap input language
from edelweissfe.config.elementlibrary import getElementClass
from edelweissfe.constraints.base.constraintbase import ConstraintBase
from edelweissfe.constraints.nodetodeformablesurfacepenalty import (
    Constraint as NodeToSurfaceContact,
)
from edelweissfe.constraints.nodetodeformablesurfacepenalty import (
    NodeToDeformableSurfacePenaltySchema,
)
from edelweissfe.journal.journal import Journal
from edelweissfe.numerics.systemmatrixcontributor import countEntriesOfBlock
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.solvers.base.criticaltimestep import NextIncrement
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.contactfriction import SLIP, STICK


class TestNodeToSurfaceFriction(unittest.TestCase):
    """The node-to-surface contact on two hexa20 blocks; :class:`TestNodeToSurfaceFriction2D` runs every
    test again on two CPE8 squares, whose edges are Line2 facets."""

    #: The dimension of the two-block model, see :func:`twoBlockModel`.
    DIMENSION = 3

    def setUp(self):
        self.journal = Journal()

    def _constraint(self, sliding="small", contactType="quadratic", **options) -> NodeToSurfaceContact:
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05, dimension=self.DIMENSION)
        configuration = NodeToDeformableSurfacePenaltySchema(
            penalty=1.0e4, searchDistance=1.0, sliding=sliding, contactType=contactType, **options
        )
        constraint = NodeToSurfaceContact(
            "theContact", model, slaveSurface, masterSurface, self.journal, configuration=configuration
        )
        constraint.updateConnectivity(model)
        self.model = model
        return constraint

    def test_the_quadratic_modulus_is_not_a_tangential_modulus(self):
        """Under type=quadratic the penalty is a pressure per length^2 and cannot be the default eps_T of a
        constant tangential modulus (the shared check of CoulombFriction.setNormalLaw)."""
        with self.assertRaisesRegex(ValueError, "Give tangentPenalty"):
            self._constraint(mu=0.3, slipTolerance=0.0)
        self._constraint(mu=0.3, slipTolerance=0.0, tangentPenalty=1e3)

    @staticmethod
    def _slaveBlocks(constraint) -> list:
        """The local DOF offset of each slave node, and of its facet block (None if unassigned)."""

        blocks, offset = [], 0
        for s in range(constraint.nSlaves):
            pStart = offset
            offset += constraint.nDim
            fStart = None
            if constraint._assignedFacetIdx[s] is not None:
                fStart = offset
                offset += len(constraint.facetElements[constraint._assignedFacetIdx[s]].nodes) * constraint.nDim
            blocks.append((pStart, fStart, offset))
        return blocks

    def _slide(self, constraint, amount) -> np.ndarray:
        """Moves every slave node by ``amount`` in x (tangential), plus a little noise everywhere."""

        U = 1e-4 * np.random.default_rng(3).standard_normal(constraint.nDof)
        for pStart, _, _ in self._slaveBlocks(constraint):
            U[pStart] += amount
        return U

    def _forces(self, constraint, U, dU) -> np.ndarray:
        """The contact forces on the nodes, the negative of the constraint's residual contribution."""

        P = np.zeros(constraint.nDof)
        constraint.computeKernels(U, dU, P, None, None)
        return -P

    def _assembledTangent(self, constraint, U, dU) -> np.ndarray:
        flat = np.zeros(countEntriesOfBlock(constraint))
        view = constraint.shapeBlock(flat)
        constraint.computeKernels(U, dU, np.zeros(constraint.nDof), view, None)

        K = np.zeros((constraint.nDof, constraint.nDof))
        activeIdx = 0
        for pStart, fStart, end in self._slaveBlocks(constraint):
            if fStart is None:
                continue
            p, f = np.arange(pStart, fStart), np.arange(fStart, end)
            K[np.ix_(p, p)] += view.K_pp[activeIdx]
            K[np.ix_(f, f)] += view.K_ff[activeIdx]
            K[np.ix_(p, f)] += view.K_pf[activeIdx]
            K[np.ix_(f, p)] += view.K_fp[activeIdx]
            activeIdx += 1
        return K

    def _checkTangent(self, slide, expectedState, **options):
        constraint = self._constraint(**options)
        U = self._slide(constraint, slide)
        K = self._assembledTangent(constraint, U, U)
        loaded = constraint.getNormalPressures() > 0.0
        self.assertTrue(loaded.any(), "no slave node is in contact -- test is vacuous")
        np.testing.assert_array_equal(constraint._friction.slipState[loaded], expectedState)

        h = 1e-8
        numeric = np.zeros_like(K)
        for j in range(constraint.nDof):
            step = np.zeros(constraint.nDof)
            step[j] = h
            plus = self._forces(constraint, U + step, U + step)
            minus = self._forces(constraint, U - step, U - step)
            numeric[:, j] = -(plus - minus) / (2.0 * h)
        np.testing.assert_array_equal(constraint._friction.slipState[loaded], expectedState, "state flipped")
        scale = np.abs(K).max()
        np.testing.assert_allclose(K / scale, numeric / scale, atol=1e-6)
        return constraint

    def test_the_elastic_slip_is_taken_over_the_element_faces(self):
        """slipTolerance is a fraction of the size of the slave element faces -- here one face of side
        2 -- as in Abaqus/Standard, not of the facets the generator cuts it into."""
        constraint = self._constraint(mu=0.3, slipTolerance=0.05)
        self.assertAlmostEqual(constraint._friction.elasticSlip, 0.05 * 2.0)

    def test_the_stick_tangent_differentiates_the_residual(self):
        self._checkTangent(1e-5, STICK, mu=10.0)

    def test_the_finite_sliding_tangent_differentiates_the_residual(self):
        """Frictionless, under sliding=finite: the gap, its gradient and its Hessian are re-evaluated
        at every iterate (line2/tria3GapGradientHessian), and the tangent carries the geometric term
        f_n H. The slave nodes are moved inside their facets, off the seams, so that no projection
        leaves its facet under the perturbation."""

        constraint = self._constraint(sliding="finite", contactType="linear")
        U = self._slide(constraint, 0.1)
        K = self._assembledTangent(constraint, U, U)
        self.assertTrue((constraint._normalForceCurrent < 0.0).any(), "no slave node is in contact -- test is vacuous")
        h = 1e-7
        numeric = np.zeros_like(K)
        for j in range(constraint.nDof):
            step = np.zeros(constraint.nDof)
            step[j] = h
            numeric[:, j] = -(
                self._forces(constraint, U + step, U + step) - self._forces(constraint, U - step, U - step)
            )
            numeric[:, j] /= 2.0 * h
        scale = np.abs(K).max()
        np.testing.assert_allclose(K / scale, numeric / scale, atol=1e-6)

    def test_the_slip_tangent_differentiates_the_residual(self):
        constraint = self._checkTangent(5e-2, SLIP, mu=0.3)
        loaded = constraint.getNormalPressures() > 0.0
        np.testing.assert_allclose(
            constraint.getTangentialTractions()[loaded], 0.3 * constraint.getNormalPressures()[loaded], rtol=1e-12
        )

    def test_the_slip_tolerance_tangent_differentiates_the_residual(self):
        self._checkTangent(1e-3, STICK, mu=0.3, slipTolerance=0.05)
        # Clearly beyond the elastic slip of 0.05 * 2 = 0.1 (one slave face of side 2), not on it:
        # at 0.1 the noise of _slide decides.
        self._checkTangent(3e-1, SLIP, mu=0.3, slipTolerance=0.05)

    def test_slip_tolerance_is_refused_explicitly(self):
        constraint = self._constraint(mu=0.3, slipTolerance=0.005)
        U = np.zeros(constraint.nDof)
        with self.assertRaises(NotImplementedError):
            constraint.computeKernelsExplicit(U, U, np.zeros(constraint.nDof), None)

    def test_a_restart_keeps_the_crease_decision_of_the_uninterrupted_run(self):
        """The frozen normals are history: the first connectivity update after a restart compares
        against them whether a point slid over a crease and loses its frictional history. Here the
        last normals are turned by 90 degrees, so the uninterrupted run discards the history; the
        restarted one must do the same, which it does only if the checkpoint carries the normals."""

        constraint = self._constraint(mu=10.0)
        U = self._slide(constraint, 1e-5)
        self._forces(constraint, U, U)
        constraint.acceptLastState()
        held = np.linalg.norm(constraint._friction.tractionConverged, axis=1) > 0.0
        self.assertTrue(held.any(), "no frictional history -- test is vacuous")
        for k, normal in enumerate(constraint._frozenNormals):
            if normal is None:
                continue
            if self.DIMENSION == 2:
                constraint._frozenNormals[k] = np.array([-normal[1], normal[0]])
            else:
                constraint._frozenNormals[k] = np.cross(
                    normal, [0.0, 0.0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0.0, 0.0]
                )
            constraint._frozenNormals[k] /= np.linalg.norm(constraint._frozenNormals[k])
        checkpoint = {k: v.copy() for k, v in constraint.getRestartData().items()}
        uninterruptedModel = self.model

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05, dimension=self.DIMENSION)
        restored = NodeToSurfaceContact(
            "theContact",
            model,
            slaveSurface,
            masterSurface,
            self.journal,
            configuration=NodeToDeformableSurfacePenaltySchema(
                penalty=1.0e4, searchDistance=1.0, sliding="small", contactType="quadratic", mu=10.0
            ),
        )
        restored.setRestartData(checkpoint)

        constraint.updateConnectivity(uninterruptedModel)
        restored.updateConnectivity(model)
        np.testing.assert_array_equal(constraint._friction.tractionConverged[held], 0.0)
        np.testing.assert_array_equal(restored._friction.tractionConverged, constraint._friction.tractionConverged)


class TestNodeToSurfaceFriction2D(TestNodeToSurfaceFriction):
    """Every test of :class:`TestNodeToSurfaceFriction` on two CPE8 squares: Line2 facets with
    Simpson's tributary areas, the 2D tangent plane (a line), and the 2D gap Hessian of
    line2GapGradientHessian under finite sliding."""

    DIMENSION = 2


class TestNodeToSurfaceAugmentedLagrange(unittest.TestCase):
    """The normal force of the augmented constraint is the Macaulay bracket of the augmented trial
    force, N = min(0, lambda + penalty A g) (Simo & Laursen 1992, Eqs. 3.16 and B.3): at an open gap
    a multiplier not yet released presses only up to the gap -lambda / (penalty A), and so does the
    friction cone."""

    def test_an_unreleased_multiplier_presses_only_within_its_reach(self):
        for dimension in (3, 2):
            with self.subTest(dimension=dimension):
                self._checkReach(dimension)

    def _checkReach(self, dimension):
        journal = Journal()
        opening = 1e-3
        model, slaveSurface, masterSurface = twoBlockModel(journal, penetration=-opening, dimension=dimension)
        configuration = NodeToDeformableSurfacePenaltySchema(
            penalty=1.0e4, searchDistance=1.0, sliding="small", contactType="linear", augmentedLagrange=True, mu=0.3
        )
        constraint = NodeToSurfaceContact(
            "theContact", model, slaveSurface, masterSurface, journal, configuration=configuration
        )
        constraint.updateConnectivity(model)
        assigned = np.array([a is not None for a in constraint._assignedFacetIdx])
        areas = constraint.tributaryAreas
        reach = constraint.penalty * areas * opening

        U = np.zeros(constraint.nDof)
        for factor, expectedForce in ((2.0, -reach), (0.5, 0.0 * reach)):
            constraint._lambdaN[:] = -factor * reach
            PExt = np.zeros(constraint.nDof)
            constraint.computeKernels(U, U, PExt, None, None)
            loaded = assigned & (areas > 0.0)
            self.assertTrue(loaded.any(), "no assigned slave -- test is vacuous")
            np.testing.assert_allclose(constraint._normalForceCurrent[loaded], expectedForce[loaded], rtol=1e-6)
            if factor < 1.0:
                np.testing.assert_array_equal(PExt, 0.0)
                np.testing.assert_array_equal(constraint.getTangentialTractions(), 0.0)


class TestNodeToSurfaceNormalLaw(unittest.TestCase):
    """The clearance and the pressure-overclosure table of Abaqus' *Surface Behavior (Abaqus Keywords Guide
    2027x, *SURFACE BEHAVIOR) in the node-to-surface contact."""

    def _normalForces(self, opening, **options):
        journal = Journal()
        model, slaveSurface, masterSurface = twoBlockModel(journal, penetration=-opening)
        configuration = NodeToDeformableSurfacePenaltySchema(searchDistance=1.0, sliding="small", **options)
        constraint = NodeToSurfaceContact(
            "theContact", model, slaveSurface, masterSurface, journal, configuration=configuration
        )
        constraint.updateConnectivity(model)
        U = np.zeros(constraint.nDof)
        constraint.computeKernels(U, U, np.zeros(constraint.nDof), None, None)
        loaded = np.array([a is not None for a in constraint._assignedFacetIdx]) & (constraint.tributaryAreas > 0.0)
        self.assertTrue(loaded.any(), "no assigned slave -- test is vacuous")
        return constraint._normalForceCurrent[loaded], constraint.tributaryAreas[loaded]

    def test_the_clearance_closes_the_contact_at_its_gap(self):
        forces, areas = self._normalForces(0.002, penalty=1.0e4, clearance=0.005)
        np.testing.assert_allclose(forces, -1.0e4 * areas * 0.003, rtol=1e-9)
        forces, _ = self._normalForces(0.006, penalty=1.0e4, clearance=0.005)
        np.testing.assert_array_equal(forces, 0.0)

    def test_the_table_gives_the_pressure_of_the_overclosure(self):
        with tempfile.TemporaryDirectory() as directory:
            fileName = os.path.join(directory, "table.csv")
            with open(fileName, "w") as f:
                f.write("0, -0.005\n100, 0.0\n")
            forces, areas = self._normalForces(0.002, contactType="tabular", pressureOverclosureTable=fileName)
        np.testing.assert_allclose(forces, -60.0 * areas, rtol=1e-9)

    def test_the_options_that_contradict_each_other_are_refused(self):
        with self.assertRaisesRegex(ValueError, "penalty is required"):
            self._normalForces(0.0)
        with self.assertRaisesRegex(ValueError, "augmentedLagrange"):
            self._normalForces(0.0, penalty=1.0e4, clearance=0.005, augmentedLagrange=True)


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
    # the friction law keeps tractions, forces per tributary area
    tangentialForces = np.linalg.norm(constraint._friction.tractionCurrent, axis=1) * constraint.tributaryAreas
    np.testing.assert_allclose(tangentialForces, 0.3 * -constraint._normalForceCurrent, rtol=1e-12)  # all slip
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


def test_whole_faces_read_from_a_mesh_find_their_solid_elements():
    """CONLINE3 whole faces built by hand, as a mesh file gives them, know no solid element: the constraint finds the
    CPE8 element that contains each (:func:`~edelweissfe.generators.surfaceelementgenerator.assignParentElements`),
    whose section of thickness 2 makes the tributary areas Simpson's shares of the edge of length 2 times 2."""

    journal = Journal()
    model, _, _ = twoBlockModel(journal, penetration=0.05, dimension=2)
    model.sections["blocks"].thickness = 2.0
    upper, lower = list(model.sections["blocks"].elSets[0])

    def wholeFace(element, y, elNumber):
        corners = [node for node in element.nodes[:4] if np.isclose(node.coordinates[1], y)]
        midside = [node for node in element.nodes[4:] if np.isclose(node.coordinates[1], y)]
        face = getElementClass("CONLINE3", "edelweiss")("CONLINE3", elNumber)
        face.setNodes(corners + midside)
        face.initializeElement()
        assert face.parentElement is None
        return face

    slave = wholeFace(lower, max(node.coordinates[1] for node in lower.nodes), 1001)
    master = wholeFace(upper, min(node.coordinates[1] for node in upper.nodes), 1002)
    constraint = NodeToSurfaceContact(
        "theContact",
        model,
        ElementSet("slaveFaces", [slave]),
        ElementSet("masterFaces", [master]),
        journal,
        configuration=NodeToDeformableSurfacePenaltySchema(penalty=1.0e4, searchDistance=1.0, sliding="small"),
    )

    assert slave.parentElement is lower and master.parentElement is upper
    shares = {node: area for node, area in zip(constraint.slaveNodes, constraint.tributaryAreas)}
    np.testing.assert_allclose([shares[node] for node in slave.nodes], 2.0 * np.array([1 / 3, 1 / 3, 4 / 3]))


if __name__ == "__main__":
    unittest.main()
