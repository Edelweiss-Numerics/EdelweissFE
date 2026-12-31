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
"""Unit tests for :mod:`edelweissfe.constraints.surfacetodiscreterigidbodypenalty`."""

import os
import tempfile
import unittest
import unittest.mock

import numpy as np
import pyvista as pv
from _hexa20cube import (  # noqa: E402  (tests/ is on sys.path)
    _SIDE,
    _YMIN,
    _hexa20Coordinates,
)

import edelweissfe.utils.inputfileparser  # noqa: F401 bootstrap input language
from edelweissfe.constraints.base.constraintbase import ConstraintBase
from edelweissfe.constraints.base.contactpointsatslavenodes import (
    ContactPointsAtSlaveNodes,
)
from edelweissfe.constraints.base.contactpointsonslavesurface import (
    ContactPointsOnSlaveSurface,
)
from edelweissfe.constraints.surfacetodiscreterigidbodypenalty import (
    Constraint as RigidSurfaceContact,
)
from edelweissfe.constraints.surfacetodiscreterigidbodypenalty import (
    SurfaceToDiscreteRigidBodyPenaltySchema,
)
from edelweissfe.elements.displacementelement.element import DisplacementElement
from edelweissfe.fields.nodefield import NodeField
from edelweissfe.generators.discreterigidbodygenerator import (
    generateDiscreteRigidBodyFromMeshFile,
)
from edelweissfe.generators.surfaceelementgenerator import buildContactFacets
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.models.modelchange import ModelChange
from edelweissfe.models.modelchangeobserver import ModelChangeType
from edelweissfe.points.node import Node
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.sets.nodeset import NodeSet
from edelweissfe.solvers.base.criticaltimestep import NextIncrement
from edelweissfe.utils.residualtangentcheck import (
    finiteDifferenceTangent,
    residualContributionAndTangent,
)


class TestSurfaceToDiscreteRigidBodyContact(unittest.TestCase):
    def setUp(self):
        self.journal = Journal()
        self.directory = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.directory.cleanup()

    def _blockOnRigidSupport(
        self,
        penetration: float,
        openSurface: bool = False,
        mixedElements: bool = False,
        supportXMax: float = _SIDE + 1.0,
        reverseTriangleOrder: bool = False,
    ) -> tuple:
        """A hexa20 cube on y in [0, 2], and a rigid box below it whose top face at y = ``penetration``
        overlaps the cube's Ymin face (the slave surface). The rigid body's reference point sits at
        the center of the contact face. A ``supportXMax`` below ``_SIDE`` lets the cube overhang the
        support's edge, and ``reverseTriangleOrder`` stores the support's triangles in reverse order.

        Returns
        -------
        tuple
            ``(model, slaveSurface, rigidBody)``.
        """

        stlFile = os.path.join(self.directory.name, "support.stl")
        box = pv.Box(bounds=(-1.0, supportXMax, penetration - 1.0, penetration, -1.0, _SIDE + 1.0)).triangulate()
        if openSurface:
            box = box.extract_cells(range(10)).extract_surface(algorithm="dataset_surface")
        if reverseTriangleOrder:
            box = pv.PolyData(box.points, faces=box.faces.reshape(-1, 4)[::-1].ravel())
        box.save(stlFile)

        model = FEModel(3)
        with model.topology.changes():
            nodes = []
            coordinates = _hexa20Coordinates(0.0)
            for label, x in zip(model.topology.reserveNodeNumbers(len(coordinates)), coordinates):
                node = Node(label, x)
                model.nodes[label] = node
                nodes.append(node)
            (elNumber,) = model.topology.reserveElementNumbers(1)
            element = DisplacementElement("C3D20", elNumber)
            element.setNodes(nodes)
            model.createElement(element)

            slaveElements = [element]
            if mixedElements:
                # A hexa8 cube next to the hexa20 one, for a slave surface of two element types.
                hexa8Nodes = []
                for label, x in zip(model.topology.reserveNodeNumbers(8), coordinates[:8]):
                    node = Node(label, x + np.array([_SIDE, 0.0, 0.0]))
                    model.nodes[label] = node
                    hexa8Nodes.append(node)
                (elNumber,) = model.topology.reserveElementNumbers(1)
                hexa8 = DisplacementElement("C3D8", elNumber)
                hexa8.setNodes(hexa8Nodes)
                model.createElement(hexa8)
                slaveElements.append(hexa8)
                nodes += hexa8Nodes

            model.surfaces["slaveFace"] = {_YMIN: ElementSet("s", slaveElements)}
            slaveSetName, _ = buildContactFacets(model, "slaveFace", "slv", "midside", "facetConsistent", self.journal)

            rigidBody = generateDiscreteRigidBodyFromMeshFile(
                model, self.journal, "support", stlFile, rpCoordinate=np.array([0.5 * _SIDE, 0.0, 0.5 * _SIDE])
            )

        # Zeroed displacement and rotation fields, read by the contact search.
        for node in nodes + [rigidBody.rpNode]:
            node.fields["displacement"] = 3
        rigidBody.rpNode.fields["rotation"] = 3
        for fieldName in ("displacement", "rotation"):
            field = NodeField(fieldName, 3, NodeSet("all", nodes + [rigidBody.rpNode]))
            model.nodeFields[fieldName] = field

        return model, model.elementSets[slaveSetName], rigidBody

    def _constraint(self, model, slaveSurface, rigidBody, **options) -> RigidSurfaceContact:
        """The contact of the slave surface's quadrature points, or of its nodes with ``contactPoints="nodes"``,
        searched once in the configuration of the model."""

        configuration = SurfaceToDiscreteRigidBodyPenaltySchema(
            penalty=options.pop("penalty", 1.0e4), searchDistance=options.pop("searchDistance", 1.0), **options
        )
        if configuration.contactPoints == "nodes":
            contactPoints = ContactPointsAtSlaveNodes(slaveSurface, model, "theContact")
        else:
            contactPoints = ContactPointsOnSlaveSurface(
                slaveSurface, configuration.nQuadraturePoints, model, "theContact"
            )
        constraint = RigidSurfaceContact(
            "theContact", model, contactPoints, rigidBody, self.journal, configuration=configuration
        )
        constraint.updateConnectivity(model)
        return constraint

    def _forces(self, constraint, U) -> np.ndarray:
        """The contact forces on the nodes, the negative of the constraint's residual contribution."""

        P = np.zeros(constraint.nDof)
        constraint.computeKernels(U, np.zeros_like(U), P, None, None)
        return -P

    def test_tangent_is_the_derivative_of_the_residual_contribution(self):
        """``K == dP/dU`` by central differences, for a moved and rotated rigid body and both
        penalty laws -- except for the documented, omitted rotation-rotation block of the RP."""

        for contactType, contactPoints in (
            ("linear", "quadraturePoints"),
            ("quadratic", "quadraturePoints"),
            ("linear", "nodes"),
        ):
            model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=0.05)
            constraint = self._constraint(
                model, slaveSurface, rigidBody, contactType=contactType, contactPoints=contactPoints
            )

            rng = np.random.default_rng(0)
            U = 1e-3 * rng.standard_normal(constraint.nDof)
            U[-3:] = [0.01, -0.005, 0.008]

            _, K = residualContributionAndTangent(constraint, U, np.zeros_like(U))
            dP_dU = finiteDifferenceTangent(constraint, U, np.zeros_like(U), h=1e-7)

            rotation = slice(constraint.nDof - 3, constraint.nDof)
            K[rotation, rotation] = 0.0
            dP_dU[rotation, rotation] = 0.0

            self.assertTrue(np.all(constraint.getGaps() < 0.0), "every contact point must stay closed")
            scale = np.abs(K).max()
            np.testing.assert_allclose(
                K, dP_dU, rtol=0, atol=1e-6 * scale, err_msg=f"type={contactType}, contactPoints={contactPoints}"
            )

    def test_the_bound_is_the_one_of_the_springs_of_the_force(self):
        """The bound of the stiffness for the critical time step of ``NED`` comes from the springs of the force, one
        along the normal at every closed point. Just closed, the normal forces are negligible, and so are the second
        derivatives of the gap they scale: at the nodes of the contact points, whose blocks are per point, the bound
        is the row sum of the absolute tangent itself; at the RP, which all points share, it is above it (the absolute
        value of the sum over the points is at most the sum of their absolute values)."""

        for contactPoints in ("quadraturePoints", "nodes"):
            model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=1e-9)
            constraint = self._constraint(model, slaveSurface, rigidBody, contactPoints=contactPoints)
            U = np.zeros(constraint.nDof)

            weights = np.random.default_rng(3).uniform(0.5, 2.0, constraint.nDof)
            bound, ofTheTangent = np.zeros(constraint.nDof), np.zeros(constraint.nDof)
            constraint.addBoundOfAbsoluteStiffnessTimes(U, np.zeros_like(U), weights, bound, None)
            ConstraintBase.addBoundOfAbsoluteStiffnessTimes(
                constraint, U, np.zeros_like(U), weights, ofTheTangent, None
            )

            self.assertTrue(np.all(constraint.getGaps() < 0.0), "every contact point must be closed")
            slave = slice(0, constraint.nSlaveDof)
            negligible = 1e-9 * ofTheTangent.max()
            np.testing.assert_allclose(bound[slave], ofTheTangent[slave], atol=negligible, err_msg=contactPoints)
            self.assertTrue(np.all(bound[constraint.nSlaveDof :] >= ofTheTangent[constraint.nSlaveDof :] - negligible))

    def test_over_the_next_increment_a_point_that_could_close_has_its_spring(self):
        """The rigid support lies 0.05 below the cube: open now, the bound is zero. Over a next increment in which the
        cube moves down by 0.1, from its velocity or from its acceleration, every point closes within it, and the bound
        holds their springs; over one in which it moves down by 0.02, or up, no point closes (``NED``'s
        ``follow-critical-time-step``, :func:`~edelweissfe.constraints.base.penaltysprings.smallestGapsWithin`).
        """

        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=-0.05)
        constraint = self._constraint(model, slaveSurface, rigidBody)
        zero = np.zeros(constraint.nDof)
        weights = np.random.default_rng(3).uniform(0.5, 2.0, constraint.nDof)

        def slaveMovedDownBy(motion: float) -> np.ndarray:
            dU = np.zeros(constraint.nDof)
            dU[: constraint.nSlaveDof] = np.tile((0.0, -motion, 0.0), constraint.nSlaveDof // 3)
            return dU

        def boundOver(nextIncrement: NextIncrement | None) -> np.ndarray:
            bound = np.zeros(constraint.nDof)
            constraint.addBoundOfAbsoluteStiffnessTimes(zero, zero, weights, bound, None, nextIncrement)
            return bound

        self.assertFalse(boundOver(None).any())
        for byTheVelocity, byTheAcceleration in ((slaveMovedDownBy(0.1), zero), (zero, slaveMovedDownBy(0.1))):
            closing = boundOver(NextIncrement(byTheVelocity, byTheAcceleration, None))
            self.assertGreater(closing[1 : constraint.nSlaveDof : 3].min(), 0.0)
        self.assertFalse(boundOver(NextIncrement(slaveMovedDownBy(0.02), zero, None)).any())
        self.assertFalse(boundOver(NextIncrement(slaveMovedDownBy(-0.1), zero, None)).any())

    def test_forces_balance_and_corners_are_pulled(self):
        """The contact forces on the block and on the rigid body are in equilibrium, and the corner
        nodes of the serendipity face carry tensile (negative) forces."""

        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=0.01)
        constraint = self._constraint(model, slaveSurface, rigidBody)
        forces = self._forces(constraint, np.zeros(constraint.nDof))

        slaveForce = forces[: constraint.nSlaveDof].reshape((-1, 3)).sum(axis=0)
        rigidBodyForce = forces[constraint.nSlaveDof : constraint.nSlaveDof + 3]
        np.testing.assert_allclose(slaveForce + rigidBodyForce, 0.0, rtol=0, atol=1e-10)

        # A uniform penetration of 0.01 on a face of area 4: total force penalty * 0.01 * 4. STL files
        # store single-precision coordinates, so the rigid face sits at 0.01 only to ~1e-9.
        expectedForce = 1.0e4 * 0.01 * _SIDE**2
        self.assertAlmostEqual(slaveForce[1] / expectedForce, 1.0, places=6)

        nodalForces = constraint.getSlaveNodalNormalForces()
        self.assertEqual(np.sum(nodalForces < 0.0), 4, "the 4 corner nodes must be pulled")
        self.assertAlmostEqual(nodalForces.sum(), slaveForce[1], places=10)

    def test_nodes_as_contact_points_carry_the_force_of_their_tributary_areas(self):
        """The slave nodes as contact points: each pushed by the penalty times its tributary area, the total is that of
        the quadrature points, and the block holds each node once, then the RP."""

        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=0.01)
        constraint = self._constraint(model, slaveSurface, rigidBody, contactPoints="nodes")
        self.assertEqual(constraint.nDof, 8 * 3 + 6)
        forces = self._forces(constraint, np.zeros(constraint.nDof))

        slaveForce = forces[: constraint.nSlaveDof].reshape((-1, 3)).sum(axis=0)
        rigidBodyForce = forces[constraint.nSlaveDof : constraint.nSlaveDof + 3]
        np.testing.assert_allclose(slaveForce + rigidBodyForce, 0.0, rtol=0, atol=1e-10)
        self.assertAlmostEqual(slaveForce[1] / (1.0e4 * 0.01 * _SIDE**2), 1.0, places=6)
        np.testing.assert_allclose(
            constraint.getSlaveNodalNormalForces(), 1.0e4 * 0.01 * constraint.slave.areas, rtol=1e-6
        )

    def test_a_clearance_and_a_table_of_pressures_press_on_the_rigid_body(self):
        """The laws of Abaqus' pressure-overclosure relationships against a rigid support 0.005 below the block: with
        the clearance 0.01, the penalty times the area times 0.005; a table with the clearance 0.01 and the slope 2e4,
        the area times 100."""

        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=-0.005)
        constraint = self._constraint(model, slaveSurface, rigidBody, clearance=0.01)
        self._forces(constraint, np.zeros(constraint.nDof))
        # STL files store single-precision coordinates, so the rigid face sits at -0.005 only to ~1e-9.
        self.assertAlmostEqual(constraint.totalNormalForce / (-1.0e4 * 0.005 * _SIDE**2), 1.0, places=6)

        table = os.path.join(self.directory.name, "table.txt")
        with open(table, "w") as f:
            f.write("0.0, -0.01\n200.0, 0.0\n")
        constraint = self._constraint(
            model, slaveSurface, rigidBody, penalty=None, contactType="tabular", pressureOverclosureTable=table
        )
        self._forces(constraint, np.zeros(constraint.nDof))
        self.assertAlmostEqual(constraint.totalNormalForce / (-100.0 * _SIDE**2), 1.0, places=6)

    def test_open_rigid_surface_is_rejected(self):
        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=0.01, openSurface=True)
        with self.assertRaises(ValueError):
            self._constraint(model, slaveSurface, rigidBody)

    def test_invalid_options_are_rejected(self):
        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=0.01)
        with self.assertRaises(ValueError) as context:
            self._constraint(model, slaveSurface, rigidBody, penalty=0.0)
        self.assertIn("penalty must be positive", str(context.exception))

        with self.assertRaises(ValueError) as context:
            self._constraint(model, slaveSurface, rigidBody, sliding="finite")
        self.assertIn("only 'small' is implemented", str(context.exception))

        with self.assertRaises(ValueError) as context:
            RigidSurfaceContact(
                "theContact",
                FEModel(2),
                ContactPointsOnSlaveSurface(slaveSurface, 3, model, "theContact"),
                rigidBody,
                self.journal,
            )
        self.assertIn("only implemented for 3D", str(context.exception))

    def test_mixed_element_types_are_rejected(self):
        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=0.01, mixedElements=True)
        with self.assertRaises(ValueError) as context:
            self._constraint(model, slaveSurface, rigidBody)
        self.assertIn("a single element type is required", str(context.exception))

    def test_search_distance_limits_the_assignment(self):
        """A point farther than searchDistance from the rigid surface is not assigned a triangle, and
        a point is never assigned a triangle whose plane it lies behind by more than searchDistance."""

        for gap in (5.0, 1.2):
            model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=-gap)
            constraint = self._constraint(model, slaveSurface, rigidBody, searchDistance=1.0)
            np.testing.assert_array_equal(constraint._frozenProjection()["bodyNormals"], 0.0)
            self.assertEqual(constraint.nDof, 6, "a point out of reach takes no part, only the RP is left")
            self._forces(constraint, np.zeros(constraint.nDof))
            np.testing.assert_array_equal(constraint.getGaps(), 0.0)

        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=1.5)
        constraint = self._constraint(model, slaveSurface, rigidBody, searchDistance=1.0)
        self.assertTrue(
            np.all(constraint._frozenProjection()["bodyNormals"][:, 1] < 0.5), "the top face lies 1.5 above the points"
        )

    def test_without_search_distance_every_point_is_assigned(self):
        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=-5.0)
        constraint = self._constraint(model, slaveSurface, rigidBody, searchDistance=None)
        np.testing.assert_array_equal(
            constraint._frozenProjection()["bodyNormals"], [[0.0, 1.0, 0.0]] * constraint.nPoints
        )
        self._forces(constraint, np.zeros(constraint.nDof))
        np.testing.assert_allclose(constraint.getGaps(), 5.0, rtol=1e-6)

    def test_search_distance_and_threads_do_not_change_the_assignment_within_reach(self):
        """The points outside the body's box, widened by the search distance, are not searched, the others in chunks:
        the points in reach have the triangle an unlimited search of all points in one thread gives them."""

        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=-0.01, supportXMax=1.0)
        assigned = {}
        for threads in ("1", "4"):
            with unittest.mock.patch.dict(os.environ, {"OMP_NUM_THREADS": threads}):
                for searchDistance in (None, 0.5):
                    constraint = self._constraint(model, slaveSurface, rigidBody, searchDistance=searchDistance)
                    assigned[threads, searchDistance] = np.column_stack(
                        [constraint._frozenProjection()["bodyNormals"], constraint._frozenProjection()["planeOffsets"]]
                    )
        distance = np.maximum(constraint.slave.currentPointCoordinates(model)[:, 0] - 1.0, 0.0)
        inReach = np.hypot(distance, 0.01) <= 0.5
        self.assertTrue(inReach.any() and (~inReach).any())
        for threads in ("1", "4"):
            np.testing.assert_array_equal(assigned[threads, None], assigned["1", None])
            np.testing.assert_array_equal(assigned[threads, 0.5][inReach], assigned["1", None][inReach])
            np.testing.assert_array_equal(assigned[threads, 0.5][~inReach], 0.0)

    def test_a_point_that_lost_its_triangle_has_no_gap_and_no_force(self):
        """The body moves out of reach: the points that lose their triangle report neither the gap nor the pressure of
        the last evaluation in which they had one."""

        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=0.01)
        constraint = self._constraint(model, slaveSurface, rigidBody)
        self._forces(constraint, np.zeros(constraint.nDof))
        self.assertTrue(np.all(constraint.getGaps() < 0.0) and np.all(constraint.getNormalPressures() > 0.0))

        displacement = model.nodeFields["displacement"]
        displacement["U"][displacement.indexOfNode(rigidBody.rpNode)] = [0.0, -5.0, 0.0]
        constraint.updateConnectivity(model)

        self.assertEqual(constraint.nDof, 6)
        np.testing.assert_array_equal(constraint.getGaps(), 0.0)
        np.testing.assert_array_equal(constraint.getNormalPressures(), 0.0)

    def test_a_checkpoint_continues_the_assignment(self):
        """The frozen assignment of some of the points, written to a checkpoint and read by a new constraint, gives the
        same forces."""

        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=0.01, supportXMax=1.0)
        constraint = self._constraint(model, slaveSurface, rigidBody, searchDistance=0.3)
        self.assertTrue(0 < len(constraint._locatedPoints) < constraint.nPoints)

        # another constraint, whose own search finds no point: the body is far away
        restored = self._constraint(model, slaveSurface, rigidBody, searchDistance=0.3)
        displacement = model.nodeFields["displacement"]
        displacement["U"][displacement.indexOfNode(rigidBody.rpNode)] = [0.0, -5.0, 0.0]
        restored.updateConnectivity(model)
        self.assertEqual(len(restored._locatedPoints), 0)

        # the checkpoint gives it the assignment of the first one
        restored.setRestartData(constraint.getRestartData())

        U = np.zeros(constraint.nDof)
        np.testing.assert_array_equal(self._forces(restored, U), self._forces(constraint, U))
        np.testing.assert_array_equal(restored.getGaps(), constraint.getGaps())

    def test_overhanging_points_are_not_supported_by_an_extended_plane(self):
        """A cube overhanging the support's edge at x = 1, slightly above it: beyond the edge, the top
        and the side triangles share the closest point. The side triangle must win whatever the
        triangle order, so pushing the cube down loads only the points above the support."""

        for reverseTriangleOrder in (False, True):
            model, slaveSurface, rigidBody = self._blockOnRigidSupport(
                penetration=-0.01, supportXMax=1.0, reverseTriangleOrder=reverseTriangleOrder
            )
            constraint = self._constraint(model, slaveSurface, rigidBody)
            pointX = constraint.slave.currentPointCoordinates(model)[:, 0]
            overhanging = pointX > 1.0 + 1e-6
            self.assertTrue(overhanging.any() and (~overhanging).any())
            np.testing.assert_allclose(constraint._frozenProjection()["bodyNormals"][overhanging, 0], 1.0, atol=1e-6)

            U = np.zeros(constraint.nDof)
            U[1 : constraint.nSlaveDof : 3] = -0.03
            self._forces(constraint, U)
            gaps = constraint.getGaps()
            self.assertTrue(np.all(gaps[overhanging] > 0.0), f"reverseTriangleOrder={reverseTriangleOrder}")
            self.assertTrue(np.all(gaps[~overhanging] < 0.0), f"reverseTriangleOrder={reverseTriangleOrder}")

    def test_refresh_ignores_changes_that_do_not_touch_the_slave_surface(self):
        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=0.01)
        constraint = self._constraint(model, slaveSurface, rigidBody)
        self.assertFalse(constraint.refresh(model, ModelChange(kind=ModelChangeType.REFINEMENT)))

    def test_empty_slave_surface_carries_no_force(self):
        model, _, rigidBody = self._blockOnRigidSupport(penetration=0.01)
        constraint = self._constraint(model, ElementSet("empty", []), rigidBody)
        self.assertEqual(constraint.nDof, 6)
        np.testing.assert_array_equal(self._forces(constraint, np.zeros(constraint.nDof)), 0.0)

    def test_slave_surface_nodes_are_the_facet_nodes(self):
        model, slaveSurface, rigidBody = self._blockOnRigidSupport(penetration=0.01)
        constraint = self._constraint(model, slaveSurface, rigidBody)
        self.assertEqual(len(constraint.slaveSurfaceNodes), 8)
        self.assertEqual(len(constraint.getSlaveNodalNormalForces()), 8)


if __name__ == "__main__":
    unittest.main()
