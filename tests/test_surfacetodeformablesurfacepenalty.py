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
"""Unit tests for the integrated (Gauss-point-to-segment) surface contact constraint.

The consistency of the tangent is checked here by finite differences rather than left to the
regression tests: the hexa20 contact patch test is very nearly a linear problem, so it converges in
two iterations even with a wrong tangent and would not expose one.
"""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from _hexa20cube import (  # noqa: E402  (tests/ is on sys.path)
    _SIDE,
    _YMAX,
    _YMIN,
    _hexa20Coordinates,
    twoBlockModel,
)
from scipy.spatial import cKDTree

import edelweissfe.utils.inputfileparser  # noqa: F401 bootstrap input language
from edelweissfe.constraints.base.constraintbase import ConstraintBase
from edelweissfe.constraints.base.contactpointsatslavenodes import (
    ContactPointsAtSlaveNodes,
)
from edelweissfe.constraints.base.contactpointsonslavesurface import (
    ContactPointsOnSlaveSurface,
)
from edelweissfe.constraints.base.penaltylaw import (
    PenaltyLaw,
    penaltyLaw,
    penaltyLawsAndTheTie,
)
from edelweissfe.constraints.base.penaltysprings import PenaltySprings
from edelweissfe.constraints.surfacetodeformablesurfacepenalty import (
    Constraint as IntegratedContact,
)
from edelweissfe.constraints.surfacetodeformablesurfacepenalty import (
    ContactState,
    SurfaceToDeformableSurfacePenaltySchema,
)
from edelweissfe.elements.contactsurfaceelement import Tria3ContactFacet
from edelweissfe.elements.displacementelement.element import DisplacementElement
from edelweissfe.fields.nodefield import NodeField
from edelweissfe.generators.surfaceelementgenerator import buildContactFacets
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.models.modelchange import ModelChange
from edelweissfe.models.modelchangeobserver import ModelChangeType
from edelweissfe.numerics.systemmatrixcontributor import countEntriesOfBlock
from edelweissfe.points.node import Node
from edelweissfe.sections.plane import PlaneSectionSchema
from edelweissfe.sections.plane import Section as PlaneSection
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.sets.nodeset import NodeSet
from edelweissfe.solvers.base.criticaltimestep import NextIncrement
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.meshtools import currentNodeCoordinates
from edelweissfe.utils.residualtangentcheck import (
    finiteDifferenceTangent,
    residualContributionAndTangent,
)


def assertTheBoundIsTheOneOfTheTangent(constraint, U: np.ndarray, timeStep: TimeStep | None = None):
    """The bound of the stiffness the critical time step of ``NED`` takes from the constraint,
    :meth:`~edelweissfe.constraints.surfacetodeformablesurfacepenalty.Constraint.addBoundOfAbsoluteStiffnessTimes`
    (from the springs of the law), equals the row sums of the absolute value of its tangent (the default of
    :class:`~edelweissfe.constraints.base.constraintbase.ConstraintBase`), weighted by random columns: one spring per
    point, or springs along different axes, which act on different components, so the bound is the row sum itself.
    A bound that took other points as closed, another gap or another direction than the force would differ."""

    weights = np.random.default_rng(3).uniform(0.5, 2.0, constraint.nDof)
    bound, boundOfTheTangent = np.zeros(constraint.nDof), np.zeros(constraint.nDof)
    constraint.addBoundOfAbsoluteStiffnessTimes(U, np.zeros_like(U), weights, bound, timeStep)
    ConstraintBase.addBoundOfAbsoluteStiffnessTimes(
        constraint, U, np.zeros_like(U), weights, boundOfTheTangent, timeStep
    )
    assert boundOfTheTangent.max() > 0.0
    np.testing.assert_allclose(bound, boundOfTheTangent, rtol=1e-12, atol=1e-12 * boundOfTheTangent.max())


class TestIntegratedSurfaceContact(unittest.TestCase):
    def setUp(self):
        self.journal = Journal()

    def _constraint(self, model, slaveSurface, masterSurface, **options) -> IntegratedContact:
        configuration = SurfaceToDeformableSurfacePenaltySchema(
            penalty=options.pop("penalty", 1.0e4),
            searchDistance=options.pop("searchDistance", 1.0),
            **options,
        )
        if configuration.contactPoints == "nodes":
            contactPoints = ContactPointsAtSlaveNodes(slaveSurface, model, "theContact")
        else:
            contactPoints = ContactPointsOnSlaveSurface(
                slaveSurface, configuration.nQuadraturePoints, model, "theContact"
            )
        constraint = IntegratedContact(
            "theContact", model, contactPoints, masterSurface, self.journal, configuration=configuration
        )
        constraint.updateConnectivity(model)
        return constraint

    def _forces(self, constraint, U) -> np.ndarray:
        """The contact forces on the nodes, the negative of the constraint's residual contribution."""

        P = np.zeros(constraint.nDof)
        constraint.computeKernels(U, np.zeros_like(U), P, None, None)
        return -P

    def _assembledTangent(self, constraint, U) -> np.ndarray:
        """The tangent as one dense ``nDof x nDof`` matrix, scattered with the constraint's VIJ pattern."""

        return residualContributionAndTangent(constraint, U, np.zeros_like(U))[1]

    def test_tangent_is_the_derivative_of_the_residual_contribution(self):
        """``K == dP/dU``, by central differences, for both penalty laws.

        Every contact point stays well inside contact over the perturbation, so the gap-activation
        switch never fires and the comparison is against a smooth branch.
        """

        for contactType, contactPoints in (
            ("linear", "quadraturePoints"),
            ("quadratic", "quadraturePoints"),
            ("linear", "nodes"),
            ("quadratic", "nodes"),
        ):
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
            constraint = self._constraint(
                model, slaveSurface, masterSurface, contactType=contactType, contactPoints=contactPoints
            )

            rng = np.random.default_rng(0)
            U = 1e-3 * rng.standard_normal(constraint.nDof)

            K = self._assembledTangent(constraint, U)
            dP_dU = finiteDifferenceTangent(constraint, U, np.zeros_like(U), h=1e-8)

            scale = max(np.abs(K).max(), 1.0)
            np.testing.assert_allclose(K, dP_dU, atol=1e-5 * scale, err_msg=f"type={contactType}, {contactPoints}")

            # The check above passes a P and a K negated together, so the direction is checked as well: the contact
            # pushes the faces apart, the slave face (the lower block's, at y = 0.05) down and the master face up.
            forces = self._forces(constraint, U).reshape((-1, 3))
            onTheSlaveFace = np.array([node.coordinates[1] > 0.025 for node in constraint.nodes])
            self.assertLess(forces[onTheSlaveFace, 1].sum(), 0.0, f"type={contactType}")
            self.assertGreater(forces[~onTheSlaveFace, 1].sum(), 0.0, f"type={contactType}")

    def test_tangent_is_symmetric(self):
        """The frozen-projection formulation must produce a symmetric operator; a weight
        substitution that broke the gradient/distribution transpose relation would show up here."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        constraint = self._constraint(model, slaveSurface, masterSurface)
        K = self._assembledTangent(constraint, np.zeros(constraint.nDof))
        np.testing.assert_allclose(K, K.T, atol=1e-12 * max(np.abs(K).max(), 1.0))

    def test_explicit_path_matches_the_implicit_forces(self):
        """``computeKernelsExplicit`` must deliver exactly the forces the implicit path does."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        constraint = self._constraint(model, slaveSurface, masterSurface)
        U = np.zeros(constraint.nDof)

        PImplicit = np.zeros(constraint.nDof)
        flat = np.zeros(countEntriesOfBlock(constraint))
        constraint.computeKernels(U, np.zeros_like(U), PImplicit, constraint.shapeBlock(flat), None)

        PExplicit = np.zeros(constraint.nDof)
        constraint.computeKernelsExplicit(U, np.zeros_like(U), PExplicit, None)

        np.testing.assert_array_equal(PImplicit, PExplicit)

    def test_corner_nodes_receive_tensile_force(self):
        """The whole point of the formulation: with the two faces pressed flat together, the corner
        nodes of the slave face carry a NEGATIVE (tensile) normal force, of exactly the consistent
        magnitude -p*A/12, while the midside nodes carry +p*A/3."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        constraint = self._constraint(model, slaveSurface, masterSurface, penalty=1.0e4)
        self._forces(constraint, np.zeros(constraint.nDof))

        pressures = constraint.getNormalPressures()
        np.testing.assert_allclose(pressures, pressures[0], rtol=1e-12)
        p = pressures[0]
        area = _SIDE**2

        forces = constraint.getSlaveNodalNormalForces()
        nodalForce = dict(zip(constraint.slaveSurfaceNodes, forces))
        sourceNodes = model.surfaces["slaveFace"][_YMAX][0].nodes
        # Ymax face of the hexa20 ordering: corners 4..7, midsides 12..15
        corners = np.array([nodalForce[sourceNodes[i]] for i in (4, 5, 6, 7)])
        midsides = np.array([nodalForce[sourceNodes[i]] for i in (12, 13, 14, 15)])

        np.testing.assert_allclose(corners, -p * area / 12.0, rtol=1e-10)
        np.testing.assert_allclose(midsides, p * area / 3.0, rtol=1e-10)
        self.assertTrue(np.all(corners < 0.0), "the corner nodal forces must be tensile")
        self.assertAlmostEqual(corners.sum() + midsides.sum(), p * area, delta=1e-8 * p * area)

    def test_unassigned_points_report_no_stale_gap(self):
        """A point that loses its master facet must report gap 0, not the value it had while still
        assigned.

        ``_gapCurrent`` backs the public :meth:`getGaps`, whose callers cannot mask unassigned
        entries because they do not know the assignment, and the connectivity diagnostic counts
        negative entries as 'closed'. Without the reset, a point that penetrated and then dropped
        out of the search radius would keep being reported as closed forever.
        """

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=1.0)
        self._forces(constraint, np.zeros(constraint.nDof))

        self.assertTrue((constraint.getGaps() < 0.0).any(), "expected penetrating points to start")

        # Pull the slave block away, beyond the search distance: a point that has left the master body there is free
        # in the update that sees it leave.
        for node in slaveSurface.extractNodeSet():
            field["U"][field._indicesOfNodesInArray[node]] = [0.0, -2.0, 0.0]
        constraint.updateConnectivity(model)
        self.assertTrue((constraint.stateOfPoints == ContactState.FREE).all())

        self.assertTrue((constraint._assignedFacetIdx < 0).all(), "expected no assignments")
        self.assertFalse(constraint.withinReach)
        np.testing.assert_array_equal(
            constraint.getGaps(), 0.0, err_msg="unassigned points must not retain a stale gap"
        )

    def _rowsOfCubesModel(self, startsOfTheMasters: list, startsOfTheSlaves: list, penetration: float) -> tuple:
        """Hexa20 cubes side by side in x, whose Ymin faces form the master surface, over hexa20 cubes side by side in
        x, whose Ymax faces form the slave surface, overlapping by ``penetration``. The cubes do not share nodes: their
        coincident faces are topologically separate.

        Parameters
        ----------
        startsOfTheMasters
            Where the cubes of the master start in x.
        startsOfTheSlaves
            Where the cubes of the slave start in x.
        penetration
            How far the slave overlaps the master.

        Returns
        -------
        tuple
            ``(model, slaveSurface, masterSurface)``.
        """

        model = FEModel(3)
        label = 1
        masters, slaves = [], []
        with model.topology.changes():
            for elements, starts, y in (
                (masters, startsOfTheMasters, 0.0),
                (slaves, startsOfTheSlaves, -_SIDE + penetration),
            ):
                for start in starts:
                    nodes = []
                    for x in _hexa20Coordinates(0.0):
                        node = Node(label, x + np.array([start, y, 0.0]))
                        model.nodes[label] = node
                        nodes.append(node)
                        label += 1
                    (elNumber,) = model.topology.reserveElementNumbers(1)
                    element = DisplacementElement("C3D20", elNumber)
                    element.setNodes(nodes)
                    model.createElement(element)
                    elements.append(element)

            model.surfaces["masterFace"] = {_YMIN: ElementSet("m", masters)}
            model.surfaces["slaveFace"] = {_YMAX: ElementSet("s", slaves)}

            masterSetName, _ = buildContactFacets(
                model, "masterFace", "mst", "midside", "facetConsistent", self.journal
            )
            slaveSetName, _ = buildContactFacets(model, "slaveFace", "slv", "midside", "facetConsistent", self.journal)

        return model, model.elementSets[slaveSetName], model.elementSets[masterSetName]

    def _twoElementMasterModel(self, penetration: float) -> tuple:
        """Two hexa20 cubes side by side in x forming the master surface, and one hexa20 cube
        straddling their seam as the slave, overlapping by ``penetration``.

        The point of the second master element is that its Ymin face is a *different* parent face:
        a contact point sliding in +x crosses from one parent face to the other, which is the
        reassignment that :meth:`test_reprojection_across_parent_faces_leaves_the_gap_unchanged`
        pins. The two cubes do not share nodes, which is exactly the situation the closest-point search sees on a
        real mesh once each element has contributed its own facets.

        Returns
        -------
        tuple
            ``(model, slaveSurface, masterSurface)``.
        """

        return self._rowsOfCubesModel([0.0, _SIDE], [0.5 * _SIDE], penetration)

    def _addDisplacementField(self, model) -> NodeField:
        """Give ``model`` a zeroed displacement field, so the constraint's connectivity search can
        be re-run at a configuration other than the reference one."""

        for node in model.nodes.values():
            node.fields["displacement"] = model.domainSize
        field = NodeField("displacement", model.domainSize, NodeSet("all", list(model.nodes.values())))
        model.nodeFields["displacement"] = field
        return field

    def _gapsFromFrozenProjection(self, constraint, model) -> np.ndarray:
        """The gap of every assigned point at the model's *current* configuration, evaluated from
        whatever projection is frozen right now.

        Deliberately independent of :meth:`computeKernels`: it takes the frozen data directly, so
        calling it either side of an ``updateConnectivity`` isolates the effect of the re-projection
        from everything else.
        """

        slavePoints = constraint.slave.currentPointCoordinates(model)
        gaps = np.full(constraint.nPoints, np.nan)
        for p in range(constraint.nPoints):
            facetIdx = constraint._assignedFacetIdx[p]
            if facetIdx < 0:
                continue
            masterCoords = currentNodeCoordinates(
                constraint.facetElements[facetIdx].parentFaceNodes,
                model,
                constraint._masterParentRefCoords[facetIdx],
            )
            masterPoint = constraint._frozenMasterShapeFunctions[p] @ masterCoords
            gaps[p] = constraint._frozenNormals[p] @ (slavePoints[p] - masterPoint)
        return gaps

    def _slideAndReproject(self, constraint, model, field, slaveNodes, offset: np.ndarray) -> tuple:
        """Translate ``slaveNodes`` tangentially by ``offset``, re-run the connectivity search, and
        return ``(assignmentBefore, assignmentAfter, gapsBefore, gapsAfter)``, both gap fields taken
        at the *same* (slid) configuration.

        The master surface here is flat and undeformed and the slide is in its plane, so the normal
        gap is a geometric invariant of the slide: ``n`` is constant and ``n . x`` is unchanged for
        a tangential motion of either surface. Whatever the search then picks -- a different facet,
        a different parent face, a different parametric location within one -- must reproduce the
        same gap exactly. This is the sharp form of the statement that re-projection is a change of
        *representation*, not of physics.
        """

        for node in slaveNodes:
            field["U"][field._indicesOfNodesInArray[node]] = offset

        assignmentBefore = list(constraint._assignedFacetIdx)
        gapsBefore = self._gapsFromFrozenProjection(constraint, model)
        constraint.updateConnectivity(model)
        return (
            assignmentBefore,
            list(constraint._assignedFacetIdx),
            gapsBefore,
            self._gapsFromFrozenProjection(constraint, model),
        )

    def test_reprojection_within_one_parent_face_leaves_the_gap_unchanged(self):
        """Sliding the slave tangentially reassigns points among the facets tiling one parent face,
        and the gap field is unchanged to the last bit; the points it carries off the master are not paired.

        This is the benign half of the reassignment behaviour, and it is worth pinning because the
        mapping it exercises -- clamped facet barycentrics through ``vertexParametricCoords`` into
        the parent face's own parametric space -- is the one place a facet swap could silently move
        the evaluation point. A single hexa20 face is tiled by six Tria3 facets, so this happens
        without any second element being involved.
        """

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.01)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=1.0)
        slaveNodes = [node for node in slaveSurface.extractNodeSet()]

        before, after, gapsBefore, gapsAfter = self._slideAndReproject(
            constraint, model, field, slaveNodes, np.array([0.31, 0.0, 0.17])
        )

        # The slide carries some points off the master face, x, z in [0, 2], farther than it goes on beyond its
        # boundary: they have no master under them, and are not paired.
        slid = constraint.slave.currentPointCoordinates(model)
        offTheMaster = [p for p in range(constraint.nPoints) if after[p] < 0]
        self.assertTrue(offTheMaster, "the slide must carry points off the master, or this half is vacuous")
        for p in offTheMaster:
            self.assertTrue(max(slid[p, 0], slid[p, 2]) > _SIDE, "only a point beyond the master is left unpaired")

        reassigned = [p for p in range(constraint.nPoints) if before[p] != after[p] and after[p] >= 0]
        self.assertTrue(reassigned, "the slide must actually reassign facets or the test is vacuous")
        for p in reassigned:
            self.assertEqual(
                constraint.facetElements[before[p]].parentFaceNodes,
                constraint.facetElements[after[p]].parentFaceNodes,
                "a single-element master offers only one parent face to reassign within",
            )

        overTheMaster = [p for p in range(constraint.nPoints) if after[p] >= 0]
        np.testing.assert_array_equal(
            gapsAfter[overTheMaster],
            gapsBefore[overTheMaster],
            err_msg="re-projecting within one parent face must not move the gap",
        )

    def test_a_point_beyond_the_master_is_released_and_enters_contact_back_over_it(self):
        """A point that slides off the master, farther than it goes on beyond its boundary, is beyond the master: not
        paired. Back over the master, below its surface, it enters contact -- no master body lies beyond the boundary,
        so it has been outside of it -- rather than being found inside without a force."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.01)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=1.0)
        slaveNodes = [node for node in slaveSurface.extractNodeSet()]
        self.assertTrue((constraint.stateOfPoints == ContactState.IN_CONTACT).all())

        _, slidOff, _, _ = self._slideAndReproject(constraint, model, field, slaveNodes, np.array([0.31, 0.0, 0.17]))
        beyond = constraint.stateOfPoints == ContactState.BEYOND_THE_MASTER
        self.assertTrue(beyond.any(), "the slide must carry points off the master, or the test is vacuous")
        np.testing.assert_array_equal(np.array(slidOff)[beyond], -1)

        self._slideAndReproject(constraint, model, field, slaveNodes, np.zeros(3))
        self.assertTrue((constraint.stateOfPoints[beyond] == ContactState.IN_CONTACT).all())

    def test_a_slave_longer_than_the_master_keeps_its_contact_while_it_slides_over_it(self):
        """A slave four times as long as the master slides over it by twice the length of the master, at the same depth.
        Points leave the master over one edge, and others, which have never touched it, come in over the other. In every
        update, all points over the master carry the pressure of their depth, and none beyond its extension does."""

        penalty, depth = 1.0e4, 0.01
        starts = [-3.0 * _SIDE, -2.0 * _SIDE, -_SIDE, 0.0]
        model, slaveSurface, masterSurface = self._rowsOfCubesModel([0.0], starts, penetration=depth)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, penalty=penalty, searchDistance=1.0)
        slaveNodes = list(slaveSurface.extractNodeSet())
        neverOverTheMaster = np.ones(constraint.nPoints, dtype=bool)

        for slide in np.arange(0.0, 2.0 * _SIDE + 0.1, 0.25):
            self._slideAndReproject(constraint, model, field, slaveNodes, np.array([slide, 0.0, 0.0]))
            U = np.concatenate([field["U"][field._indicesOfNodesInArray[node]] for node in constraint.nodes])
            self._forces(constraint, U)

            x = constraint.slave.currentPointCoordinates(model)[:, 0]
            overTheMaster = (x > 0.0) & (x < _SIDE)
            # Farther out than the extension of any facet, whose size is less than the side of the cube.
            beyondTheMaster = (x < -0.1 * _SIDE) | (x > 1.1 * _SIDE)
            pressures = constraint.getNormalPressures()
            np.testing.assert_allclose(pressures[overTheMaster], penalty * depth, rtol=1e-10)
            np.testing.assert_array_equal(pressures[beyondTheMaster], 0.0)
            neverOverTheMaster &= ~overTheMaster

        self.assertLess(np.count_nonzero(neverOverTheMaster), constraint.nPoints / 2, "points must come in")

    def test_the_first_crossing_of_the_boundary_in_contact_is_reported_once(self):
        """Points that slide off the master in contact, and points that come in over its boundary into contact, are
        reported, whichever is first, and only once. Points that pass the boundary without touching are not."""

        def reports(offsets: list) -> list:
            """The updates, one for each of ``offsets``, that report a crossing, from two blocks 0.01 apart."""

            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=-0.01)
            field = self._addDisplacementField(model)
            constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=1.0)
            reported = []
            for i, offset in enumerate(offsets):
                with mock.patch.object(self.journal, "message") as message:
                    self._slideAndReproject(
                        constraint, model, field, slaveSurface.extractNodeSet(), np.array([*offset, 0.0])
                    )
                reported += [i for c in message.mock_calls if "cross the boundary" in c.args[0]]
            return reported

        down, off = 0.02, 1.2 * _SIDE  # 0.01 deep, and past the master with every point
        self.assertEqual(reports([(0.0, 0.0), (0.5 * _SIDE, 0.0), (off, 0.0), (0.0, 0.0)]), [])
        self.assertEqual(reports([(0.0, down), (off, down), (0.0, down), (off, down)]), [1])
        self.assertEqual(reports([(off, 0.0), (off, down), (0.0, down)]), [2])
        # Past the master and deep beside it in one update.
        self.assertEqual(reports([(0.0, down), (off, 0.5)]), [1])

    def test_a_point_that_enters_deeper_than_half_of_the_search_distance_is_reported(self):
        """A point seen outside, above the master or beyond its boundary, and at the next update deeper inside than
        half of the search distance, is in contact, but has almost outrun the search: it is reported. One that enters
        less deep is not."""

        for start, slide in ((ContactState.APPROACHING, 0.0), (ContactState.BEYOND_THE_MASTER, 1.2 * _SIDE)):
            for depth, isReported in ((1.4, False), (1.6, True)):
                model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=-0.05)
                field = self._addDisplacementField(model)
                constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=3.0)
                nodes = slaveSurface.extractNodeSet()
                self._slideAndReproject(constraint, model, field, nodes, np.array([slide, 0.0, 0.0]))
                self.assertTrue((constraint.stateOfPoints == start).all())
                with mock.patch.object(self.journal, "message") as message:
                    self._slideAndReproject(constraint, model, field, nodes, np.array([0.0, 0.05 + depth, 0.0]))
                self.assertTrue((constraint.stateOfPoints == ContactState.IN_CONTACT).all())
                self.assertEqual(any("may soon tunnel" in c.args[0] for c in message.mock_calls), isReported)

    def test_a_point_that_dropped_beside_the_master_is_found_inside_back_over_it(self):
        """The slave slides off the master, drops beside it, within the search distance, and slides back: its points are
        inside the master body then, and have not come through its surface. None gets a force."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.01)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=1.0)
        slaveNodes = [node for node in slaveSurface.extractNodeSet()]
        intoTheMaster = -constraint._frozenNormals[0]

        offTheMaster = np.array([1.2 * _SIDE, 0.0, 0.0])
        self._slideAndReproject(constraint, model, field, slaveNodes, offTheMaster)
        self.assertTrue((constraint.stateOfPoints == ContactState.BEYOND_THE_MASTER).any())
        self._slideAndReproject(constraint, model, field, slaveNodes, offTheMaster + 0.5 * intoTheMaster)
        self.assertTrue((constraint.stateOfPoints == ContactState.FREE).all())
        self._slideAndReproject(constraint, model, field, slaveNodes, 0.5 * intoTheMaster)
        self.assertTrue((constraint.stateOfPoints == ContactState.FOUND_INSIDE).all())
        self.assertEqual(constraint.numberOfPointsWithASpring, 0)

    def test_without_a_search_distance_a_point_that_dropped_beside_the_master_is_found_inside(self):
        """Without a search distance every point is within reach, however far it is; one that comes back over the master
        from deep beside it is found inside, and reported, all the same."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.01)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=None)
        slaveNodes = [node for node in slaveSurface.extractNodeSet()]

        self._slideAndReproject(constraint, model, field, slaveNodes, np.array([1.2 * _SIDE, 0.5, 0.0]))
        self.assertTrue((constraint.stateOfPoints == ContactState.FREE).all())
        self._slideAndReproject(constraint, model, field, slaveNodes, np.array([0.0, 0.5, 0.0]))
        self.assertTrue((constraint.stateOfPoints == ContactState.FOUND_INSIDE).all())

    def test_an_update_repeated_beyond_the_master_changes_nothing(self):
        """The slave slides off the master, some of its points farther than the search distance. Repeating the update at
        the same configuration, as a resumed run does, changes no state, and the points come back over the master to the
        same states with and without the repeated update: those within the search distance were seen outside and enter
        contact, those beyond it were out of reach and are found inside."""

        statesBackOverTheMaster = []
        for repeated in (True, False):
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.01)
            field = self._addDisplacementField(model)
            constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=1.0)
            slaveNodes = [node for node in slaveSurface.extractNodeSet()]

            self._slideAndReproject(constraint, model, field, slaveNodes, np.array([1.2 * _SIDE, 0.0, 0.0]))
            states = constraint.stateOfPoints.copy()
            if repeated:
                constraint.updateConnectivity(model)
                np.testing.assert_array_equal(constraint.stateOfPoints, states)
            beyond = states == ContactState.BEYOND_THE_MASTER
            self.assertTrue(beyond.any() and not beyond.all(), "some points within the search distance, some beyond it")
            self.assertTrue((states[~beyond] == ContactState.FREE).all())

            self._slideAndReproject(constraint, model, field, slaveNodes, np.zeros(3))
            self.assertTrue((constraint.stateOfPoints[beyond] == ContactState.IN_CONTACT).all())
            self.assertTrue((constraint.stateOfPoints[~beyond] == ContactState.FOUND_INSIDE).all())
            statesBackOverTheMaster.append(constraint.stateOfPoints.copy())
        np.testing.assert_array_equal(*statesBackOverTheMaster)

    def test_a_point_far_beside_the_master_at_the_first_update_is_not_seen(self):
        """The first update searches every point at any depth, but a point beyond the search distance is out of reach
        there too: it is free, and is found inside if the next update has it inside the master body."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.01)
        field = self._addDisplacementField(model)
        slaveNodes = [node for node in slaveSurface.extractNodeSet()]
        for node in slaveNodes:
            field["U"][field._indicesOfNodesInArray[node]] = [10.0 * _SIDE, 0.0, 0.0]
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=1.0)
        self.assertTrue((constraint.stateOfPoints == ContactState.FREE).all())

        self._slideAndReproject(constraint, model, field, slaveNodes, np.zeros(3))
        self.assertTrue((constraint.stateOfPoints == ContactState.FOUND_INSIDE).all())

    def test_a_point_found_inside_stays_so_beside_the_master_until_it_is_seen_outside(self):
        """Points found inside at the first update are moved beside the master, still deep below its surface: the master
        surface does not say whether they are outside of the body there, so they count as found inside, within the
        search distance and beyond it. Raised to the height of the surface, those within the search distance are seen
        outside, and enter contact back over the master; the others stay found inside."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=1.2)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=1.0)
        slaveNodes = [node for node in slaveSurface.extractNodeSet()]
        self.assertTrue((constraint.stateOfPoints == ContactState.FOUND_INSIDE).all())

        # The slave is below the master, whose outward normal is -y: raised out of the master by 0.7, it is 0.5 deep.
        for _ in range(2):
            self._slideAndReproject(constraint, model, field, slaveNodes, np.array([1.2 * _SIDE, -0.7, 0.0]))
            self.assertTrue((constraint.stateOfPoints == ContactState.FOUND_INSIDE).all())

        self._slideAndReproject(constraint, model, field, slaveNodes, np.array([1.2 * _SIDE, -1.19, 0.0]))
        beyond = constraint.stateOfPoints == ContactState.BEYOND_THE_MASTER
        self.assertTrue(beyond.any() and not beyond.all(), "some points within the search distance, some beyond it")
        self._slideAndReproject(constraint, model, field, slaveNodes, np.array([0.0, -1.19, 0.0]))
        self.assertTrue((constraint.stateOfPoints[beyond] == ContactState.IN_CONTACT).all())
        self.assertTrue((constraint.stateOfPoints[~beyond] == ContactState.FOUND_INSIDE).all())

    def test_reprojection_across_parent_faces_leaves_the_gap_unchanged(self):
        """A point sliding from one master element's parent face onto the next one's reproduces the
        same gap exactly.

        This is the reassignment that actually occurs in service -- 166 times over the
        NEDSurfaceContact run -- and the one that makes an explicit trajectory a step function of
        rounding, because *which* side of the seam a borderline point lands on is decided at the
        1e-16 level. That sensitivity is legitimate only if the two branches agree where they meet,
        which is what this asserts. On a flat master they agree exactly; what remains in a deformed
        model is the genuine kink between two non-coplanar element faces, i.e. the frozen facet
        normal changing -- a property of facet-based contact, not of this mapping. See the header of
        testfiles/edelweiss-only/NEDSurfaceContact/test.inp.
        """

        model, slaveSurface, masterSurface = self._twoElementMasterModel(penetration=0.01)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=1.0)
        slaveNodes = [node for node in slaveSurface.extractNodeSet()]

        before, after, gapsBefore, gapsAfter = self._slideAndReproject(
            constraint, model, field, slaveNodes, np.array([0.37, 0.0, 0.0])
        )

        crossings = [
            p
            for p in range(constraint.nPoints)
            if before[p] != after[p]
            and constraint.facetElements[before[p]].parentFaceNodes
            != constraint.facetElements[after[p]].parentFaceNodes
        ]
        self.assertTrue(crossings, "the slide must carry points across the seam or the test is vacuous")

        np.testing.assert_array_equal(
            gapsAfter, gapsBefore, err_msg="crossing a parent-face boundary must not move the gap"
        )

    def test_getGaps_returns_a_copy(self):
        """Mutating the returned array must not corrupt the state a later Uzawa update would read."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        constraint = self._constraint(model, slaveSurface, masterSurface)
        self._forces(constraint, np.zeros(constraint.nDof))

        gaps = constraint.getGaps()
        before = gaps.copy()
        gaps[:] = 1234.0
        np.testing.assert_array_equal(constraint.getGaps(), before)

    def test_open_gap_carries_no_force(self):
        """Separated surfaces produce no contact force at all."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=-0.01)
        constraint = self._constraint(model, slaveSurface, masterSurface)
        forces = self._forces(constraint, np.zeros(constraint.nDof))
        np.testing.assert_array_equal(forces, 0.0)
        self.assertEqual(constraint.totalNormalForce, 0.0)

    def test_quadrature_point_count_is_honoured(self):
        for nQuadraturePoints in (1, 3, 6):
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
            constraint = self._constraint(model, slaveSurface, masterSurface, nQuadraturePoints=nQuadraturePoints)
            self.assertEqual(constraint.nPoints, len(slaveSurface) * nQuadraturePoints)
            self.assertEqual(len(constraint.getNormalPressures()), constraint.nPoints)

    def test_resultant_is_independent_of_the_quadrature_rule(self):
        """A uniform pressure is integrated exactly by every rule, so the transmitted resultant must
        not depend on the point count -- whereas the nodal *distribution* needs at least the 3-point
        rule to be exact."""

        resultants = []
        for nQuadraturePoints in (1, 3, 6):
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
            constraint = self._constraint(model, slaveSurface, masterSurface, nQuadraturePoints=nQuadraturePoints)
            self._forces(constraint, np.zeros(constraint.nDof))
            resultants.append(constraint.totalNormalForce)
        np.testing.assert_allclose(resultants, resultants[0], rtol=1e-12)

    def test_finite_sliding_is_rejected(self):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        with self.assertRaises(ValueError) as ctx:
            self._constraint(model, slaveSurface, masterSurface, sliding="finite")
        self.assertIn("only 'small' is implemented", str(ctx.exception))

    def test_unstamped_facets_are_rejected(self):
        """A facet built by hand, without a parent face, cannot be integrated over."""

        model, _, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        handMade = Tria3ContactFacet("Tria3ContactFacet", 9999)
        handMade.setNodes([Node(9000 + i, x) for i, x in enumerate(np.eye(3))])
        handMade.initializeElement()

        with self.assertRaises(ValueError) as ctx:
            self._constraint(model, ElementSet("hand_made", [handMade]), masterSurface)
        self.assertIn("carries no parent face", str(ctx.exception))

    def test_self_contact_is_rejected(self):
        model, slaveSurface, _ = twoBlockModel(self.journal, penetration=0.05)
        with self.assertRaises(ValueError) as ctx:
            self._constraint(model, slaveSurface, slaveSurface)
        self.assertIn("self-contact is not supported", str(ctx.exception))

    def test_serendipity_weighted_surfaces_are_rejected(self):
        """A surface generated with nodalWeights='serendipityOptimal' must be refused, not silently
        ignored.

        There is no code path here that could honour a per-node weighting: the pressure is
        distributed with the parent face's shape functions at the quadrature points. Accepting the
        surface would give a different answer from the node-based constraint on identical input,
        with nothing in the log to say why -- and the corner mismatch the weighting exists to
        minimise is one this formulation removes outright.
        """

        model, slaveSurface, masterSurface = twoBlockModel(
            self.journal, penetration=0.05, nodalWeights="serendipityOptimal"
        )
        with self.assertRaises(ValueError) as ctx:
            self._constraint(model, slaveSurface, masterSurface)
        self.assertIn("cannot honour", str(ctx.exception))
        self.assertIn("nodalWeights='facetConsistent'", str(ctx.exception))

    def test_invalid_penalty_and_type_are_rejected(self):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        with self.assertRaises(ValueError) as ctx:
            self._constraint(model, slaveSurface, masterSurface, penalty=0.0)
        self.assertIn("penalty must be positive", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            self._constraint(model, slaveSurface, masterSurface, contactType="cubic")
        self.assertIn("is not supported", str(ctx.exception))

    def test_a_clearance_presses_surfaces_apart_before_they_touch(self):
        """With Abaqus' clearance :math:`c_0`, the faces separated by a gap of 0.01 below it are pressed apart by the
        penalty times the area times :math:`c_0 - 0.01`; with a clearance below the gap they carry no force. The
        tangent stays the derivative of the residual contribution."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=-0.01)
        constraint = self._constraint(model, slaveSurface, masterSurface, clearance=0.03)
        rng = np.random.default_rng(0)
        U = 1e-4 * rng.standard_normal(constraint.nDof)
        np.testing.assert_allclose(
            self._assembledTangent(constraint, U),
            finiteDifferenceTangent(constraint, U, np.zeros_like(U), h=1e-8),
            atol=1e-5 * 1.0e4,
        )
        self._forces(constraint, np.zeros(constraint.nDof))
        self.assertAlmostEqual(constraint.totalNormalForce, -1.0e4 * _SIDE**2 * 0.02, delta=1e-8)

        constraint = self._constraint(model, slaveSurface, masterSurface, clearance=0.005)
        np.testing.assert_array_equal(self._forces(constraint, np.zeros(constraint.nDof)), 0.0)

    def test_a_table_of_pressures_presses_with_the_pressure_of_the_overlap(self):
        """``type=tabular``: the faces overlapping by 0.05 are pressed apart by the pressure of the table at the
        overclosure 0.05 times the area, without a penalty; the tangent is the derivative of the residual
        contribution."""

        with tempfile.TemporaryDirectory() as directory:
            table = os.path.join(directory, "table.txt")
            with open(table, "w") as f:
                f.write("0.0, 0.0\n100.0, 0.04\n500.0, 0.06\n")
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
            constraint = self._constraint(
                model, slaveSurface, masterSurface, penalty=None, contactType="tabular", pressureOverclosureTable=table
            )
        rng = np.random.default_rng(0)
        U = 1e-4 * rng.standard_normal(constraint.nDof)
        np.testing.assert_allclose(
            self._assembledTangent(constraint, U),
            finiteDifferenceTangent(constraint, U, np.zeros_like(U), h=1e-8),
            atol=1e-5 * 2.0e4,
        )
        self._forces(constraint, np.zeros(constraint.nDof))
        self.assertAlmostEqual(constraint.totalNormalForce, -300.0 * _SIDE**2, delta=1e-8)

    def test_the_options_of_the_law_are_checked_against_each_other(self):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        with tempfile.TemporaryDirectory() as directory:
            table = os.path.join(directory, "table.txt")
            with open(table, "w") as f:
                f.write("0.0, -0.01\n100.0, 0.04\n")
            for options, message in (
                ({"penalty": None}, "requires a penalty"),
                ({"contactType": "tabular", "pressureOverclosureTable": table}, "do not give a penalty"),
                ({"penalty": None, "contactType": "tabular"}, "requires a pressureOverclosureTable"),
                ({"pressureOverclosureTable": table}, "is for type=tabular"),
                ({"contactType": "tied", "clearance": 0.01}, "takes neither a clearance"),
                ({"clearance": 0.01, "searchDistance": 0.005}, "smaller than the clearance"),
                (
                    {
                        "penalty": None,
                        "contactType": "tabular",
                        "pressureOverclosureTable": table,
                        "searchDistance": 0.005,
                    },
                    "smaller than the clearance",
                ),
            ):
                with self.assertRaises(ValueError, msg=str(options)) as ctx:
                    self._constraint(model, slaveSurface, masterSurface, **options)
                self.assertIn(message, str(ctx.exception))

    def test_nodes_and_quadrature_points_transmit_the_same_resultant(self):
        """A uniform overlap of two flat faces: the slave nodes, each standing for its tributary area, and the
        quadrature points transmit the same resultant, the penalty times the area times the overlap."""

        resultants = {}
        for contactPoints in ("nodes", "quadraturePoints"):
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
            constraint = self._constraint(model, slaveSurface, masterSurface, contactPoints=contactPoints)
            self._forces(constraint, np.zeros(constraint.nDof))
            resultants[contactPoints] = constraint.totalNormalForce
            np.testing.assert_allclose(
                constraint.contactForceOnSlave + constraint.contactForceOnMaster, 0.0, atol=1e-10
            )
        self.assertAlmostEqual(resultants["nodes"], -1.0e4 * _SIDE**2 * 0.05, delta=1e-8)
        self.assertAlmostEqual(resultants["quadraturePoints"], resultants["nodes"], delta=1e-8)

    def test_a_point_that_tunnels_through_the_search_distance_gets_no_force(self):
        """A point out of reach at one update and inside the master body at the next has not been seen
        approaching: it is found inside, gets no force, and is reported -- the closest facet of a point inside a
        body is no indication of the way out."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=-0.5)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=0.1)
        self.assertTrue((constraint.stateOfPoints == ContactState.FREE).all())

        for node in slaveSurface.extractNodeSet():
            field["U"][field._indicesOfNodesInArray[node]] = [0.0, 0.52, 0.0]
        constraint.updateConnectivity(model)
        self.assertEqual(constraint.numberOfPointsFoundInside, constraint.nPoints)
        self.assertFalse(constraint.withinReach)
        self.assertEqual(constraint.nDof, 0)

    def test_an_overlap_deeper_than_the_search_distance_at_the_first_update_is_found_inside(self):
        """At the first update, the bodies are as the model gives them: every point is searched at any depth, and an
        overlap within the search distance is contact. A point that overlaps deeper has not been seen outside: it is
        found inside, gets no force, and is reported -- whether its overlap would be pushed apart or adjusted."""

        for initialOverlap, forceWithin in (("pushApart", -1.0e4 * _SIDE**2 * 0.05), ("adjust", 0.0)):
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
            with mock.patch.object(self.journal, "message") as message:
                deep = self._constraint(
                    model, slaveSurface, masterSurface, searchDistance=0.01, initialOverlap=initialOverlap
                )
            self.assertTrue((deep.stateOfPoints == ContactState.FOUND_INSIDE).all(), initialOverlap)
            self.assertFalse(deep.withinReach)
            np.testing.assert_array_equal(deep._initialOverlap, 0.0)
            self.assertTrue(
                any(
                    "deeper than the search distance at the first contact search" in c.args[0]
                    for c in message.mock_calls
                )
            )

            within = self._constraint(
                model, slaveSurface, masterSurface, searchDistance=0.1, initialOverlap=initialOverlap
            )
            self.assertTrue((within.stateOfPoints == ContactState.IN_CONTACT).all(), initialOverlap)
            self._forces(within, np.zeros(within.nDof))
            self.assertAlmostEqual(within.totalNormalForce, forceWithin, delta=1e-9, msg=initialOverlap)

    def test_a_point_found_inside_counts_until_it_is_seen_outside_also_deeper_than_the_search_distance(self):
        """A point found inside that goes on, deeper than the search distance, is out of sight of every facet. It has
        not left the master body: it still counts as found inside, so that a count of zero after a run means that no
        point is inside unseen. Seen outside again within the search distance, it approaches."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=-0.5)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=0.1)

        def moveTheSlaveFaceUpBy(dy: float):
            for node in slaveSurface.extractNodeSet():
                field["U"][field._indicesOfNodesInArray[node]] = [0.0, dy, 0.0]
            constraint.updateConnectivity(model)

        # tunnelled 0.02 into the master body, then on to 0.25 (beyond the search distance), and back to 0.02
        for dy in (0.52, 0.75, 0.52):
            moveTheSlaveFaceUpBy(dy)
            self.assertTrue((constraint.stateOfPoints == ContactState.FOUND_INSIDE).all(), f"dy={dy}")
            self.assertEqual(constraint.numberOfPointsFoundInside, constraint.nPoints)
            self.assertFalse(constraint.withinReach)

        moveTheSlaveFaceUpBy(0.45)
        self.assertTrue((constraint.stateOfPoints == ContactState.APPROACHING).all())
        self.assertEqual(constraint.numberOfPointsFoundInside, 0)

    def test_a_point_that_leaves_its_contact_beyond_the_search_distance_is_free_at_once(self):
        """A point in contact is not lost to the search distance; one that has left the master body is. Beyond the
        search distance it is free, and the constraint out of reach, in the update that sees it leave."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=0.1)
        self.assertTrue((constraint.stateOfPoints == ContactState.IN_CONTACT).all())

        for node in slaveSurface.extractNodeSet():
            field["U"][field._indicesOfNodesInArray[node]] = [0.0, -0.3, 0.0]
        constraint.updateConnectivity(model)
        self.assertTrue((constraint.stateOfPoints == ContactState.FREE).all())
        self.assertFalse(constraint.withinReach)
        self.assertEqual(constraint.nDof, 0)

    def test_restart_data_continues_the_pairing(self):
        """The frozen projection and the pairing states written to a checkpoint are adopted by a constraint on the
        same model."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        constraint = self._constraint(model, slaveSurface, masterSurface)
        U = 1e-3 * np.random.default_rng(3).standard_normal(constraint.nDof)
        forces = self._forces(constraint, U)

        restored = self._constraint(model, slaveSurface, masterSurface, searchDistance=1e-12)
        restored.setRestartData(constraint.getRestartData())
        np.testing.assert_array_equal(restored.stateOfPoints, constraint.stateOfPoints)
        np.testing.assert_array_equal(self._forces(restored, U), forces)

    def test_an_initial_overlap_is_ramped_out_over_the_ramp_time(self):
        """With ``initialOverlapRampTime``, the overlap at the first search is not counted at first and counted fully
        after the ramp time, starting and ending at rest: no force at the start, half of it half way, all of it at
        the end. The offset is a constant of the gap, so the tangent stays the derivative of the residual
        contribution; and a checkpoint carries it."""

        def at(time: float) -> TimeStep:
            return TimeStep(1, 0.0, 0.0, 0.0, time, time)

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        constraint = self._constraint(model, slaveSurface, masterSurface, initialOverlapRampTime=2.0)
        np.testing.assert_allclose(constraint._initialOverlap, -0.05, rtol=1e-12)
        U = np.zeros(constraint.nDof)

        fullForce = -1.0e4 * _SIDE**2 * 0.05
        for time, fraction in ((0.0, 0.0), (0.5, 0.25 - 1.0 / (2.0 * np.pi)), (1.0, 0.5), (2.0, 1.0), (3.0, 1.0)):
            P = np.zeros(constraint.nDof)
            constraint.computeKernels(U, U, P, None, at(time))
            self.assertAlmostEqual(constraint.totalNormalForce, fraction * fullForce, delta=1e-9, msg=f"t={time}")

        # Overlapping further than at the start, the point is closed before the end of the ramp.
        U = 1e-3 * np.random.default_rng(1).standard_normal(constraint.nDof)
        K = residualContributionAndTangent(constraint, U, np.zeros_like(U), at(1.0))[1]
        dP_dU = finiteDifferenceTangent(constraint, U, np.zeros_like(U), h=1e-8, timeStep=at(1.0))
        np.testing.assert_allclose(K, dP_dU, atol=1e-5 * max(np.abs(K).max(), 1.0))

        # Only the first search records the overlap.
        constraint.updateConnectivity(model)
        np.testing.assert_allclose(constraint._initialOverlap, -0.05, rtol=1e-12)

        restored = self._constraint(model, slaveSurface, masterSurface, initialOverlapRampTime=2.0)
        restored.setRestartData(constraint.getRestartData())
        for c in (constraint, restored):
            c.computeKernels(U, np.zeros_like(U), np.zeros(c.nDof), None, at(1.0))
        self.assertEqual(restored.totalNormalForce, constraint.totalNormalForce)

    def test_over_the_next_increment_a_point_that_could_close_has_its_spring(self):
        """The slave face lies 0.05 below the master face: open now, its bound is zero. Over a next increment in which
        the slave moves up by 0.1, from its velocity or from its acceleration, every point closes within it, and the
        bound over it is the one at its end, with the gradients of now (the same here); over one in which it moves up by
        0.02, or down, no point closes (``NED``'s ``follow-critical-time-step``,
        :func:`~edelweissfe.constraints.base.penaltysprings.smallestGapsWithin`)."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, -0.05)
        constraint = self._constraint(model, slaveSurface, masterSurface)
        nSlaveDof = constraint._fieldsInTheBlock[0].slave.stop
        zero = np.zeros(constraint.nDof)
        weights = np.random.default_rng(3).uniform(0.5, 2.0, constraint.nDof)
        timeStep = TimeStep(1, 0.1, 0.1, 0.1, 0.1, 0.1)

        def slaveMovedUpBy(motion: float) -> np.ndarray:
            dU = np.zeros(constraint.nDof)
            dU[:nSlaveDof] = np.tile((0.0, motion, 0.0), nSlaveDof // 3)
            return dU

        def boundOver(nextIncrement: NextIncrement | None, U: np.ndarray = zero) -> np.ndarray:
            bound = np.zeros(constraint.nDof)
            constraint.addBoundOfAbsoluteStiffnessTimes(U, zero, weights, bound, timeStep, nextIncrement)
            return bound

        self.assertFalse(boundOver(None).any())
        closing = boundOver(NextIncrement(slaveMovedUpBy(0.1), zero, timeStep))
        atTheEnd = boundOver(None, slaveMovedUpBy(0.1))
        self.assertGreater(atTheEnd.max(), 0.0)
        np.testing.assert_allclose(closing, atTheEnd, rtol=1e-12)
        accelerating = boundOver(NextIncrement(zero, slaveMovedUpBy(0.1), timeStep))
        np.testing.assert_allclose(accelerating, atTheEnd, rtol=1e-12)
        self.assertFalse(boundOver(NextIncrement(slaveMovedUpBy(0.02), zero, timeStep)).any())
        self.assertFalse(boundOver(NextIncrement(slaveMovedUpBy(-0.1), zero, timeStep)).any())

    def test_the_bound_of_the_stiffness_is_the_one_of_the_tangent_also_during_the_ramp(self):
        """For both kinds of contact points: at the start of the ramp of an initial overlap only the points that
        overlap further than at the first search are closed, and the bound of the stiffness counts just them; later,
        with more of the overlap counted, all."""

        def at(time: float) -> TimeStep:
            return TimeStep(1, 0.0, 0.0, 0.0, time, time)

        for contactPoints in ("quadraturePoints", "nodes"):
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
            constraint = self._constraint(
                model, slaveSurface, masterSurface, initialOverlapRampTime=2.0, contactPoints=contactPoints
            )
            U = 1e-3 * np.random.default_rng(2).standard_normal(constraint.nDof)
            for time in (0.0, 1.0):
                constraint.computeKernels(U, np.zeros_like(U), np.zeros(constraint.nDof), None, at(time))
                closed = constraint.numberOfPointsWithASpring
                self.assertEqual(closed < constraint.nPoints, time == 0.0, f"{contactPoints}, t={time}: {closed}")
                assertTheBoundIsTheOneOfTheTangent(constraint, U, at(time))

    def _slaveDisplacedBy(self, constraint, displacement: np.ndarray) -> np.ndarray:
        """The block's solution with the contact points' nodes displaced uniformly, the master at rest."""

        U = np.zeros(constraint.nDof)
        U[: constraint._fieldsInTheBlock[0].slave.stop] = np.tile(
            displacement, constraint._fieldsInTheBlock[0].slave.stop // 3
        )
        return U

    def test_an_adjusted_initial_overlap_is_the_state_at_rest(self):
        """With ``initialOverlap=adjust``, points that overlap the master at the first search rest there without a
        force, for good, and their gap is measured from there: pressed further in by ``d``, they carry exactly the
        force of points that just touched the master at the start, with the same tangent (the derivative of the
        residual contribution) and the same bound of the stiffness. For both kinds of contact points."""

        approach = np.array([0.0, 0.01, 0.0])
        for contactPoints in ("quadraturePoints", "nodes"):
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
            adjusted = self._constraint(
                model, slaveSurface, masterSurface, initialOverlap="adjust", contactPoints=contactPoints
            )
            self.assertTrue((adjusted.stateOfPoints == ContactState.IN_CONTACT).all())
            np.testing.assert_allclose(adjusted._initialOverlap, -0.05, rtol=1e-12)
            # at rest, also when both sides move together: touching, without a force (to round-off)
            for U in (np.zeros(adjusted.nDof), np.tile([0.3, -0.2, 0.1], adjusted.nDof // 3)):
                np.testing.assert_allclose(self._forces(adjusted, U), 0.0, atol=1e-10, err_msg=contactPoints)
                np.testing.assert_allclose(adjusted.getGaps(), 0.0, atol=1e-14)
                self.assertLess(adjusted.penaltyEnergy, 1e-20)

            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.0)
            touching = self._constraint(model, slaveSurface, masterSurface, contactPoints=contactPoints)
            self.assertEqual(touching.nDof, adjusted.nDof)

            U = self._slaveDisplacedBy(adjusted, approach)
            forces, K = residualContributionAndTangent(adjusted, U, np.zeros_like(U))
            forcesTouching, KTouching = residualContributionAndTangent(touching, U, np.zeros_like(U))
            self.assertAlmostEqual(adjusted.totalNormalForce, -1.0e4 * _SIDE**2 * 0.01, delta=1e-9)
            np.testing.assert_allclose(forces, forcesTouching, rtol=1e-10, atol=1e-10, err_msg=contactPoints)
            np.testing.assert_allclose(K, KTouching, rtol=1e-12, atol=1e-12 * np.abs(K).max())
            self.assertAlmostEqual(adjusted.deepestPenetration, 0.01, delta=1e-12)
            self.assertAlmostEqual(adjusted.penaltyEnergy, touching.penaltyEnergy, delta=1e-12)

            V = U + 1e-4 * np.random.default_rng(4).standard_normal(adjusted.nDof)
            K = residualContributionAndTangent(adjusted, V, np.zeros_like(V))[1]
            dP_dU = finiteDifferenceTangent(adjusted, V, np.zeros_like(V), h=1e-8)
            np.testing.assert_allclose(K, dP_dU, atol=1e-5 * np.abs(K).max())
            assertTheBoundIsTheOneOfTheTangent(adjusted, V)

    def test_a_contact_far_from_the_origin_follows_a_penetration_below_the_round_off_of_its_coordinates(self):
        """The gap is measured from the origins of the points, not as a difference of their coordinates (see the class
        theory, contact.rst, *Measured from the origins*). A contact a thousand lengths from the origin of
        the coordinates, whose coordinates are rounded to about 1e-13, with an initial overlap far above that
        round-off adjusted, rests exactly where it was found, and its force follows a penetration of a fraction of the
        round-off linearly: it is a smooth function of the displacements, not a staircase of the bits of the
        coordinates, on which a Newton iteration would stall."""

        origin = np.array([1e3, -1e3, 1e3])
        roundOffOfTheCoordinates = np.spacing(np.abs(origin).max())
        penalty, area = 1.0e4, _SIDE**2
        for contactPoints in ("quadraturePoints", "nodes"):
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, 1e-9, origin=origin)
            contact = self._constraint(
                model, slaveSurface, masterSurface, initialOverlap="adjust", contactPoints=contactPoints
            )
            self.assertTrue((contact.stateOfPoints == ContactState.IN_CONTACT).all())
            np.testing.assert_array_equal(self._forces(contact, np.zeros(contact.nDof)), 0.0, err_msg=contactPoints)

            for fraction in (1e-3, 1e-2, 1e-1):
                penetration = fraction * roundOffOfTheCoordinates
                # the slave, below, moves up into the master by the penetration, and along the faces
                self._forces(contact, self._slaveDisplacedBy(contact, penetration * np.array([1.0, 1.0, -0.5])))
                force = penalty * area * penetration
                np.testing.assert_allclose(
                    contact.contactForceOnSlave, [0.0, -force, 0.0], rtol=1e-6, atol=1e-9 * force, err_msg=contactPoints
                )

    def test_a_point_that_separates_comes_back_to_the_adjusted_surface(self):
        """A point that leaves the master after an adjusted initial overlap and comes back meets the master where it
        touched it at the start: no force until it is back there, the force of its further approach beyond."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, initialOverlap="adjust")

        def movedTo(y: float) -> float:
            for node in slaveSurface.extractNodeSet():
                field["U"][field._indicesOfNodesInArray[node]] = [0.0, y, 0.0]
            constraint.updateConnectivity(model)
            U = np.concatenate([field["U"][field.indexOfNode(node)] for node in constraint.nodes])
            self._forces(constraint, U)
            return constraint.totalNormalForce

        self.assertEqual(movedTo(-0.08), 0.0)  # out of the master, within the search distance
        self.assertTrue((constraint.stateOfPoints == ContactState.APPROACHING).all())
        self.assertEqual(movedTo(-0.01), 0.0)  # in the master again, short of where it touched
        self.assertTrue((constraint.stateOfPoints == ContactState.IN_CONTACT).all())
        self.assertAlmostEqual(movedTo(0.02), -1.0e4 * _SIDE**2 * 0.02, delta=1e-9)

    def test_a_checkpoint_and_a_new_master_keep_the_adjusted_overlap(self):
        """The offsets of an adjusted initial overlap are written to a checkpoint and restored, and they belong to the
        contact points: a new mesh of the master keeps them, regenerated contact points lose them (reported)."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        constraint = self._constraint(model, slaveSurface, masterSurface, initialOverlap="adjust")
        U = self._slaveDisplacedBy(constraint, np.array([0.0, 0.01, 0.0]))
        forces = self._forces(constraint, U)
        self.assertLess(constraint.totalNormalForce, 0.0)

        restored = self._constraint(model, slaveSurface, masterSurface, initialOverlap="adjust", searchDistance=1e-12)
        restored.setRestartData(constraint.getRestartData())
        np.testing.assert_array_equal(restored._initialOverlap, constraint._initialOverlap)
        np.testing.assert_array_equal(self._forces(restored, U), forces)
        restored.updateConnectivity(model)  # not the first search: nothing is recorded anew
        np.testing.assert_array_equal(restored._initialOverlap, constraint._initialOverlap)

        for touched in ("master", "slave"):
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
            constraint = self._constraint(model, slaveSurface, masterSurface, initialOverlap="adjust")
            facets = constraint._masterSurfaceSetName if touched == "master" else constraint.slave.setName
            surface = model.contactFacetRecipes[facets][0]
            change = ModelChange(kind=ModelChangeType.REFINEMENT, changedSurfaces={surface})
            self.assertTrue(constraint.refresh(model, change))
            constraint.updateConnectivity(model)
            self._forces(constraint, np.zeros(constraint.nDof))
            if touched == "master":
                np.testing.assert_allclose(constraint._initialOverlap, -0.05, rtol=1e-12)
                self.assertAlmostEqual(constraint.totalNormalForce, 0.0, delta=1e-10)
            else:
                np.testing.assert_array_equal(constraint._initialOverlap, 0.0)
                self.assertAlmostEqual(constraint.totalNormalForce, -1.0e4 * _SIDE**2 * 0.05, delta=1e-9)

    def test_a_new_master_keeps_the_states_of_the_points(self):
        """A rebuild of the master mid-contact (the retiling itself: the crest test) keeps what the pairing has learnt
        about the points (the theory, contact.rst, *One contact for every kind of contact point*): a point in contact
        deeper than the search distance
        is still searched at any depth and carries the same force, and a point found inside stays found inside,
        without a force."""

        def refineTheMaster(constraint, model):
            surface = model.contactFacetRecipes[constraint._masterSurfaceSetName][0]
            self.assertTrue(
                constraint.refresh(model, ModelChange(kind=ModelChangeType.REFINEMENT, changedSurfaces={surface}))
            )
            constraint.updateConnectivity(model)

        def moveTheSlaveFaceUpBy(dy: float):
            for node in slaveSurface.extractNodeSet():
                field["U"][field._indicesOfNodesInArray[node]] = [0.0, dy, 0.0]
            constraint.updateConnectivity(model)

        def forces() -> np.ndarray:
            U = np.concatenate([field["U"][field.indexOfNode(node)] for node in constraint.nodes])
            return self._forces(constraint, U)

        # in contact at the first update, pressed on to 0.05, five times the search distance
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.005)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=0.01)
        moveTheSlaveFaceUpBy(0.045)
        inContact = forces()
        self.assertAlmostEqual(constraint.totalNormalForce, -1.0e4 * _SIDE**2 * 0.05, delta=1e-9)
        refineTheMaster(constraint, model)
        self.assertTrue((constraint.stateOfPoints == ContactState.IN_CONTACT).all())
        np.testing.assert_allclose(forces(), inContact, rtol=1e-12, atol=1e-12 * np.abs(inContact).max())

        # tunnelled 0.02 into the master body
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=-0.5)
        field = self._addDisplacementField(model)
        constraint = self._constraint(model, slaveSurface, masterSurface, searchDistance=0.1)
        moveTheSlaveFaceUpBy(0.52)
        refineTheMaster(constraint, model)
        self.assertEqual(constraint.numberOfPointsFoundInside, constraint.nPoints)
        self.assertFalse(constraint.withinReach)

    def test_an_initial_overlap_is_pushed_apart_or_adjusted_and_nothing_else(self):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, 0.05)
        for options in (
            {"initialOverlap": "close"},
            {"initialOverlap": "adjust", "initialOverlapRampTime": 1.0},
            {"initialOverlap": "adjust", "contactType": "tied"},
        ):
            with self.assertRaises(ValueError, msg=str(options)):
                self._constraint(model, slaveSurface, masterSurface, **options)
        pushedApart = self._constraint(model, slaveSurface, masterSurface, initialOverlap="PUSHAPART")
        self.assertFalse(pushedApart.adjustsTheInitialOverlap)
        np.testing.assert_array_equal(pushedApart._initialOverlap, 0.0)  # at once: nothing to record

    def test_refresh_ignores_changes_that_do_not_touch_the_surfaces(self):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05)
        constraint = self._constraint(model, slaveSurface, masterSurface)
        self.assertFalse(constraint.refresh(model, ModelChange(kind=ModelChangeType.REFINEMENT)))


class TestContactAtCornersOfTheMaster(unittest.TestCase):
    """A contact point sliding over a plane strain master with corners, the slave a small square whose bottom left
    node is moved along a path with a prescribed overlap: around the re-entrant root of a tooth, and off the convex
    crest of a block. The contact points are the slave's nodes (``contactPoints=nodes``), so that the point followed
    is a node of the model."""

    #: The overlap of the moved node, a hundredth of the element size.
    overlap = 0.01

    def setUp(self):
        self.journal = Journal()

    def _model(self, masterBlocks: dict, masterFaces: dict) -> tuple:
        """Plane strain CPE4 squares (lower left and upper right corner each); the master surface is the given faces
        (face 1 bottom, 2 right, 3 top, 4 left). See :meth:`_modelOfQuadrilaterals`."""

        return self._modelOfQuadrilaterals(
            {name: ((x0, y0), (x1, y0), (x1, y1), (x0, y1)) for name, ((x0, y0), (x1, y1)) in masterBlocks.items()},
            masterFaces,
        )

    def _modelOfQuadrilaterals(self, masterQuadrilaterals: dict, masterFaces: dict) -> tuple:
        """Plane strain CPE4 elements (their four corners, counterclockwise), nodes shared where they coincide; the
        master surface is the given faces (face 1 from the first corner to the second, and so on), the slave the
        bottom of a small square far away, which a displacement field moves into place.

        Returns
        -------
        tuple
            ``(model, slaveSurface, masterSurface, field, slaveNodes)``.
        """

        model = FEModel(2)
        nodeAt = {}
        elements = {}
        slave = ((5.0, 5.0), (5.01, 5.0), (5.01, 5.01), (5.0, 5.01))
        with model.topology.changes():
            for name, corners in (masterQuadrilaterals | {"slave": slave}).items():
                nodes = []
                for x in corners:
                    if x not in nodeAt:
                        label = len(nodeAt) + 1
                        nodeAt[x] = model.nodes[label] = Node(label, np.array(x))
                    nodes.append(nodeAt[x])
                (elNumber,) = model.topology.reserveElementNumbers(1)
                element = DisplacementElement("CPE4", elNumber)
                element.setNodes(nodes)
                model.createElement(element)
                elements[name] = element

            model.surfaces["masterFaces"] = {
                face: ElementSet(f"m{face}", [elements[name] for name in names]) for face, names in masterFaces.items()
            }
            model.surfaces["slaveFace"] = {1: ElementSet("s", [elements["slave"]])}
            masterSetName, _ = buildContactFacets(
                model, "masterFaces", "mst", "corner", "facetConsistent", self.journal
            )
            slaveSetName, _ = buildContactFacets(model, "slaveFace", "slv", "corner", "facetConsistent", self.journal)
        # a plane model is a slice of the thickness of its sections, which the contact points stand for
        model.sections["unitThickness"] = PlaneSection(
            "unitThickness",
            model,
            {},
            [ElementSet("all", list(elements.values()))],
            configuration=PlaneSectionSchema(thickness=1.0),
        )

        for node in model.nodes.values():
            node.fields["displacement"] = 2
        field = NodeField("displacement", 2, NodeSet("all", list(model.nodes.values())))
        model.nodeFields["displacement"] = field
        return (
            model,
            model.elementSets[slaveSetName],
            model.elementSets[masterSetName],
            field,
            elements["slave"].nodes,
        )

    def _slide(self, model, slaveSurface, masterSurface, field, slaveNodes, path: np.ndarray) -> tuple:
        """Move the slave square so that its bottom left node runs along ``path``, searching and evaluating at every
        position.

        Returns
        -------
        tuple
            Per position the moved node's state, gap, normal force and the direction of its frozen gap; and the
            constraint and its displacements at the end of the path.
        """

        def moveTo(point):
            for node in slaveNodes:
                field["U"][field._indicesOfNodesInArray[node]] = point - np.array([5.0, 5.0])

        moveTo(path[0])
        configuration = SurfaceToDeformableSurfacePenaltySchema(penalty=1.0e4, contactPoints="nodes")
        constraint = IntegratedContact(
            "theContact",
            model,
            ContactPointsAtSlaveNodes(slaveSurface, model, "theContact"),
            masterSurface,
            self.journal,
            configuration=configuration,
        )
        followed = constraint.slave.surfaceNodes.index(slaveNodes[0])

        states, gaps, forces, directions = [], [], [], []
        for point in path:
            moveTo(point)
            constraint.updateConnectivity(model)
            U = np.array([field["U"][field._indicesOfNodesInArray[node]] for node in constraint.nodes]).ravel()
            constraint.computeKernels(U, np.zeros_like(U), np.zeros(constraint.nDof), None, None)
            states.append(constraint.stateOfPoints[followed])
            gaps.append(constraint.getGaps()[followed])
            forces.append(constraint._normalForcesOfPoints()[followed])
            directions.append(constraint._frozenNormals[followed].copy())
        return np.array(states), np.array(gaps), np.array(forces), np.array(directions), constraint, U

    def test_a_point_slides_around_a_reentrant_root_without_sticking_or_jumping(self):
        """The root of a tooth: the flank x = 1 (the tooth [0,1] x [0,2] on a core [0,3] x [-1,0]) meets the top of
        the core y = 0 at a re-entrant corner. A point inside the master by ``overlap`` slides down the flank and on
        along the core: it stays in contact, its gap is the signed distance to the master throughout -- the overlap
        along the faces, the distance to the corner in between -- and it is pushed out along the flank's normal, then
        diagonally, then along the core's normal."""

        d = self.overlap
        model, slaveSurface, masterSurface, field, slaveNodes = self._model(
            {
                "core1": ((0.0, -1.0), (1.0, 0.0)),
                "core2": ((1.0, -1.0), (2.0, 0.0)),
                "core3": ((2.0, -1.0), (3.0, 0.0)),
                "tooth1": ((0.0, 0.0), (1.0, 1.0)),
                "tooth2": ((0.0, 1.0), (1.0, 2.0)),
            },
            {2: ("tooth1", "tooth2"), 3: ("core2", "core3")},
        )
        down = np.column_stack((np.full(70, 1.0 - d), np.linspace(0.6, -d, 70)))
        along = np.column_stack((np.linspace(1.0 - d, 1.6, 70), np.full(70, -d)))[1:]
        path = np.vstack((down, along))

        states, gaps, forces, directions, _, _ = self._slide(
            model, slaveSurface, masterSurface, field, slaveNodes, path
        )

        self.assertTrue((states == ContactState.IN_CONTACT).all(), "the point must stay in contact")
        expected = -np.where((path[:, 0] < 1.0) & (path[:, 1] < 0.0), np.hypot(1.0 - path[:, 0], path[:, 1]), d)
        np.testing.assert_allclose(gaps, expected, rtol=1e-12)
        self.assertTrue((forces < 0.0).all(), "the point must carry a force throughout")
        np.testing.assert_allclose(directions[0], [1.0, 0.0], atol=1e-15)
        np.testing.assert_allclose(directions[69], [np.sqrt(0.5), np.sqrt(0.5)], rtol=1e-12)
        np.testing.assert_allclose(directions[-1], [0.0, 1.0], atol=1e-15)

        # At the corner the gap is frozen along the diagonal; the tangent is still the derivative of the residual, and
        # the bound of the stiffness in the critical time step takes the spring along the diagonal too.
        *_, constraint, U = self._slide(model, slaveSurface, masterSurface, field, slaveNodes, down)
        K = residualContributionAndTangent(constraint, U, np.zeros_like(U))[1]
        dP_dU = finiteDifferenceTangent(constraint, U, np.zeros_like(U), h=1e-8)
        np.testing.assert_allclose(K, dP_dU, atol=1e-5 * max(np.abs(K).max(), 1.0))
        assertTheBoundIsTheOneOfTheTangent(constraint, U)

    def test_a_point_that_slides_off_a_convex_crest_is_released(self):
        """The crest of a block [0,1] x [0,1], its top and its side the master: a point inside the block by
        ``overlap`` below the top slides in +x. Near the edge, inside, it is still pushed up -- not out of the side,
        which is closer, but across a convex crease from the top it entered through. Beyond the edge it is beside
        the block, outside of it: it is released, with the distance to the side as its gap, where measuring along
        the top's normal would have kept pushing it down."""

        d = self.overlap
        model, slaveSurface, masterSurface, field, slaveNodes = self._model(
            {"block": ((0.0, 0.0), (1.0, 1.0))}, {2: ("block",), 3: ("block",)}
        )
        path = np.column_stack((np.linspace(0.7, 1.3, 61), np.full(61, 1.0 - d)))

        states, gaps, forces, directions, _, _ = self._slide(
            model, slaveSurface, masterSurface, field, slaveNodes, path
        )

        inside = path[:, 0] < 1.0 - 1e-12
        self.assertTrue((states[inside] == ContactState.IN_CONTACT).all())
        np.testing.assert_allclose(gaps[inside], -d, rtol=1e-12)
        np.testing.assert_allclose(directions[inside], np.tile([0.0, 1.0], (inside.sum(), 1)), atol=1e-15)

        beyond = path[:, 0] > 1.0 + 1e-12
        self.assertTrue((states[beyond] == ContactState.APPROACHING).all())
        np.testing.assert_allclose(gaps[beyond], path[beyond, 0] - 1.0, rtol=1e-12)
        np.testing.assert_array_equal(forces[beyond], 0.0)

    def test_a_point_beside_a_crest_keeps_its_side_across_a_new_mesh_of_the_master(self):
        """The crest of :meth:`test_a_point_that_slides_off_a_convex_crest_is_released`: a point in contact slides to
        half its overlap from the side, which is now closer than the top it entered through. The block is refined
        into four, and the master retiled: the point's facet is carried over to the new top facet where the old one
        lay, and the point walks on from there -- it is still pushed up, not out of the side, as a search from scratch
        would push it."""

        d = self.overlap
        blocks = {"block": ((0.0, 0.0), (1.0, 1.0))} | {
            f"fine{i}{j}": ((0.5 * i, 0.5 * j), (0.5 * (i + 1), 0.5 * (j + 1))) for i in range(2) for j in range(2)
        }
        model, slaveSurface, masterSurface, field, slaveNodes = self._model(blocks, {2: ("block",), 3: ("block",)})
        path = np.array([[0.7, 1.0 - d], [1.0 - d / 2, 1.0 - d]])
        _, _, _, directions, constraint, _ = self._slide(model, slaveSurface, masterSurface, field, slaveNodes, path)
        np.testing.assert_allclose(directions[-1], [0.0, 1.0], atol=1e-15)

        def elementOf(corners: tuple):
            lowerLeft, upperRight = corners
            return next(
                element
                for element in model.elements.values()
                if np.allclose(element.nodes[0].coordinates, lowerLeft)
                and np.allclose(element.nodes[2].coordinates, upperRight)
            )

        with model.topology.changes():
            model.surfaces["masterFaces"] = {
                2: ElementSet("m2", [elementOf(blocks["fine10"]), elementOf(blocks["fine11"])]),
                3: ElementSet("m3", [elementOf(blocks["fine01"]), elementOf(blocks["fine11"])]),
            }
            buildContactFacets(model, "masterFaces", "mst", "corner", "facetConsistent", self.journal)
        self.assertTrue(
            constraint.refresh(model, ModelChange(kind=ModelChangeType.REFINEMENT, changedSurfaces={"masterFaces"}))
        )
        self.assertEqual(len(constraint.facetElements), 4)
        constraint.updateConnectivity(model)

        followed = constraint.slave.surfaceNodes.index(slaveNodes[0])
        self.assertEqual(constraint.stateOfPoints[followed], ContactState.IN_CONTACT)
        np.testing.assert_allclose(constraint._frozenNormals[followed], [0.0, 1.0], atol=1e-15)
        U = np.array([field["U"][field._indicesOfNodesInArray[node]] for node in constraint.nodes]).ravel()
        constraint.computeKernels(U, np.zeros_like(U), np.zeros(constraint.nDof), None, None)
        self.assertAlmostEqual(constraint.getGaps()[followed], -d, delta=1e-12)

        *_, fromScratch, _ = self._slide(model, slaveSurface, masterSurface, field, slaveNodes, path[1:])
        np.testing.assert_allclose(fromScratch._frozenNormals[followed], [1.0, 0.0], atol=1e-15)

    def _pointsAroundACurvedMaster(self, path: np.ndarray) -> tuple:
        """A half ring (radii 0.5 and 1, its outer face the master) tiled by nine elements of 20 degrees: a curved
        master whose facets turn by less than the crease angle from one to the next, but by more than it over two. The
        bottom left node of the slave square is moved along ``path``, given as angles in degrees, by ``overlap`` inside
        the facet it is in front of.

        Returns
        -------
        tuple
            As :meth:`_slide`.
        """

        def onCircle(radius: float, degrees: float) -> tuple:
            return (radius * np.cos(np.deg2rad(degrees)), radius * np.sin(np.deg2rad(degrees)))

        segments = {
            f"ring{k}": (
                onCircle(1.0, 20 * k),
                onCircle(1.0, 20 * (k + 1)),
                onCircle(0.5, 20 * (k + 1)),
                onCircle(0.5, 20 * k),
            )
            for k in range(9)
        }
        model, slaveSurface, masterSurface, field, slaveNodes = self._modelOfQuadrilaterals(
            segments, {1: tuple(segments)}
        )
        apothem = np.cos(np.deg2rad(10.0))
        points = np.array([onCircle(apothem - self.overlap, degrees) for degrees in path])
        return model, slaveSurface, masterSurface, field, slaveNodes, points

    @staticmethod
    def _normalAt(degrees: float) -> np.ndarray:
        return np.array([np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))])

    def test_a_point_that_slid_around_a_curved_master_in_one_update_pairs_as_a_search_from_scratch(self):
        """A point in contact at the top of the half ring (90 degrees) slides to 10 degrees within one update: past
        four facets, its closest facet across a convex crease from its facet. Walking over the master to a fixed point,
        it pairs with the facet a search from scratch finds, the one it is in front of, with the overlap as its gap. A
        single step would stop at 70 degrees, and move on by a facet in every repeated update."""

        model, slaveSurface, masterSurface, field, slaveNodes, path = self._pointsAroundACurvedMaster([90.0, 10.0])
        states, gaps, _, directions, constraint, _ = self._slide(
            model, slaveSurface, masterSurface, field, slaveNodes, path
        )
        followed = constraint.slave.surfaceNodes.index(slaveNodes[0])

        self.assertTrue((states == ContactState.IN_CONTACT).all())
        np.testing.assert_allclose(directions[0], self._normalAt(90.0), atol=1e-15)
        np.testing.assert_allclose(directions[1], self._normalAt(10.0), atol=1e-14)
        np.testing.assert_allclose(gaps[1], -self.overlap, rtol=1e-10)

        *_, fromScratch, _ = self._slide(model, slaveSurface, masterSurface, field, slaveNodes, path[1:])
        self.assertEqual(constraint._assignedFacetIdx[followed], fromScratch._assignedFacetIdx[followed])

    def test_an_update_repeated_after_a_checkpoint_pairs_the_same(self):
        """A point in contact on the facet at 70 degrees slides to 37 degrees within one update, onto the facet at 30
        degrees, across a convex crease from its facet; the facet at 50 degrees, between them, is not. One step goes
        to 50 degrees, and an update repeated there to 30: the walk goes on to 30 at once. An update repeated at the
        same configuration -- by the constraint itself, or by one restored from its checkpoint, as a resumed step
        repeats it -- then changes neither the pairing nor the forces."""

        model, slaveSurface, masterSurface, field, slaveNodes, path = self._pointsAroundACurvedMaster([70.0, 37.0])
        _, _, _, directions, constraint, U = self._slide(model, slaveSurface, masterSurface, field, slaveNodes, path)
        np.testing.assert_allclose(directions[1], self._normalAt(30.0), atol=1e-14)
        assignment, forces = constraint._assignedFacetIdx.copy(), constraint._normalForcesOfPoints()

        restored = IntegratedContact(
            "theContact",
            model,
            ContactPointsAtSlaveNodes(slaveSurface, model, "theContact"),
            masterSurface,
            self.journal,
            configuration=SurfaceToDeformableSurfacePenaltySchema(penalty=1.0e4, contactPoints="nodes"),
        )
        restored.setRestartData(constraint.getRestartData())
        for repeated in (constraint, restored):
            self.assertFalse(repeated.updateConnectivity(model), "the nodes of the constraint must not change")
            np.testing.assert_array_equal(repeated._assignedFacetIdx, assignment)
            repeated.computeKernels(U, np.zeros_like(U), np.zeros(repeated.nDof), None, None)
            np.testing.assert_array_equal(repeated._normalForcesOfPoints(), forces)

    def test_a_walk_beyond_its_bound_is_reported(self):
        """With a bound of two steps, the point stops two facets on, at 50 degrees, and the update is reported."""

        model, slaveSurface, masterSurface, field, slaveNodes, path = self._pointsAroundACurvedMaster([90.0, 10.0])
        with (
            mock.patch("edelweissfe.constraints.surfacetodeformablesurfacepenalty.maximumStepsOfThePairingWalk", 2),
            mock.patch.object(self.journal, "message") as message,
        ):
            _, _, _, directions, _, _ = self._slide(model, slaveSurface, masterSurface, field, slaveNodes, path)

        np.testing.assert_allclose(directions[1], self._normalAt(50.0), atol=1e-14)
        self.assertTrue(any("after 2 steps of the pairing" in call.args[0] for call in message.call_args_list))


class TestTie(unittest.TestCase):
    """The tie (``type=tied``): the same constraint, its points paired once and held in every direction, at rest where
    they were paired."""

    _constraint = TestIntegratedSurfaceContact._constraint
    _forces = TestIntegratedSurfaceContact._forces
    _addDisplacementField = TestIntegratedSurfaceContact._addDisplacementField
    _slaveDisplacedBy = TestIntegratedSurfaceContact._slaveDisplacedBy

    #: The penalty, per unit area.
    PENALTY = 1.0e4

    def setUp(self):
        self.journal = Journal()

    def _tie(self, penetration: float, **options) -> tuple:
        """The two hexa20 blocks, the lower one's top face tied to the upper one's bottom face, with a gap (negative
        ``penetration``) or an overlap between them."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration)
        options = {"contactType": "tied", "penalty": self.PENALTY} | options
        return model, self._constraint(model, slaveSurface, masterSurface, **options)

    def test_a_tie_with_a_gap_or_an_overlap_is_at_rest(self):
        """A gap or an overlap at the pairing is the state at rest: no force, also when both sides move together."""

        for penetration in (0.05, 0.0, -0.05):
            model, tie = self._tie(penetration)
            self.assertTrue((tie.stateOfPoints == ContactState.TIED).all())
            np.testing.assert_allclose(tie._restingOffset[:, 1], penetration, atol=1e-14)

            for U in (np.zeros(tie.nDof), np.tile([0.3, -0.2, 0.1], tie.nDof // 3)):
                forces = self._forces(tie, U)
                np.testing.assert_allclose(forces, 0.0, atol=1e-12 * self.PENALTY, err_msg=f"{penetration}")
                self.assertAlmostEqual(tie.penaltyEnergy, 0.0, delta=1e-20)

    def test_a_tie_far_from_the_origin_follows_a_displacement_below_the_round_off_of_its_coordinates(self):
        """The displacement from rest is measured from the origins of the points, not as a difference of their
        coordinates (see the theory, contact.rst, *Measured from the origins*). A tie a thousand
        lengths from the origin of the coordinates, whose coordinates are rounded to about 1e-13, is exactly at rest
        where it was paired, and its force follows a displacement of a fraction of that round-off linearly: it is a
        smooth function of the displacements, not a staircase of the bits of the coordinates, on which a Newton
        iteration would stall."""

        origin = np.array([1e3, -1e3, 1e3])
        roundOffOfTheCoordinates = np.spacing(np.abs(origin).max())
        area = _SIDE**2
        for contactPoints in ("quadraturePoints", "nodes"):
            for penetration in (-0.05, 0.0):
                model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration, origin=origin)
                tie = self._constraint(
                    model,
                    slaveSurface,
                    masterSurface,
                    contactType="tied",
                    penalty=self.PENALTY,
                    contactPoints=contactPoints,
                )
                case = f"{contactPoints}, {penetration}"
                np.testing.assert_array_equal(self._forces(tie, np.zeros(tie.nDof)), 0.0, err_msg=case)

                for fraction in (1e-3, 1e-2, 1e-1):
                    d = fraction * roundOffOfTheCoordinates * np.array([1.0, -2.0, 0.5])
                    self._forces(tie, self._slaveDisplacedBy(tie, d))
                    np.testing.assert_allclose(
                        tie.contactForceOnSlave, -self.PENALTY * area * d, rtol=1e-12, err_msg=case
                    )

    def test_a_tie_transmits_tension_compression_and_shear(self):
        """Displaced from rest by ``d``, every point is pulled back with the traction ``-k d``, in every direction:
        apart, together, and along the faces; the forces on the two sides cancel."""

        area = _SIDE**2
        for penetration in (0.05, -0.05):
            for d in ([0.0, -1e-3, 0.0], [0.0, 1e-3, 0.0], [1e-3, 0.0, -2e-3], [1e-3, -1e-3, 1e-3]):
                d = np.array(d)
                model, tie = self._tie(penetration)
                self._forces(tie, self._slaveDisplacedBy(tie, d))

                np.testing.assert_allclose(
                    tie.getTractions(),
                    np.tile(-self.PENALTY * d, (tie.nPoints, 1)),
                    rtol=1e-9,
                    atol=1e-9 * self.PENALTY * np.abs(d).max(),
                )
                force = self.PENALTY * area * d
                np.testing.assert_allclose(tie.contactForceOnSlave, -force, rtol=1e-9, atol=1e-9 * np.abs(force).max())
                np.testing.assert_allclose(tie.contactForceOnMaster, force, rtol=1e-9, atol=1e-9 * np.abs(force).max())
                energy = 0.5 * self.PENALTY * area * d @ d
                self.assertAlmostEqual(tie.penaltyEnergy, energy, delta=1e-9 * energy)
                # the normal pressure, positive in compression: pulled apart (the slave, below, moves down by
                # -d[1] > 0), the tie is in tension
                np.testing.assert_allclose(
                    tie.getNormalPressures(), self.PENALTY * d[1], rtol=1e-9, atol=1e-12 * self.PENALTY
                )

    def test_the_tangent_of_a_tie_is_the_derivative_of_its_residual_contribution(self):
        """``K == dP/dU``, symmetric, for quadrature points and nodes; the explicit path delivers the same forces."""

        for contactPoints in ("quadraturePoints", "nodes"):
            model, tie = self._tie(-0.05, contactPoints=contactPoints)
            U = 1e-3 * np.random.default_rng(5).standard_normal(tie.nDof)
            K, P = residualContributionAndTangent(tie, U, np.zeros_like(U))[1], self._forces(tie, U)
            dP_dU = finiteDifferenceTangent(tie, U, np.zeros_like(U), h=1e-8)
            scale = np.abs(K).max()
            np.testing.assert_allclose(K, dP_dU, atol=1e-6 * scale, err_msg=contactPoints)
            np.testing.assert_allclose(K, K.T, atol=1e-12 * scale)

            PExplicit = np.zeros(tie.nDof)
            tie.computeKernelsExplicit(U, np.zeros_like(U), PExplicit, None)
            np.testing.assert_array_equal(-PExplicit, P)

    def test_a_tie_is_paired_once(self):
        """Pulled apart far beyond the search distance and slid along, a tied point stays tied to the same master
        point, and is pulled back the whole way."""

        model, tie = self._tie(0.0, searchDistance=0.1)
        field = self._addDisplacementField(model)
        pairing = (tie._assignedFacetIdx.copy(), tie._frozenMasterShapeFunctions.copy())

        d = np.array([0.4, -0.5, 0.0])
        for node in model.surfaces["slaveFace"][_YMAX][0].nodes:
            field["U"][field._indicesOfNodesInArray[node]] = d
        self.assertFalse(tie.updateConnectivity(model))
        self.assertTrue((tie.stateOfPoints == ContactState.TIED).all())
        np.testing.assert_array_equal(tie._assignedFacetIdx, pairing[0])
        np.testing.assert_array_equal(tie._frozenMasterShapeFunctions, pairing[1])

        self._forces(tie, self._slaveDisplacedBy(tie, d))
        np.testing.assert_allclose(tie.contactForceOnSlave, -self.PENALTY * _SIDE**2 * d, rtol=1e-9)

    def test_points_beyond_the_search_distance_are_not_tied(self):
        model, tie = self._tie(-0.5, searchDistance=0.1)
        self.assertTrue((tie.stateOfPoints == ContactState.FREE).all())
        self.assertFalse(tie.withinReach)

    def test_a_checkpoint_continues_the_tie(self):
        """A tie restored from a checkpoint rests where the checkpointed one did, not where it would pair itself."""

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, -0.05)
        tie = self._constraint(model, slaveSurface, masterSurface, contactType="tied", penalty=self.PENALTY)
        U = 1e-3 * np.random.default_rng(3).standard_normal(tie.nDof)
        forces = self._forces(tie, U)

        field = self._addDisplacementField(model)
        for node in model.surfaces["slaveFace"][_YMAX][0].nodes:
            field["U"][field._indicesOfNodesInArray[node]] = [0.0, 0.01, 0.0]
        restored = self._constraint(model, slaveSurface, masterSurface, contactType="tied", penalty=self.PENALTY)
        self.assertFalse(np.array_equal(restored._restingOffset, tie._restingOffset))
        restored.setRestartData(tie.getRestartData())
        np.testing.assert_array_equal(restored._restingOffset, tie._restingOffset)
        np.testing.assert_array_equal(self._forces(restored, U), forces)

    def _displace(self, field, nodes, displacement):
        """Displace ``nodes`` in the model by ``displacement(X)`` of their reference coordinates ``X``."""

        for node in nodes:
            field["U"][field.indexOfNode(node)] = displacement(np.asarray(node.coordinates))

    def _evaluatedAtTheModel(self, tie, model) -> np.ndarray:
        """Evaluate the tie at the state of the model, as an iteration does, and return its tractions."""

        field = model.nodeFields["displacement"]
        self._forces(tie, np.array([field["U"][field.indexOfNode(node)] for node in tie.nodes]).ravel())
        return tie.getTractions()

    def _acceptedAtTheModel(self, tie, model) -> np.ndarray:
        """Evaluate the tie at the state of the model, accept that as the converged state of an increment, and return
        its tractions."""

        tractions = self._evaluatedAtTheModel(tie, model)
        tie.acceptLastState()
        return tractions

    def _refreshed(self, tie, model, surface: str):
        """A new mesh of ``surface``, the source surface of the slave or of the master facets, and the update of the
        connectivity that follows it."""

        self.assertTrue(tie.refresh(model, ModelChange(kind=ModelChangeType.REFINEMENT, changedSurfaces={surface})))
        tie.updateConnectivity(model)

    def _tieAndAFinerSlave(self, penetration: float, displacementAtThePairing=None, **options) -> tuple:
        """The two blocks of :meth:`_tie`, and four hexa20 elements, half the size, under the top face of the lower
        block: what a refinement of the slave side makes of its face. The model has a displacement field over all
        nodes; the tie is paired with the lower block displaced by ``displacementAtThePairing(X)``, if given.

        Returns
        -------
        tuple
            ``(model, tie, field, slaveSideNodes, refineTheSlave)``: the nodes of the lower block and of the four
            elements, and a function that refines the slave side of a tie on this model to the four elements.
        """

        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration)
        lowerBlock = model.surfaces["slaveFace"][_YMAX][0]
        unitCube = np.array(_hexa20Coordinates(0.0)) / _SIDE
        half = 0.5 * _SIDE
        finer = []
        label = max(model.nodes) + 1
        with model.topology.changes():
            for x, z in ((0.0, 0.0), (half, 0.0), (0.0, half), (half, half)):
                nodes = []
                for coordinates in np.array([x, penetration - half, z]) + half * unitCube:
                    model.nodes[label] = Node(label, coordinates)
                    nodes.append(model.nodes[label])
                    label += 1
                (elNumber,) = model.topology.reserveElementNumbers(1)
                element = DisplacementElement("C3D20", elNumber)
                element.setNodes(nodes)
                model.createElement(element)
                finer.append(element)
        slaveSideNodes = list(lowerBlock.nodes) + [node for element in finer for node in element.nodes]

        field = self._addDisplacementField(model)
        if displacementAtThePairing is not None:
            self._displace(field, lowerBlock.nodes, displacementAtThePairing)
        tie = self._constraint(
            model, slaveSurface, masterSurface, **({"contactType": "tied", "penalty": self.PENALTY} | options)
        )

        def refineTheSlave(tie):
            with model.topology.changes():
                model.surfaces["slaveFace"] = {_YMAX: ElementSet("s", finer)}
                buildContactFacets(model, "slaveFace", "slv", "midside", "facetConsistent", self.journal)
            self._refreshed(tie, model, "slaveFace")

        return model, tie, field, slaveSideNodes, refineTheSlave

    def test_a_new_mesh_of_either_side_keeps_the_state_of_the_tie(self):
        """On a change of the mesh of the master or of the slave side, the points are tied again by the tie they had:
        to the same master points, displaced from rest as they were at the last accepted state. The forces of the tie
        stay as they were, and so do the resting offsets."""

        d = np.array([2e-3, -1e-3, 3e-3])
        for surface in ("masterFace", "slaveFace"):
            model, tie = self._tie(-0.05)
            field = self._addDisplacementField(model)
            self._displace(field, model.surfaces["slaveFace"][_YMAX][0].nodes, lambda X: d)
            tie.updateConnectivity(model)
            before = self._acceptedAtTheModel(tie, model)

            self._refreshed(tie, model, surface)
            np.testing.assert_allclose(tie._restingOffset[:, 1], -0.05, atol=1e-12, err_msg=surface)
            np.testing.assert_allclose(self._acceptedAtTheModel(tie, model), before, rtol=1e-9, err_msg=surface)

    def test_a_tie_stretched_beyond_the_search_distance_stays_tied_across_a_new_mesh(self):
        """Which points are tied is decided once, at the first update, not again by a new mesh: a tie pulled apart far
        beyond the search distance stays tied, with its forces, across a new mesh of the master and a refinement of
        the slave side."""

        d = np.array([0.4, -0.5, 0.0])
        for refined in ("master", "slave"):
            model, tie, field, slaveSideNodes, refineTheSlave = self._tieAndAFinerSlave(0.0, searchDistance=0.1)
            self._displace(field, slaveSideNodes, lambda X: d)
            tie.updateConnectivity(model)
            self._acceptedAtTheModel(tie, model)

            if refined == "master":
                self._refreshed(tie, model, "masterFace")
            else:
                refineTheSlave(tie)
            self.assertTrue((tie.stateOfPoints == ContactState.TIED).all(), refined)
            self._acceptedAtTheModel(tie, model)
            np.testing.assert_allclose(
                tie.contactForceOnSlave, -self.PENALTY * _SIDE**2 * d, rtol=1e-9, err_msg=refined
            )

    def test_a_point_never_tied_is_not_tied_by_a_new_mesh(self):
        """A point beyond the search distance at the first update is never tied: not by a new mesh of the master, and
        a new point of a refined slave side is tied only where the old point nearest to it, in the reference
        configuration, was tied -- however close to the master the points are when the mesh changes."""

        # nothing within reach at the first update, then all of the slave side at the master
        model, tie, field, slaveSideNodes, refineTheSlave = self._tieAndAFinerSlave(-0.5, searchDistance=0.1)
        self.assertFalse(tie.withinReach)
        self._displace(field, slaveSideNodes, lambda X: np.array([0.0, 0.5, 0.0]))
        tie.updateConnectivity(model)
        self._acceptedAtTheModel(tie, model)
        self._refreshed(tie, model, "masterFace")
        self.assertTrue((tie.stateOfPoints == ContactState.FREE).all())
        refineTheSlave(tie)
        self.assertTrue((tie.stateOfPoints == ContactState.FREE).all())
        self.assertFalse(tie.withinReach)

        # the points near x = 2 pulled away beyond the search distance at the first update, then all back at the master
        model, tie, field, slaveSideNodes, refineTheSlave = self._tieAndAFinerSlave(
            0.0, displacementAtThePairing=lambda X: np.array([0.0, -0.5 * (X[0] / _SIDE) ** 4, 0.0]), searchDistance=0.1
        )
        tiedAtTheFirstUpdate = tie.stateOfPoints == ContactState.TIED
        self.assertTrue(0 < np.count_nonzero(tiedAtTheFirstUpdate) < tie.nPoints)
        whereTheyWere = tie.slave.referenceCoordinates()
        self._displace(field, slaveSideNodes, lambda X: np.zeros(3))
        tie.updateConnectivity(model)
        self._acceptedAtTheModel(tie, model)

        self._refreshed(tie, model, "masterFace")
        np.testing.assert_array_equal(tie.stateOfPoints == ContactState.TIED, tiedAtTheFirstUpdate)
        refineTheSlave(tie)
        _, nearestOldPoint = cKDTree(whereTheyWere).query(tie.slave.referenceCoordinates())
        tied = tie.stateOfPoints == ContactState.TIED
        np.testing.assert_array_equal(tied, tiedAtTheFirstUpdate[nearestOldPoint])
        self.assertTrue(0 < np.count_nonzero(tied) < tie.nPoints)

    def test_a_refined_slave_side_takes_the_tie_interpolated(self):
        """The new points of a refined slave side are tied to the master points, and displaced from rest, as
        interpolated from the old points along the surface -- affinely, so that a displacement from rest that varies
        linearly over the interface is handed on exactly: right after the refinement, every new point carries the
        traction of the linear field at its place, the resultant is the one before, and the gap at rest is kept. The
        nearest old point would hand on a staircase of the field instead."""

        def u(X):
            return (
                np.array([1e-3, -2e-3, 5e-4])
                + 1e-3 * np.array([[1.0, 0.0, 2.0], [-1.0, 0.0, 1.5], [3.0, 0.0, -1.0]]) @ X
            )

        for contactPoints in ("quadraturePoints", "nodes"):
            model, tie, field, slaveSideNodes, refineTheSlave = self._tieAndAFinerSlave(
                -0.05, contactPoints=contactPoints
            )
            # old and new nodes alike, as a refinement interpolates a linear field
            self._displace(field, slaveSideNodes, u)
            tie.updateConnectivity(model)
            before = self._acceptedAtTheModel(tie, model)
            resultant = tie.contactForceOnSlave
            nOldPoints = tie.nPoints
            expected = -self.PENALTY * np.array([u(X) for X in tie.slave.originsOfLocatedPoints()])
            np.testing.assert_allclose(before, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())

            refineTheSlave(tie)
            self.assertGreater(tie.nPoints, nOldPoints, contactPoints)
            self.assertTrue((tie.stateOfPoints == ContactState.TIED).all(), contactPoints)
            expected = -self.PENALTY * np.array([u(X) for X in tie.slave.originsOfLocatedPoints()])
            np.testing.assert_allclose(
                self._acceptedAtTheModel(tie, model),
                expected,
                rtol=1e-12,
                atol=1e-12 * np.abs(expected).max(),
                err_msg=contactPoints,
            )
            np.testing.assert_allclose(tie.contactForceOnSlave, resultant, rtol=1e-12, err_msg=contactPoints)
            np.testing.assert_allclose(tie._restingOffset[:, 1], -0.05, atol=1e-12, err_msg=contactPoints)

    def test_a_resumed_tie_refined_before_its_first_evaluation_keeps_its_forces(self):
        """A resumed run may refine its mesh at the start of its first increment, before any evaluation. What the tie
        hands on is the state of the points that the checkpoint holds, so its forces are those of the uninterrupted
        run -- across a new mesh of the master and a refinement of the slave side."""

        def u(X):
            return np.array([2e-3, -1e-3, 3e-3]) + 1e-3 * np.array([X[2], 0.0, -X[0]])

        for refined in ("master", "slave"):
            model, tie, field, slaveSideNodes, refineTheSlave = self._tieAndAFinerSlave(-0.05)
            self._displace(field, slaveSideNodes, u)
            tie.updateConnectivity(model)
            self._acceptedAtTheModel(tie, model)
            checkpoint = tie.getRestartData()

            # the run goes on in a new process: a new constraint, which would pair itself where the model is now
            resumed = self._constraint(
                model,
                model.elementSets[tie.slave.setName],
                model.elementSets[tie._masterSurfaceSetName],
                contactType="tied",
                penalty=self.PENALTY,
            )
            resumed.setRestartData(checkpoint)
            if refined == "master":
                self._refreshed(resumed, model, "masterFace")
            else:
                refineTheSlave(resumed)
            expected = -self.PENALTY * np.array([u(X) for X in resumed.slave.originsOfLocatedPoints()])
            np.testing.assert_allclose(
                self._evaluatedAtTheModel(resumed, model),
                expected,
                rtol=1e-12,
                atol=1e-12 * np.abs(expected).max(),
                err_msg=refined,
            )

    def test_a_fall_back_hands_on_the_state_it_falls_back_to(self):
        """What a new mesh hands on is the state of the last accepted increment: not an iterate, and after a fall-back
        to a checkpoint not the trajectory that was abandoned, but the state of the checkpoint."""

        d, astray = np.array([2e-3, -1e-3, 3e-3]), np.array([-5e-3, 4e-3, 1e-3])
        model, tie, field, slaveSideNodes, _ = self._tieAndAFinerSlave(-0.05)
        self._displace(field, slaveSideNodes, lambda X: d)
        tie.updateConnectivity(model)
        before = self._acceptedAtTheModel(tie, model)
        checkpoint = tie.getRestartData()

        # the next increment goes astray: evaluated, never accepted, and abandoned for the checkpoint
        self._displace(field, slaveSideNodes, lambda X: astray)
        self._evaluatedAtTheModel(tie, model)
        self._displace(field, slaveSideNodes, lambda X: d)
        tie.setRestartData(checkpoint)

        self._refreshed(tie, model, "masterFace")
        np.testing.assert_allclose(self._evaluatedAtTheModel(tie, model), before, rtol=1e-12)

    def test_masses_on_a_tie_have_the_critical_time_step_of_its_springs(self):
        """Masses at the slave nodes, tied to a held master: with the nodes as contact points, every slave degree of
        freedom :math:`a` sits on one spring of the stiffness :math:`k A` along its axis, so the critical time step is
        exactly :math:`2 \\sqrt{m_a / (k A)}` at the stiffest of them, and the bound of the stiffness gives exactly
        that (``NED`` weighs the columns by :math:`1/\\sqrt{M}`, a held degree of freedom by zero). With the quadrature
        points as contact points the springs couple the nodes of a face: the bound is above the exact eigenvalue, the
        estimate below the exact critical time step. Either way the bound is the one of the tangent."""

        for contactPoints in ("nodes", "quadraturePoints"):
            model, tie = self._tie(-0.05, contactPoints=contactPoints)
            nSlave = tie._fieldsInTheBlock[0].slave.stop
            masses = np.repeat(np.random.default_rng(7).uniform(1.0, 3.0, nSlave // 3), 3)
            weights = np.zeros(tie.nDof)
            weights[:nSlave] = 1.0 / np.sqrt(masses)
            U = 1e-3 * np.random.default_rng(8).standard_normal(tie.nDof)

            bound = np.zeros(tie.nDof)
            tie.addBoundOfAbsoluteStiffnessTimes(U, np.zeros_like(U), weights, bound, None)
            estimate = 2.0 / np.sqrt(np.max(weights * bound))

            K = residualContributionAndTangent(tie, U, np.zeros_like(U))[1][:nSlave, :nSlave]
            s = weights[:nSlave]
            exact = 2.0 / np.sqrt(np.max(np.linalg.eigvalsh(s[:, None] * K * s[None, :])))
            if contactPoints == "nodes":
                springs = self.PENALTY * tie.slave.areas
                np.testing.assert_allclose(K, np.diag(np.repeat(springs, 3)), atol=1e-12 * springs.max())
                self.assertAlmostEqual(estimate, exact, delta=1e-12 * exact)
            else:
                self.assertLess(estimate, exact)
                self.assertGreater(estimate, 0.5 * exact)
            assertTheBoundIsTheOneOfTheTangent(tie, U)

    def test_a_tie_takes_no_ramp_and_only_this_constraint_ties(self):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, 0.05)
        with self.assertRaises(ValueError):
            self._constraint(model, slaveSurface, masterSurface, contactType="tied", initialOverlapRampTime=1.0)
        with self.assertRaises(ValueError):
            penaltyLaw("tied", 1.0)


def test_a_refinement_of_the_master_keeps_the_state_of_the_tie(tmp_path, monkeypatch):
    """The deck ``SurfaceTieHexa20AMR``: a tie, loaded, whose master side is retiled by a refinement of its elements.
    Right after the refinement, each point tied again to its master point, displaced from rest as at the last accepted
    state, the tie exerts the forces it exerted before. And it stays a tie with the gap at rest it started with."""

    from pathlib import Path

    from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
    from edelweissfe.utils.inputfileparser import parseInputFile

    refreshOfTheContact = IntegratedContact.refresh
    forcesAcrossTheRefinement = []

    def tractionsAtTheModel(tie, model) -> np.ndarray:
        field = model.nodeFields["displacement"]
        U = np.concatenate([field["U"][field.indexOfNode(node)] for node in tie.nodes])
        tie.computeKernels(U, np.zeros_like(U), np.zeros_like(U), None, None)
        return tie.getTractions()

    def recordingRefresh(self, model, change):
        # an evaluation hands nothing on: only an accepted state is
        before, nMasterFacetsBefore = tractionsAtTheModel(self, model), len(self.facetElements)
        refreshed = refreshOfTheContact(self, model, change)
        if refreshed:
            self.updateConnectivity(model)
            after = tractionsAtTheModel(self, model)
            forcesAcrossTheRefinement.append((before, after, nMasterFacetsBefore, len(self.facetElements)))
        return refreshed

    monkeypatch.setattr(IntegratedContact, "refresh", recordingRefresh)
    monkeypatch.chdir(tmp_path)
    deck = Path(__file__).parents[1] / "testfiles" / "edelweiss-only" / "SurfaceTieHexa20AMR" / "test.inp"
    model, _ = finiteElementSimulation(parseInputFile(str(deck)), verbose=False, suppressPlots=True)

    assert len(forcesAcrossTheRefinement) == 1
    before, after, nMasterFacetsBefore, nMasterFacetsAfter = forcesAcrossTheRefinement[0]
    assert nMasterFacetsAfter == 4 * nMasterFacetsBefore  # the master face became four
    assert np.abs(before[:, 2]).min() > 0.0  # loaded
    np.testing.assert_allclose(after, before, rtol=1e-8, atol=1e-8 * np.abs(before).max())

    tie = model.constraints["tie"]
    assert (tie.stateOfPoints == ContactState.TIED).all()
    np.testing.assert_allclose(tie._restingOffset[:, 2], 0.02, atol=1e-12)


class BondedNormalLaw(PenaltyLaw):
    """A toy law, defined here and nowhere in the library: each point is paired once and bonded to the master in the
    direction of the normal only, free to slide along the surface -- one linear spring along the frozen normal at every
    point, of the stretch :math:`\\bar{n} \\cdot \\boldsymbol{d}` (the gap from rest), in tension and in
    compression."""

    name = "bonded"

    pairsOnce = True

    def __init__(self, penalty):
        self.penalty = penalty

    def springs(self, areas, gaps, normals, displacementsFromRest=None):
        stiffness = self.penalty * areas
        return [
            PenaltySprings(
                np.arange(len(gaps)),
                normals,
                stiffness * gaps,
                stiffness,
                0.5 * stiffness * gaps**2,
            )
        ]


class TestALawDefinedOutsideTheLibrary(unittest.TestCase):
    """A law is a class with its springs and whether it pairs once (:class:`BondedNormalLaw`): it plugs into the
    constraint through the registry of laws, and the constraint pairs, assembles, bounds and reports it without a
    change."""

    _constraint = TestIntegratedSurfaceContact._constraint
    _forces = TestIntegratedSurfaceContact._forces
    _addDisplacementField = TestIntegratedSurfaceContact._addDisplacementField
    _slaveDisplacedBy = TestIntegratedSurfaceContact._slaveDisplacedBy

    #: The penalty, per unit area.
    PENALTY = 1.0e4

    def setUp(self):
        self.journal = Journal()
        registered = mock.patch.dict(penaltyLawsAndTheTie, {BondedNormalLaw.name: BondedNormalLaw})
        registered.start()
        self.addCleanup(registered.stop)

    def _bonded(self, **options):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, -0.05)
        options = {"contactType": BondedNormalLaw.name, "penalty": self.PENALTY} | options
        return model, self._constraint(model, slaveSurface, masterSurface, **options)

    def test_it_pairs_once_and_holds_the_points_along_the_normal_only(self):
        """Paired once, every point stays with its master point however far it moves, and is pulled back along the
        normal in tension as in compression, whatever it slides along the faces."""

        model, bonded = self._bonded(searchDistance=0.1)
        self.assertIsInstance(bonded.law, BondedNormalLaw)
        self.assertTrue((bonded.stateOfPoints == ContactState.TIED).all())

        # pulled apart beyond the search distance and slid along: still paired with the same master points
        field = self._addDisplacementField(model)
        pairing = bonded._assignedFacetIdx.copy()
        for node in model.surfaces["slaveFace"][_YMAX][0].nodes:
            field["U"][field._indicesOfNodesInArray[node]] = [0.4, -0.5, 0.0]
        self.assertFalse(bonded.updateConnectivity(model))
        np.testing.assert_array_equal(bonded._assignedFacetIdx, pairing)

        area = _SIDE**2
        normal = np.array([0.0, -1e-3, 0.0])
        self._forces(bonded, self._slaveDisplacedBy(bonded, normal))
        np.testing.assert_allclose(
            bonded.getTractions(), np.tile(-self.PENALTY * normal, (bonded.nPoints, 1)), atol=1e-9
        )
        np.testing.assert_allclose(bonded.contactForceOnSlave, -self.PENALTY * area * normal, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(bonded.contactForceOnMaster, self.PENALTY * area * normal, rtol=1e-9, atol=1e-9)
        self.assertAlmostEqual(bonded.penaltyEnergy, 0.5 * self.PENALTY * area * 1e-6, delta=1e-12)
        self.assertEqual(bonded.numberOfPointsWithASpring, bonded.nPoints)

        sliding = np.array([1e-3, 0.0, -2e-3])
        np.testing.assert_allclose(self._forces(bonded, self._slaveDisplacedBy(bonded, sliding)), 0.0, atol=1e-9)
        np.testing.assert_allclose(bonded.getTractions(), 0.0, atol=1e-9)

    def test_its_tangent_and_bound_are_those_of_its_springs(self):
        for contactPoints in ("quadraturePoints", "nodes"):
            model, bonded = self._bonded(contactPoints=contactPoints)
            U = 1e-3 * np.random.default_rng(11).standard_normal(bonded.nDof)
            K, P = residualContributionAndTangent(bonded, U, np.zeros_like(U))[1], self._forces(bonded, U)
            dP_dU = finiteDifferenceTangent(bonded, U, np.zeros_like(U), h=1e-8)
            scale = np.abs(K).max()
            np.testing.assert_allclose(K, dP_dU, atol=1e-6 * scale, err_msg=contactPoints)
            np.testing.assert_allclose(K, K.T, atol=1e-12 * scale)
            assertTheBoundIsTheOneOfTheTangent(bonded, U)

            PExplicit = np.zeros(bonded.nDof)
            bonded.computeKernelsExplicit(U, np.zeros_like(U), PExplicit, None)
            np.testing.assert_array_equal(-PExplicit, P)


if __name__ == "__main__":
    unittest.main()


def test_a_clearance_and_a_table_from_an_input_deck(tmp_path, monkeypatch):
    """The deck ``SurfaceToDeformableSurfaceContactPatch`` (two blocks of E = 1.8e4, nu = 0, unit area, 1 long, apart by
    0.02, pushed together by 0.06), with the clearance :math:`c_0 = 0.01` given as an option, and with a table of
    pressures that is the same law (the penalty k = 3e7 from the overclosure -0.01): the faces close 0.01 earlier,
    so the pressure is :math:`\\sigma = (0.06 - 0.02 + c_0) / (2/E + 1/k)` in both."""

    from pathlib import Path

    from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
    from edelweissfe.utils.inputfileparser import parseInputFile

    deck = Path(__file__).parents[1] / "testfiles" / "edelweiss-only" / "SurfaceToDeformableSurfaceContactPatch"
    patch = (deck / "test.inp").read_text()
    law = "penalty=3e7, type=linear,"
    assert patch.count(law) == 1
    (tmp_path / "table.txt").write_text("** pressure, overclosure\n0.0, -0.01\n3e5, 0.0\n")
    monkeypatch.chdir(tmp_path)

    youngsModulus, penalty, clearance = 1.8e4, 3e7, 0.01
    pressure = (0.06 - 0.02 + clearance) / (2.0 / youngsModulus + 1.0 / penalty)
    for options in ("penalty=3e7, type=linear, clearance=0.01,", "type=tabular, pressureOverclosureTable=table.txt,"):
        (tmp_path / "test.inp").write_text(patch.replace(law, options))
        model, _ = finiteElementSimulation(parseInputFile("test.inp"), verbose=False, suppressPlots=True)
        np.testing.assert_allclose(model.constraints["contact"].totalNormalForce, -pressure, rtol=1e-9, err_msg=options)
