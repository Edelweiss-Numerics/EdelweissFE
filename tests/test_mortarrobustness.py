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
"""The mortar contact on the geometry of a real model (an anchor channel cast into concrete, hex20): curved
surfaces discretised differently on both sides, facets that wrap rounded edges, flat surfaces that slide over
each other without load. Each class pins one of the defects found there:

* the broad phase returned the facets of a whole leaf of its hierarchy, the far side of a cylinder among them;
* the dual basis weighted a gap that is nowhere negative into a negative one (testFunctions=standard avoids it);
* the dual basis gave negative nodal weights under partial coverage: the CONQUAD8 transformation left the corner
  function negative in part, and a sliver fell back to the dual basis of the whole element;
* a mortar facet met at a grazing angle was coupled over a distance far beyond the reach of the search;
* the node-wise adjustment pulled a node beside the mortar surface, in its plane, onto its edge;
* surfaces that overlap between their nodes were not adjusted, and pressed each other apart by round-off;
* the weighted adjustment took the dual nodal opening for the geometry and moved nodes beside an open gap;
* the dense block of the first increment, and of every increment under geometryUpdate=incomplete;
* surfaces that start out touching pressed each other apart by round-off.
"""

import unittest

import numpy as np

import edelweissfe.utils.inputfileparser  # noqa: F401 bootstrap input language
from edelweissfe.models.femodel import FEModel
from edelweissfe.points.node import Node
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.timesteppers.timestep import TimeStep


def _timeStep(number=1):
    return TimeStep(
        number=number, stepProgressIncrement=1.0, stepProgress=1.0, timeIncrement=1.0, stepTime=1.0, totalTime=number
    )


class _Surfaces:
    """Contact surfaces of CONQUAD8 facets built directly from points, in one model."""

    def __init__(self):
        from edelweissfe.config.elementlibrary import getElementClass

        self.model = FEModel(3)
        self.elementClass = getElementClass("CONQUAD8", "edelweiss")
        self._pool = {}

    def node(self, x, side):
        from edelweissfe.variables.fieldvariable import FieldVariable

        key = (side, *np.round(x, 12))
        if key not in self._pool:
            n = Node(10000 + len(self.model.nodes), np.array(x, dtype=float))
            n.fields["displacement"] = FieldVariable(n, "displacement")
            self.model.nodes[n.label] = n
            self._pool[key] = n
        return self._pool[key]

    def facet(self, points, side, flip=False):
        """A facet from its eight points in the CONQUAD8 order, its normal ``dx/dxi x dx/deta`` (reversed by
        ``flip``); the facets of one ``side`` share their nodes, the two sides do not."""
        if flip:
            points = [points[k] for k in (0, 3, 2, 1, 7, 6, 5, 4)]
        label = 1 + len(self.model.elements)
        element = self.elementClass("CONQUAD8", label)
        element.setNodes([self.node(p, side) for p in points])
        self.model.elements[label] = element
        return element

    def cylinder(self, radius, nPhi, phi1, height, side, flip=False):
        """Facets on the cylinder ``radius`` about the z axis, from phi = 0 to ``phi1``, one row over the height,
        every node -- mid-side nodes included -- on the circle; the normal points away from the axis unless
        ``flip``."""

        def p(phi, z):
            return [radius * np.cos(phi), radius * np.sin(phi), z]

        phis = np.linspace(0.0, phi1, nPhi + 1)
        facets = []
        for a, b in zip(phis[:-1], phis[1:]):
            m = 0.5 * (a + b)
            facets.append(
                self.facet(
                    [
                        p(a, 0),
                        p(b, 0),
                        p(b, height),
                        p(a, height),
                        p(m, 0),
                        p(b, height / 2),
                        p(m, height),
                        p(a, height / 2),
                    ],
                    side,
                    flip,
                )
            )
        return facets

    def constraint(self, slave, master, **options):
        from edelweissfe.constraints.mortarcontact import Constraint as MortarContact
        from edelweissfe.journal.journal import Journal

        self.model.elementSets["nonMortar_facets"] = ElementSet("nonMortar_facets", slave)
        self.model.elementSets["mortar_facets"] = ElementSet("mortar_facets", master)
        settings = dict(nonMortarSurface="nonMortar_facets", mortarSurface="mortar_facets", formulation="penalty")
        settings.update(options)
        return MortarContact("contact", self.model, Journal(verbose=False), **settings)


def _flatFacet(x0, x1, y0, y1, z):
    """The eight points of a flat facet ``[x0, x1] x [y0, y1]`` at height ``z`` (``z`` may be a function of x)."""
    zf = z if callable(z) else (lambda x: z)
    xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    xy = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (xm, y0), (x1, ym), (xm, y1), (x0, ym)]
    return [[x, y, zf(x)] for x, y in xy]


def _coupling(constraint, testFunctions):
    """The mortar coupling of the constraint with the given test functions, at U = 0."""
    from edelweissfe.constraints.mortarcontact import ContactElement
    from edelweissfe.utils.mortarcoupling import computeMortarCoupling

    X = constraint._currentCoordinates()
    return computeMortarCoupling(
        constraint.nonMortarFacets,
        constraint.mortarFacets,
        dict(zip(constraint._nodes, X)),
        constraint.nonMortarNodeToIndex,
        constraint.mortarNodeToIndex,
        constraint.computeNormals(),
        3,
        ContactElement,
        testFunctions=testFunctions,
    )


def _weightedOpenings(constraint, testFunctions):
    """The pointwise openings g_I / D_II of the coupling with the given test functions, at U = 0."""
    X = constraint._currentCoordinates()
    nS = constraint.nNonMortarNodes
    coupling = _coupling(constraint, testFunctions)
    weakGap = sum(coupling.Mn[c] @ X[nS:, c] - coupling.Dn[c] @ X[:nS, c] for c in range(3))
    weights = np.asarray(coupling.D.sum(axis=1)).ravel()
    covered = np.abs(weights) > 1e-10
    return weakGap[covered] / weights[covered]


class TestBroadPhaseIsExact(unittest.TestCase):
    """A leaf of the bounding volume hierarchy holds two facets; a query that overlaps the box of only one of them
    returns only that one. The other may lie on the far side of a cylinder, where the clipping in the auxiliary
    plane cannot reject it."""

    def test_a_leaf_returns_only_its_overlapping_facets(self):
        from edelweissfe.utils.mortargeometry import (
            buildBoundingVolumeHierarchy,
            queryBoundingVolumeHierarchy,
        )

        near = ("near", np.array([0.0, 0.0, 0.5]), np.array([-1.0, -1.0, 0.4]), np.array([1.0, 1.0, 0.6]))
        far = ("far", np.array([0.0, 0.0, -0.5]), np.array([-1.0, -1.0, -0.6]), np.array([1.0, 1.0, -0.4]))
        root = buildBoundingVolumeHierarchy([near, far])
        self.assertTrue(root.isLeaf(), "two facets make one leaf -- the case under test")
        found = []
        queryBoundingVolumeHierarchy(root, np.array([-0.1, -0.1, 0.3]), np.array([0.1, 0.1, 0.7]), found)
        self.assertEqual(found, ["near"])


class TestStandardBasisWeighting(unittest.TestCase):
    """A flat facet under a mortar surface that touches it on one half and rises away from it on the other: the
    gap is nowhere negative. The dual basis weights it into a negative opening at a node (it extrapolates the gap
    of the covered part); the non-negative standard basis of testFunctions=standard does not."""

    def setUp(self):
        s = _Surfaces()
        slave = [s.facet(_flatFacet(0.0, 1.0, 0.0, 1.0, 0.0), "slave")]
        master = [
            s.facet(_flatFacet(0.0, 0.5, 0.0, 1.0, 0.0), "master", flip=True),
            s.facet(_flatFacet(0.5, 1.0, 0.0, 1.0, lambda x: 0.4 * (2.0 * (x - 0.5)) ** 2), "master", flip=True),
        ]
        self.constraint = s.constraint(slave, master)

    def test_the_dual_basis_turns_an_open_gap_into_a_penetration(self):
        self.assertLess(np.min(_weightedOpenings(self.constraint, "dual")), -1e-3)

    def test_the_standard_basis_does_not(self):
        self.assertGreaterEqual(np.min(_weightedOpenings(self.constraint, "standard")), -1e-12)

    def test_the_non_negative_transformed_basis_has_no_negative_part(self):
        from edelweissfe.config.elementlibrary import getElementClass

        for elType in ("CONQUAD8", "CONTRI6", "CONLINE3"):
            element = getElementClass(elType, "edelweiss")(elType, 0)
            T = element.getBasisTransformation(nonNegative=True)
            if elType == "CONQUAD8":
                points = [np.array([a, b]) for a in np.linspace(-1, 1, 61) for b in np.linspace(-1, 1, 61)]
            elif elType == "CONTRI6":
                grid = np.linspace(0, 1, 61)
                points = [np.array([a, b]) for a in grid for b in grid if a + b <= 1.0]
            else:
                points = [np.array([a]) for a in np.linspace(-1, 1, 201)]
            values = np.array([T @ element.getShapeFunctions(p) for p in points])
            with self.subTest(elType):
                self.assertGreaterEqual(values.min(), -1e-14)
                np.testing.assert_allclose(values.sum(axis=1), 1.0, atol=1e-14)


class TestDualWeightsUnderPartialCoverage(unittest.TestCase):
    """A CONQUAD8 slave facet covered by a flat, touching mortar facet only along one edge. The dual basis is
    biorthogonal on the covered part, so every nodal weight is the integral of the transformed basis there; over
    these strips none is negative. (The CONQUAD8 corner function of the dual basis, alpha = 1/3, has a small
    negative part near the opposite corner, which gave weights of about -1e-3 of the largest in the anchor
    channel; the standard basis takes alpha = 3/8 and has none.) A strip so thin that the system of the covered part is
    singular is a sliver: it is weighted with the standard basis, not with the dual basis of the whole element,
    which is not biorthogonal on the strip (weights down to -0.45 of the largest)."""

    def _weights(self, width):
        s = _Surfaces()
        slave = [s.facet(_flatFacet(0.0, 1.0, 0.0, 1.0, 0.0), "slave")]
        master = [s.facet(_flatFacet(-0.5, width, -0.5, 1.5, 0.0), "master", flip=True)]
        coupling = _coupling(s.constraint(slave, master), "dual")
        return np.asarray(coupling.D.sum(axis=1)).ravel(), coupling.slivers

    def test_a_partly_covered_facet_has_no_negative_weight(self):
        for width in (0.1, 0.3, 0.5, 0.7):
            with self.subTest(width=width):
                weights, slivers = self._weights(width)
                self.assertEqual(slivers, [])
                self.assertGreaterEqual(weights.min(), -1e-12 * np.abs(weights).max())
                # the weights add up to the covered area
                self.assertAlmostEqual(weights.sum(), width, places=10)

    def test_a_sliver_takes_the_standard_basis(self):
        weights, slivers = self._weights(1e-6)
        self.assertEqual(len(slivers), 1)
        self.assertGreaterEqual(weights.min(), -1e-12 * np.abs(weights).max())
        self.assertAlmostEqual(weights.sum(), 1e-6, places=14)


class TestTestFunctionsOption(unittest.TestCase):
    """testFunctions: dual by default, standard for formulation=penalty only."""

    def _constraint(self, **options):
        s = _Surfaces()
        slave = [s.facet(_flatFacet(0.0, 1.0, 0.0, 1.0, 0.0), "slave")]
        master = [s.facet(_flatFacet(0.0, 1.0, 0.0, 1.0, 0.0), "master", flip=True)]
        return s.constraint(slave, master, **options)

    def test_dual_is_the_default(self):
        self.assertEqual(self._constraint().testFunctions, "dual")

    def test_standard_with_the_penalty_formulation(self):
        self.assertEqual(self._constraint(testFunctions="standard").testFunctions, "standard")

    def test_standard_is_refused_with_the_lagrange_formulation(self):
        with self.assertRaisesRegex(ValueError, "testFunctions=standard needs formulation=penalty"):
            self._constraint(formulation="lagrange", testFunctions="standard")

    def test_an_unknown_choice_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown testFunctions"):
            self._constraint(testFunctions="mixed")


class TestGaussPointsWithinReach(unittest.TestCase):
    """A mortar facet that rises steeply from the slave facet: the auxiliary plane meets its far part at a grazing
    angle, and the points there lie farther from the slave facet than the search reaches. They are dropped, and
    every point that is kept lies within reach."""

    def test_points_beyond_the_reach_are_dropped(self):
        from edelweissfe.constraints.mortarcontact import ContactElement
        from edelweissfe.utils.mortarcoupling import (
            SEARCH_MARGIN_FACTOR,
            computeMortarCoupling,
        )

        s = _Surfaces()
        slave = [s.facet(_flatFacet(0.0, 1.0, 0.0, 1.0, 0.0), "slave")]
        master = [s.facet(_flatFacet(0.0, 1.0, 0.0, 1.0, lambda x: 0.6 * x), "master", flip=True)]
        constraint = s.constraint(slave, master)
        X = constraint._currentCoordinates()
        coupling = computeMortarCoupling(
            constraint.nonMortarFacets,
            constraint.mortarFacets,
            dict(zip(constraint._nodes, X)),
            constraint.nonMortarNodeToIndex,
            constraint.mortarNodeToIndex,
            constraint.computeNormals(),
            3,
            ContactElement,
            recordIntegration=True,
            testFunctions="standard",
        )
        reach = SEARCH_MARGIN_FACTOR * (1.0 + 1.0)
        self.assertGreater(coupling.outOfReachGaussPoints, 0, "no point beyond reach -- test is vacuous")
        self.assertTrue(coupling.gaussPoints, "no point kept -- test is vacuous")
        self.assertLessEqual(max(abs(gp.gap) for gp in coupling.gaussPoints), reach)


class TestNodeWiseAdjustmentLeavesNodesBesideTheSurface(unittest.TestCase):
    """A slave node in the plane of a flat mortar face, beyond its edge where a side face of the mortar surface
    joins: its signed distance is zero up to round-off, and it must stay where it is."""

    def test_a_coplanar_node_beside_the_edge_is_not_moved(self):
        from edelweissfe.constraints.base.contactadjust import adjustSlaveNodes

        s = _Surfaces()
        # the mortar body fills x < 1, z < 0: its top face and the side face at x = 1, outward normals +z and +x
        master = [
            s.facet(_flatFacet(0.0, 1.0, 0.0, 1.0, 0.0), "master"),
            s.facet(
                [[1, 0, 0], [1, 1, 0], [1, 1, -1], [1, 0, -1], [1, 0.5, 0], [1, 1, -0.5], [1, 0.5, -1], [1, 0, -0.5]],
                "master",
                flip=True,
            ),
        ]
        slave = [s.facet(_flatFacet(1.5, 2.5, 0.0, 1.0, 0.0), "slave")]
        before = {n: n.coordinates.copy() for n in slave[0].nodes}
        moved = adjustSlaveNodes(s.model, slave, master, 0.0, "contact", None, "test")
        self.assertEqual(moved, [])
        for n, x in before.items():
            np.testing.assert_array_equal(n.coordinates, x)


class TestWeightedAdjustment(unittest.TestCase):
    """A shaft in a hole: both surfaces are the same cylinder, the hole with two quadratic facets per quarter, the
    shaft with four. Every node lies on the circle, and yet the two surfaces overlap between the nodes by
    micrometres. adjust=0 removes that in the weighted sense of the non-negative standard basis, whatever basis
    the analysis weights with: the surfaces then start out without force under testFunctions=standard, and the
    same nodes move by the same amounts under testFunctions=dual."""

    def _pair(self, adjust, testFunctions="dual"):
        s = _Surfaces()
        # the hole's outward normal points to the axis, the shaft's away from it
        hole = s.cylinder(1.0, 2, 0.5 * np.pi, 1.0, "hole", flip=True)
        shaft = s.cylinder(1.0, 4, 0.5 * np.pi, 1.0, "shaft")
        options = dict(penaltyStiffness=1.0e5, testFunctions=testFunctions)
        if adjust is not None:
            options["adjust"] = adjust
        return s.constraint(hole, shaft, **options)

    def test_the_discretisations_overlap_without_adjustment(self):
        for testFunctions in ("dual", "standard"):
            with self.subTest(testFunctions):
                self.assertLess(np.min(_weightedOpenings(self._pair(None, testFunctions), testFunctions)), -1e-6)

    def test_adjust_zero_leaves_no_overlap_and_no_force(self):
        constraint = self._pair(0.0, "standard")
        openings = _weightedOpenings(constraint, "standard")
        self.assertGreaterEqual(np.min(openings), -1e-10)
        self.assertGreater(int(np.sum(np.abs(openings) < 1e-10)), 0, "no node touches -- test is vacuous")
        n = constraint.nDof
        P = np.zeros(n)
        constraint.computeKernels(np.zeros(n), np.zeros(n), P, np.zeros((n, n)), _timeStep())
        self.assertEqual(float(np.max(np.abs(P))), 0.0, "the touching surfaces press each other by round-off")

    def test_the_adjustment_does_not_depend_on_the_test_functions(self):
        def positions(adjust, testFunctions):
            return np.array([n.coordinates for n in self._pair(adjust, testFunctions).nonMortarNodes])

        unadjusted = positions(None, "standard")
        standard = positions(0.0, "standard")
        self.assertGreater(float(np.max(np.abs(standard - unadjusted))), 1e-9, "no node moved -- test is vacuous")
        np.testing.assert_array_equal(positions(0.0, "dual"), standard)


class TestWeightedAdjustmentOfAnOpenGap(unittest.TestCase):
    """The open gap of TestStandardBasisWeighting -- touching on one half, rising away on the other, nowhere
    negative -- which the dual basis weights into a penetration at a node. adjust=0 moves the overclosed nodes
    only; under testFunctions=dual it moved that node by the dual overshoot (in the anchor-channel model by up to
    0.8 mm, beside gaps of 0.2-0.4 mm), so it measures the opening with the standard basis."""

    def test_no_node_of_an_open_gap_is_moved(self):
        for testFunctions in ("dual", "standard"):
            with self.subTest(testFunctions):
                s = _Surfaces()
                slave = [s.facet(_flatFacet(0.0, 1.0, 0.0, 1.0, 0.0), "slave")]
                master = [
                    s.facet(_flatFacet(0.0, 0.5, 0.0, 1.0, 0.0), "master", flip=True),
                    s.facet(
                        _flatFacet(0.5, 1.0, 0.0, 1.0, lambda x: 0.4 * (2.0 * (x - 0.5)) ** 2), "master", flip=True
                    ),
                ]
                before = np.array([n.coordinates for n in slave[0].nodes])
                constraint = s.constraint(
                    slave, master, penaltyStiffness=1.0e5, testFunctions=testFunctions, adjust=0.0
                )
                if testFunctions == "dual":
                    self.assertLess(
                        np.min(_weightedOpenings(constraint, "dual")), -1e-3, "no dual penetration -- test is vacuous"
                    )
                np.testing.assert_array_equal(np.array([n.coordinates for n in slave[0].nodes]), before)


class TestSparsityPatternUnderIncompleteGeometry(unittest.TestCase):
    """Under geometryUpdate=incomplete the tangent is assembled over the pattern of the converged state as well. An
    iterate whose coupling reaches beyond it has its residual assembled in full and its tangent without the entries
    the pattern lacks -- the residual is that of the dense block."""

    def _constraint(self):
        s = _Surfaces()
        slave = [
            s.facet(_flatFacet(x, x + 0.25, y, y + 0.25, 0.0), "slave")
            for x in np.arange(0, 1, 0.25)
            for y in (0, 0.25)
        ]
        master = [
            s.facet(_flatFacet(x, x + 0.2, y, y + 0.25, -0.01), "master", flip=True)
            for x in np.arange(-1.0, 2.0, 0.2)
            for y in (0, 0.25)
        ]
        constraint = s.constraint(slave, master, penaltyStiffness=1.0e3, geometryUpdate="incomplete")
        return s.model, constraint

    def _slid(self, constraint, amount):
        U = np.zeros(constraint.nDof)
        for i in range(constraint.nNonMortarNodes, len(constraint.nodes)):
            U[constraint.sizeField * i] = amount
        return U

    def test_the_pattern_applies_and_an_iterate_beyond_it_keeps_its_residual(self):
        from unittest import mock

        from edelweissfe.numerics.systemmatrixcontributor import countEntriesOfBlock

        model, constraint = self._constraint()
        n = constraint.nDof
        with mock.patch.object(constraint, "_localStateFromModel", return_value=np.zeros(n)):
            constraint.updateConnectivity(model)
        self.assertIsNotNone(constraint._patternKeys)
        self.assertLess(countEntriesOfBlock(constraint), n * n)

        # A small slide of the mortar side: within the reserve, nothing left out.
        U = self._slid(constraint, 0.01)
        K = constraint.shapeBlock(np.zeros(countEntriesOfBlock(constraint)))
        constraint.computeKernels(U, U, np.zeros(n), K, _timeStep())
        self.assertGreater(int(np.sum(constraint.activeSet)), 0, "no node in contact -- test is vacuous")
        self.assertEqual(K.droppedEntries, 0)

        # A slide over several facets within the same increment: beyond the reserve.
        U = self._slid(constraint, 0.7)
        K = constraint.shapeBlock(np.zeros(countEntriesOfBlock(constraint)))
        P = np.zeros(n)
        constraint.computeKernels(U, U, P, K, _timeStep())
        self.assertGreater(K.droppedEntries, 0, "nothing beyond the pattern -- test is vacuous")
        _, reference = self._constraint()
        P_dense = np.zeros(n)
        reference.computeKernels(U, U, P_dense, np.zeros((n, n)), _timeStep())
        np.testing.assert_allclose(P, P_dense, rtol=1e-12, atol=1e-12)


class TestPatternOfManySharedSets(unittest.TestCase):
    """A fine non-mortar surface on a coarse mortar facet: hundreds of non-mortar nodes couple the same mortar nodes,
    so a pair of mortar nodes lies in hundreds of the nodes' sets. The pattern still holds that pair (it was dropped
    when the number of shared sets wrapped to zero at 256)."""

    def test_a_pair_shared_by_256_sets_stays_in_the_pattern(self):
        from types import SimpleNamespace

        from edelweissfe.constraints.mortarcontact import Constraint

        # 256 sets share the pair: an 8-bit count wraps to exactly zero
        nSlave, nNodes = 256, 258
        patternNodes = [np.array([I, 256, 257]) for I in range(nSlave)]  # noqa: E741
        owner = SimpleNamespace(
            _nodes=[None] * nNodes, sizeField=3, model=SimpleNamespace(domainSize=3), nDof=3 * nNodes
        )
        keys = Constraint._entriesOfPattern(owner, patternNodes)
        for a, b in ((256, 257), (257, 256), (256, 256)):
            for i in range(3):
                for j in range(3):
                    self.assertIn((3 * a + i) * owner.nDof + 3 * b + j, keys)


if __name__ == "__main__":
    unittest.main()
