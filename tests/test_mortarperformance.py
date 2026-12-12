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
"""
The speed-ups of the mortar contact change nothing in what it computes: the segmentation in parallel
gives the coupling of the serial loop, bitwise, and a cutback re-attempt takes over the geometry of the
converged state it starts from.
"""

import os
import unittest
from unittest import mock

import numpy as np

import edelweissfe.utils.inputfileparser  # noqa: F401 bootstrap input language
from edelweissfe.constraints.mortarcontact import Constraint as MortarContact
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.points.node import Node
from edelweissfe.sets.elementset import ElementSet


def _curvedSurfaces(elType: str, nSlave=(5, 4), nMaster=(4, 3)) -> FEModel:
    """Two non-matching facet grids on the same cylindrical patch (radius 2, 70 degrees, height 1.3): every
    slave facet overlaps several master facets, quadratic edges are curved in the surface, and the master grid
    is twisted a little, so that the clip polygons are irregular."""
    from edelweissfe.config.elementlibrary import getElementClass
    from edelweissfe.variables.fieldvariable import FieldVariable

    model = FEModel(3)
    elementClass = getElementClass(elType, "edelweiss")
    quadratic = elType == "CONQUAD8"

    def grid(nPhi, nZ, firstLabel, twist, radius, bulge=0.0):
        pool = {}

        def node(phi, z, bulge=0.0):
            key = (round(phi, 12), round(z, 12))
            if key not in pool:
                phi = phi + twist * z + bulge
                x = np.array([radius * np.cos(phi), radius * np.sin(phi), z])
                n = Node(10000 + len(model.nodes), x)
                n.fields["displacement"] = FieldVariable(n, "displacement")
                model.nodes[n.label] = n
                pool[key] = n
            return pool[key]

        phis, zs = np.linspace(0.0, 1.2, nPhi + 1), np.linspace(0.0, 1.3, nZ + 1)
        facets = []
        for i in range(nPhi):
            for j in range(nZ):
                p0, p1, z0, z1 = phis[i], phis[i + 1], zs[j], zs[j + 1]
                corners = [(p0, z0), (p1, z0), (p1, z1), (p0, z1)]
                bulges = [0.0] * 4
                if quadratic:
                    pm, zm = 0.5 * (p0 + p1), 0.5 * (z0 + z1)
                    corners += [(pm, z0), (p1, zm), (pm, z1), (p0, zm)]
                    # The mid-side nodes of the edges along z moved off the chord, in the surface: curved edges.
                    bulges += [0.0, bulge, 0.0, bulge]
                label = firstLabel + len(facets)
                element = elementClass(elType, label)
                element.setNodes([node(*c, b) for c, b in zip(corners, bulges)])
                model.elements[label] = element
                facets.append(element)
        return facets

    slave = grid(*nSlave, 1, 0.0, 2.0)
    # The mortar side faces the slave side: its facets are numbered the other way round.
    master = grid(*nMaster, 1000, 0.05, 2.0 + 1e-3, 0.06)
    for el in master:
        nodes = list(el.nodes)
        order = [0, 3, 2, 1] + ([7, 6, 5, 4] if quadratic else [])
        el.setNodes([nodes[k] for k in order])
    model.elementSets["nonMortar_facets"] = ElementSet("nonMortar_facets", slave)
    model.elementSets["mortar_facets"] = ElementSet("mortar_facets", master)
    return model


def _coupling(model, threads: int, testFunctions: str = "dual"):
    # the standard basis needs the penalty branch, the multipliers take the dual basis only
    options = dict(cn=1000.0) if testFunctions == "dual" else dict(formulation="penalty", testFunctions=testFunctions)
    with (
        mock.patch.dict(os.environ, {"OMP_NUM_THREADS": str(threads)}),
        mock.patch("edelweissfe.numerics.parallelizationutilities.isFreeThreadingSupported", return_value=True),
    ):
        constraint = MortarContact(
            "contact",
            model,
            Journal(verbose=False),
            nonMortarSurface="nonMortar_facets",
            mortarSurface="mortar_facets",
            **options,
        )
        constraint.computeMortarCouplingMatrices()
        return constraint.lastCoupling


def _assertSameSparse(test, a, b):
    a, b = a.tocsr(), b.tocsr()
    test.assertEqual(a.shape, b.shape)
    np.testing.assert_array_equal(a.indptr, b.indptr)
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_array_equal(a.data, b.data)


class TestParallelSegmentation(unittest.TestCase):
    """The slave elements are segmented on the thread pool (see
    :func:`~edelweissfe.utils.mortarcoupling.computeMortarCoupling`); the coupling must be the one of the
    serial loop, bit for bit, whatever the number of threads."""

    TEST_FUNCTIONS = "dual"

    def check(self, elType):
        model = _curvedSurfaces(elType)
        serial = _coupling(model, 1, self.TEST_FUNCTIONS)
        self.assertGreater(serial.D.nnz, 0)
        for threads in (2, 3, 8):
            with self.subTest(threads=threads):
                parallel = _coupling(model, threads, self.TEST_FUNCTIONS)
                _assertSameSparse(self, serial.D, parallel.D)
                _assertSameSparse(self, serial.M, parallel.M)
                for k in range(3):
                    _assertSameSparse(self, serial.Dn[k], parallel.Dn[k])
                    _assertSameSparse(self, serial.Mn[k], parallel.Mn[k])
                np.testing.assert_array_equal(serial.kappa, parallel.kappa)
                for name in (
                    "projectionFailures",
                    "firstProjectionFailure",
                    "nonConvex",
                    "slivers",
                    "reattributedGaussPoints",
                    "droppedGaussPoints",
                ):
                    self.assertEqual(getattr(serial, name), getattr(parallel, name), name)

    def test_quad4(self):
        self.check("CONQUAD4")

    def test_quad8(self):
        coupling = _coupling(_curvedSurfaces("CONQUAD8"), 1, self.TEST_FUNCTIONS)
        # The fixture reaches the reattribution across curved edges, which the merge must keep in order.
        self.assertGreater(coupling.reattributedGaussPoints, 0)
        self.check("CONQUAD8")


class TestCutbackKeepsTheGeometry(unittest.TestCase):
    """A cutback re-attempt starts from the converged state the failed attempt started from; the geometry built
    there is taken over instead of segmenting again (see
    :meth:`~edelweissfe.constraints.mortarcontact.Constraint._buildGeometry`), and the re-attempt assembles
    what it assembles after a new build, up to the round-off in which the solver hands the converged state."""

    TEST_FUNCTIONS = "dual"

    @staticmethod
    def _timeStep(number, dt, end):
        from edelweissfe.timesteppers.timestep import TimeStep

        return TimeStep(
            number=number, stepProgressIncrement=dt, stepProgress=end, timeIncrement=dt, stepTime=end, totalTime=end
        )

    def _run(self, elType, geometryUpdate, keep):
        """Increment 1, an attempt of increment 2 that is cut back, and the re-attempt; returns what the
        re-attempt assembles and how often the surfaces were segmented in it."""
        import edelweissfe.constraints.mortarcontact as mortarcontact

        model = _curvedSurfaces(elType, (4, 3), (3, 2))
        constraint = MortarContact(
            "contact",
            model,
            Journal(verbose=False),
            nonMortarSurface="nonMortar_facets",
            mortarSurface="mortar_facets",
            formulation="penalty",
            penaltyStiffness=1.0e3,
            mu=0.3,
            geometryUpdate=geometryUpdate,
            testFunctions=self.TEST_FUNCTIONS,
        )
        nDof, sf = constraint.nDof, constraint.sizeField
        rng = np.random.default_rng(7)
        # The mortar side pressed into the slave side and slid along it, with some noise.
        slide = np.zeros(nDof)
        for i in range(constraint.nNonMortarNodes, len(constraint.nodes)):
            x = constraint.nodes[i].coordinates
            slide[sf * i : sf * i + 3] = -2e-3 * np.array([x[0], x[1], 0.0]) / np.hypot(x[0], x[1])
            slide[sf * i + 2] += 0.02
        slide += 1e-4 * rng.standard_normal(nDof)

        def assemble(U, dU, timeStep):
            P, K = np.zeros(nDof), np.zeros((nDof, nDof))
            constraint.computeKernels(U, dU, P, K, timeStep)
            return P, K

        def tick(convergedState):
            # The solver ticks at the start of every increment attempt, with the converged state in the model.
            with mock.patch.object(constraint, "_localStateFromModel", return_value=convergedState.copy()):
                constraint.updateConnectivity(model)

        U1 = slide
        tick(np.zeros(nDof))
        for _ in range(2):
            assemble(U1, U1, self._timeStep(1, 1.0, 1.0))
        constraint.acceptLastState()

        # Increment 2, not converged: cut back.
        tick(U1)
        for k in range(3):
            assemble(U1 + (1.0 + 0.1 * k) * slide, (1.0 + 0.1 * k) * slide, self._timeStep(2, 1.0, 2.0))

        # The re-attempt, half the size, from the same converged state U1.
        tick(U1)
        if not keep:
            constraint._lastConvergedBuild = None
        with mock.patch.object(
            mortarcontact, "computeMortarCoupling", wraps=mortarcontact.computeMortarCoupling
        ) as segmentation:
            results = [assemble(U1 + 0.5 * slide, 0.5 * slide, self._timeStep(2, 0.5, 1.5))]
            results.append(assemble(U1 + 0.6 * slide, 0.6 * slide, self._timeStep(2, 0.5, 1.5)))
        self.assertGreater(int(np.sum(constraint.activeSet)), 0, "no node in contact -- test is vacuous")
        self.assertTrue(np.any(constraint._friction.tractionCurrent), "no friction -- test is vacuous")
        return results, segmentation.call_count

    def check(self, elType, geometryUpdate, segmentationsWhenKept):
        kept, nKept = self._run(elType, geometryUpdate, keep=True)
        rebuilt, nRebuilt = self._run(elType, geometryUpdate, keep=False)
        self.assertEqual(nKept, segmentationsWhenKept)
        self.assertEqual(nRebuilt, segmentationsWhenKept + 1)
        # The solver hands the converged state as U_n + dU - dU, so the build taken over and the one made anew are
        # at states that differ by the round-off of the two increments, and so are the forces.
        for (P0, K0), (P1, K1) in zip(kept, rebuilt):
            np.testing.assert_allclose(P0, P1, rtol=0.0, atol=1e-10 * np.max(np.abs(P1)))
            np.testing.assert_allclose(K0, K1, rtol=0.0, atol=1e-10 * np.max(np.abs(K1)))

    def test_frozen_quad4(self):
        self.check("CONQUAD4", "frozen", 0)

    def test_frozen_quad8(self):
        self.check("CONQUAD8", "frozen", 0)

    def test_incomplete_quad8(self):
        # Under incomplete the geometry is built again at every iterate; only the build at the converged state
        # is taken over.
        self.check("CONQUAD8", "incomplete", 2)


class TestSparsityPattern(unittest.TestCase):
    """Under an implicit solver the penalty tangent is assembled over a sparsity pattern, the nodes each non-mortar
    node may couple (see :meth:`~edelweissfe.constraints.mortarcontact.Constraint.localEntriesOfBlock`): the
    entries are those of the dense block, and the pattern widens when the surfaces slide out of its reserve."""

    TEST_FUNCTIONS = "dual"

    @staticmethod
    def _timeStep(number):
        from edelweissfe.timesteppers.timestep import TimeStep

        return TimeStep(
            number=number,
            stepProgressIncrement=1.0,
            stepProgress=1.0,
            timeIncrement=1.0,
            stepTime=1.0,
            totalTime=number,
        )

    def _setup(self, elType, mu):
        model = _curvedSurfaces(elType, (5, 4), (4, 3))
        constraint = MortarContact(
            "contact",
            model,
            Journal(verbose=False),
            nonMortarSurface="nonMortar_facets",
            mortarSurface="mortar_facets",
            formulation="penalty",
            penaltyStiffness=1.0e3,
            mu=mu,
            testFunctions=self.TEST_FUNCTIONS,
        )
        return model, constraint

    def _slide(self, constraint, along, amount):
        """The mortar side pressed into the non-mortar side and slid along z by ``along``, with some noise."""
        nDof, sf = constraint.nDof, constraint.sizeField
        U = 1e-4 * np.random.default_rng(5).standard_normal(nDof)
        for i in range(constraint.nNonMortarNodes, len(constraint.nodes)):
            x = constraint.nodes[i].coordinates
            U[sf * i : sf * i + 3] += -amount * np.array([x[0], x[1], 0.0]) / np.hypot(x[0], x[1])
            U[sf * i + 2] += along
        return U

    @staticmethod
    def _tick(model, constraint, state):
        with mock.patch.object(constraint, "_localStateFromModel", return_value=state.copy()):
            return constraint.updateConnectivity(model)

    @staticmethod
    def _denseFromSubBlocksOf(constraint, values, entries):
        rows, columns = entries
        K = np.zeros((constraint.nDof, constraint.nDof))
        np.add.at(K, (rows, columns), values)
        return K

    @staticmethod
    def _denseFromSubBlocks(constraint, values):
        from edelweissfe.numerics.systemmatrixcontributor import (  # noqa: F401
            countEntriesOfBlock,
        )

        rows, columns = constraint.localEntriesOfBlock()
        K = np.zeros((constraint.nDof, constraint.nDof))
        np.add.at(K, (rows, columns), values)
        return K

    def check(self, elType, mu):
        from edelweissfe.numerics.systemmatrixcontributor import countEntriesOfBlock

        model, constraint = self._setup(elType, mu)
        nDof = constraint.nDof
        U0 = np.zeros(nDof)
        # The pattern is made at the first tick already, before any tangent: the first system matrix takes it from
        # the outset, so there is nothing to report.
        self.assertFalse(self._tick(model, constraint, U0), "the first pattern precedes the first system matrix")
        self.assertIsNotNone(constraint._patternKeys, "the pattern is made at the first tick")

        # Increment 1 over the pattern of the initial state.
        U1 = self._slide(constraint, 0.0, 2e-3)
        first = np.zeros(countEntriesOfBlock(constraint))
        self.assertLess(len(first), nDof * nDof)
        firstKeys = constraint.localEntriesOfBlock()
        P_first = np.zeros(nDof)
        constraint.computeKernels(U1, U1, P_first, constraint.shapeBlock(first), self._timeStep(1))
        constraint.acceptLastState()

        # Increment 2: the pattern is checked at its start, against the converged state U1; within its reserve.
        self.assertFalse(self._tick(model, constraint, U1))
        self.assertFalse(self._tick(model, constraint, U1), "reported once")
        sparse = np.zeros(countEntriesOfBlock(constraint))
        self.assertLessEqual(len(sparse), nDof * nDof)
        U2 = U1 + self._slide(constraint, 0.01, 1e-3)
        P_sparse = np.zeros(nDof)
        with mock.patch.object(constraint, "computeNormals", wraps=constraint.computeNormals) as built:
            constraint.computeKernels(U2, U2 - U1, P_sparse, constraint.shapeBlock(sparse), self._timeStep(2))
            self.assertEqual(built.call_count, 0, "the build of the tick is taken over")
        self.assertGreater(int(np.sum(constraint.activeSet)), 0, "no node in contact -- test is vacuous")

        # The same increments with the dense block: the same ticks, the tangent written into a dense array.
        referenceModel, reference = self._setup(elType, mu)
        self._tick(referenceModel, reference, U0)
        K_first = np.zeros((nDof, nDof))
        P_firstDense = np.zeros(nDof)
        reference.computeKernels(U1, U1, P_firstDense, K_first, self._timeStep(1))
        np.testing.assert_array_equal(P_first, P_firstDense)
        np.testing.assert_array_equal(self._denseFromSubBlocksOf(constraint, first, firstKeys), K_first)
        reference.acceptLastState()
        self._tick(referenceModel, reference, U1)
        K_dense = np.zeros((nDof, nDof))
        P_dense = np.zeros(nDof)
        reference.computeKernels(U2, U2 - U1, P_dense, K_dense, self._timeStep(2))

        # Every entry sums the contributions of the nodes in their order, as the dense block does: bit for bit.
        np.testing.assert_array_equal(P_sparse, P_dense)
        np.testing.assert_array_equal(self._denseFromSubBlocks(constraint, sparse), K_dense)
        # The pattern leaves out entries the tangent has: none.
        rows, columns = constraint.localEntriesOfBlock()
        outside = np.ones((nDof, nDof), dtype=bool)
        outside[rows, columns] = False
        self.assertFalse(np.any(K_dense[outside]))
        constraint.acceptLastState()

        # A slide within the reserve keeps the pattern; one over several facets widens it.
        self.assertFalse(self._tick(model, constraint, U2))
        constraint.acceptLastState()
        U3 = self._slide(constraint, 1.0, 2e-3)
        self.assertTrue(self._tick(model, constraint, U3))
        sparse = np.zeros(countEntriesOfBlock(constraint))
        # The increment from the converged state U3 the pattern was widened for.
        constraint.computeKernels(U3, np.zeros(nDof), np.zeros(nDof), constraint.shapeBlock(sparse), self._timeStep(3))
        self.assertGreater(int(np.sum(constraint.activeSet)), 0, "no node in contact -- test is vacuous")

    def test_quad4_frictionless(self):
        self.check("CONQUAD4", 0.0)

    def test_quad8_friction(self):
        self.check("CONQUAD8", 0.3)


class TestParallelSegmentationStandard(TestParallelSegmentation):
    """The same, weighted with the standard basis."""

    TEST_FUNCTIONS = "standard"


class TestCutbackKeepsTheGeometryStandard(TestCutbackKeepsTheGeometry):
    """The same, weighted with the standard basis."""

    TEST_FUNCTIONS = "standard"


class TestSparsityPatternStandard(TestSparsityPattern):
    """The same, weighted with the standard basis: D couples neighbouring non-mortar nodes, and the pattern holds
    those entries as well."""

    TEST_FUNCTIONS = "standard"


if __name__ == "__main__":
    unittest.main()
