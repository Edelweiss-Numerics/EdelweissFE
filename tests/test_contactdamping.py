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
"""Unit tests of the viscous contact damping of :mod:`edelweissfe.constraints.base.contactdamping`:
the critical damping of LS-DYNA Eq. 30.47 and its Abaqus limit, and the damping force of the
node-to-surface and the integrated constraint -- linear in the velocity, dissipative, the explicit
default, and refused under implicit integration."""

import unittest
from types import SimpleNamespace

import numpy as np
from _hexa20cube import twoBlockModel  # noqa: E402  (tests/ is on sys.path)

from edelweissfe.constraints.base.contactdamping import (
    DEFAULT_CONTACT_DAMPING,
    criticalDampingCoefficient,
)
from edelweissfe.constraints.base.surfacecontactpenaltyschema import (
    contactPointsOnFacets,
)
from edelweissfe.constraints.nodetodeformablesurfacepenalty import (
    Constraint as NodeToSurfaceContact,
)
from edelweissfe.constraints.nodetodeformablesurfacepenalty import (
    NodeToDeformableSurfacePenaltySchema,
)
from edelweissfe.constraints.surfacetodeformablesurfacepenalty import (
    Constraint as IntegratedContact,
)
from edelweissfe.constraints.surfacetodeformablesurfacepenalty import (
    SurfaceToDeformableSurfacePenaltySchema,
)
from edelweissfe.journal.journal import Journal
from edelweissfe.numerics.systemmatrixcontributor import countEntriesOfBlock

TIME_STEP = SimpleNamespace(timeIncrement=1e-3)


class TestCriticalDamping(unittest.TestCase):
    def test_a_heavy_master_gives_the_abaqus_form(self):
        k, m = 7.0, 3.0
        np.testing.assert_allclose(criticalDampingCoefficient(k, m, 1e12 * m), np.sqrt(4.0 * m * k), rtol=1e-9)

    def test_two_masses_follow_lsdyna(self):
        k, mT, mR = 5.0, 2.0, 3.0
        expected = 2.0 * min(mT, mR) * np.sqrt(k * (mT + mR) / (mT * mR))
        np.testing.assert_allclose(criticalDampingCoefficient(k, mT, mR), expected, rtol=1e-14)
        np.testing.assert_allclose(criticalDampingCoefficient(k, mR, mT), expected, rtol=1e-14)

    def test_no_stiffness_or_no_mass_gives_no_damping(self):
        np.testing.assert_array_equal(
            criticalDampingCoefficient([0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]), 0.0
        )


class _DampingChecks:
    """Shared checks; a subclass provides :meth:`_constraint`."""

    MASS = 2.5
    #: The dimension of the two-block model, see :func:`twoBlockModel`.
    DIMENSION = 3

    def setUp(self):
        self.journal = Journal()

    def _forces(self, constraint, U, dU, explicit=True):
        """The forces on the nodes, the negative of the constraint's residual contribution."""

        P = np.zeros(constraint.nDof)
        if explicit:
            constraint.computeKernels(U, dU, P, None, TIME_STEP)
        else:
            flat = np.zeros(countEntriesOfBlock(constraint))
            constraint.computeKernels(U, dU, P, constraint.shapeBlock(flat), TIME_STEP)
        return -P

    def _withMasses(self, constraint):
        constraint.setLumpedMassForExplicitDynamics(np.full(constraint.nDof, self.MASS))
        return constraint

    def _dampingForce(self, constraint, dU):
        U = np.zeros(constraint.nDof)
        return self._forces(constraint, U, dU) - self._forces(constraint, U, np.zeros_like(dU))

    def test_the_damping_is_linear_in_the_velocity_and_dissipative(self):
        constraint = self._withMasses(self._constraint(contactDamping=0.2))
        rng = np.random.default_rng(7)
        dU1, dU2 = 1e-6 * rng.standard_normal((2, constraint.nDof))
        f1, f2 = self._dampingForce(constraint, dU1), self._dampingForce(constraint, dU2)
        self.assertGreater(np.abs(f1).max(), 0.0, "no damping force -- test is vacuous")
        np.testing.assert_allclose(self._dampingForce(constraint, dU1 + 2.0 * dU2), f1 + 2.0 * f2, atol=1e-12)
        # PExt is the force on the nodes: it does negative work on their velocity.
        self.assertLess(float(f1 @ dU1), 0.0)

    def test_the_damping_scales_with_its_ratio_and_defaults_to_abaqus(self):
        dU = 1e-6 * np.random.default_rng(8).standard_normal(self._constraint().nDof)
        reference = self._dampingForce(self._withMasses(self._constraint(contactDamping=1.0)), dU)
        default = self._dampingForce(self._withMasses(self._constraint()), dU)
        np.testing.assert_allclose(default, DEFAULT_CONTACT_DAMPING * reference, rtol=1e-10, atol=1e-14)
        off = self._dampingForce(self._withMasses(self._constraint(contactDamping=0.0)), dU)
        np.testing.assert_array_equal(off, 0.0)

    def test_without_masses_there_is_no_damping(self):
        constraint = self._constraint(contactDamping=0.2)
        dU = 1e-6 * np.random.default_rng(9).standard_normal(constraint.nDof)
        np.testing.assert_array_equal(self._dampingForce(constraint, dU), 0.0)

    def test_the_implicit_solvers_refuse_it(self):
        constraint = self._withMasses(self._constraint(contactDamping=0.2))
        U = np.zeros(constraint.nDof)
        with self.assertRaises(ValueError):
            self._forces(constraint, U, U, explicit=False)
        # Not given, it is simply absent under implicit integration.
        self._forces(self._withMasses(self._constraint()), U, U, explicit=False)


class TestNodeToSurfaceDamping(_DampingChecks, unittest.TestCase):
    def _constraint(self, **options):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, penetration=0.05, dimension=self.DIMENSION)
        configuration = NodeToDeformableSurfacePenaltySchema(
            penalty=1.0e4, searchDistance=1.0, sliding="small", contactType="linear", **options
        )
        constraint = NodeToSurfaceContact(
            "theContact", model, slaveSurface, masterSurface, self.journal, configuration=configuration
        )
        constraint.updateConnectivity(model)
        return constraint

    def test_the_damping_force_of_a_slave_is_lsdyna_critical_damping(self):
        """With equal nodal masses m, a slave of tributary area A carries c = zeta 2 m sqrt(2 eps A / m)
        along its gap gradient."""

        zeta = 0.2
        constraint = self._withMasses(self._constraint(contactDamping=zeta))
        dU = 1e-6 * np.random.default_rng(10).standard_normal(constraint.nDof)
        force = self._dampingForce(constraint, dU)

        expected = np.zeros_like(force)
        offset = 0
        for s in range(constraint.nSlaves):
            pStart = offset
            offset += constraint.nDim
            if constraint._assignedFacetIdx[s] is None:
                continue
            m = len(constraint.facetElements[constraint._assignedFacetIdx[s]].nodes) * constraint.nDim
            idcs = np.arange(pStart, offset + m)
            offset += m
            w = np.kron(np.concatenate(([1.0], -constraint._frozenWeights[s])), constraint._frozenNormals[s])
            k = constraint.penalty * constraint.tributaryAreas[s]
            c = zeta * 2.0 * self.MASS * np.sqrt(2.0 * k / self.MASS)
            expected[idcs] = -c * (w @ dU[idcs] / TIME_STEP.timeIncrement) * w
        self.assertGreater(np.abs(expected).max(), 0.0, "no slave in contact -- test is vacuous")
        np.testing.assert_allclose(force, expected, rtol=1e-10, atol=1e-14 * np.abs(expected).max())


class TestIntegratedSurfaceDamping(_DampingChecks, unittest.TestCase):
    def _constraint(self, **options):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, 0.05, dimension=self.DIMENSION)
        configuration = SurfaceToDeformableSurfacePenaltySchema(
            penalty=1.0e4, searchDistance=1.0, contactType="linear", **options
        )
        contactPoints = contactPointsOnFacets(
            configuration.contactPoints,
            slaveSurface,
            configuration.nQuadraturePoints,
            model,
            "theContact",
            configuration.integration,
            configuration.gaussPointsPerDirection,
        )
        constraint = IntegratedContact(
            "theContact", model, contactPoints, masterSurface, self.journal, configuration=configuration
        )
        constraint.updateConnectivity(model)
        return constraint


class TestNodeToSurfaceDamping2D(TestNodeToSurfaceDamping):
    """The same checks on two CPE8 squares (Line2 facets)."""

    DIMENSION = 2


class TestIntegratedSurfaceDamping2D(TestIntegratedSurfaceDamping):
    """The same checks on two CPE8 squares (Line2 facets on line3 parent edges)."""

    DIMENSION = 2


if __name__ == "__main__":
    unittest.main()
