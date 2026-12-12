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
"""Tests of the options of the integrated contact beyond the frictionless contact on flat facets
(:mod:`edelweissfe.constraints.surfacetodeformablesurfacepenalty`): the integration of the slave surface
(``integration``, whole-face surfaces, the sub-cell weights), the projection onto the curved parent faces
(``masterGeometry=parentFaces``), Coulomb friction (a law with a history and a full point tangent), the tabular law and
the clearance, the contact damping, and the refusals of combinations that make no sense."""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import test_surfacetodeformablesurfacepenalty as upstreamTests
from _hexa20cube import _SIDE  # noqa: E402  (tests/ is on sys.path)
from _hexa20cube import twoBlockModel as _twoBlockModel

import edelweissfe.utils.inputfileparser  # noqa: F401 bootstrap input language
from edelweissfe.constraints.base.constraintbase import ConstraintBase
from edelweissfe.constraints.base.contactpointsonslavesurface import (
    ContactPointsOnSlaveSurface,
)
from edelweissfe.constraints.base.penaltylaw import TabularPressureOverclosure
from edelweissfe.constraints.base.surfacecontactpenaltyschema import (
    contactPointsOnFacets,
)
from edelweissfe.constraints.surfacetodeformablesurfacepenalty import (
    Constraint as IntegratedContact,
)
from edelweissfe.constraints.surfacetodeformablesurfacepenalty import (
    SurfaceToDeformableSurfacePenaltySchema,
)
from edelweissfe.journal.journal import Journal
from edelweissfe.models.modelchange import ModelChange
from edelweissfe.models.modelchangeobserver import ModelChangeType
from edelweissfe.sections.plane import PlaneSectionSchema
from edelweissfe.sections.plane import Section as PlaneSection
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.contactfriction import SLIP, STICK
from edelweissfe.utils.facetcontactgeometry import facetNormalAndMeasure
from edelweissfe.utils.residualtangentcheck import (
    finiteDifferenceTangent,
    residualContributionAndTangent,
)


def twoBlockModel(journal, penetration, *args, dimension: int = 3, **kwargs) -> tuple:
    """:func:`_hexa20cube.twoBlockModel`, a plane model of unit thickness in 2D."""

    model, slaveSurface, masterSurface = _twoBlockModel(journal, penetration, *args, dimension=dimension, **kwargs)
    if dimension == 2:
        solids = [element for element in model.elements.values() if element.elType == "CPE8"]
        model.sections["unitThickness"] = PlaneSection(
            "unitThickness", model, {}, [ElementSet("all", solids)], configuration=PlaneSectionSchema(thickness=1.0)
        )
    return model, slaveSurface, masterSurface


def _constraint(journal, model, slaveSurface, masterSurface, **options) -> IntegratedContact:
    """The constraint with the given options, its contact points made as an input file makes them, paired."""

    configuration = SurfaceToDeformableSurfacePenaltySchema(
        penalty=options.pop("penalty", 1.0e4), searchDistance=options.pop("searchDistance", 1.0), **options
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
        "theContact", model, contactPoints, masterSurface, journal, configuration=configuration
    )
    constraint.updateConnectivity(model)
    return constraint


def _forces(constraint, U, dU=None) -> np.ndarray:
    """The forces on the nodes, the negative of the residual contribution."""

    P = np.zeros(constraint.nDof)
    constraint.computeKernels(U, np.zeros_like(U) if dU is None else dU, P, None, None)
    return -P


#: The variants of the surfaces and of their treatment: the dimension, the generator's discretization of both
#: surfaces, the integration of the slave surface, the master geometry.
VARIANTS = [
    (dimension, facets, integration, geometry)
    for dimension in (3, 2)
    for facets in ("triangulated", "wholeFace")
    for integration in ("triangles", "wholeFace")
    for geometry in ("facets", "parentFaces")
]


class TestSurfacesIntegrationsAndMasterGeometries(unittest.TestCase):
    """Every combination of the surfaces given as facets or whole faces, integrated over triangles or whole faces,
    projected onto the facets or onto the curved parent faces, in 3D and in 2D: the points, the transmitted force of a
    uniform overlap, the tangent and the bound of the stiffness."""

    def test_the_points_the_force_the_tangent_and_the_bound(self):
        journal = Journal()
        penetration, penalty = 0.05, 1.0e4
        for dimension, facets, integration, geometry in VARIANTS:
            with self.subTest(dimension=dimension, facets=facets, integration=integration, geometry=geometry):
                model, slaveSurface, masterSurface = twoBlockModel(
                    journal, penetration, facets=facets, dimension=dimension
                )
                constraint = _constraint(
                    journal,
                    model,
                    slaveSurface,
                    masterSurface,
                    penalty=penalty,
                    integration=integration,
                    masterGeometry=geometry,
                )
                # one face of the hexa20 (6 facets) or the quad8 (2 facets); 3 points per facet or per direction
                nPoints = (6 if dimension == 3 else 2) * 3 if integration == "triangles" else 3 ** (dimension - 1)
                self.assertEqual(constraint.nPoints, nPoints)
                if geometry == "parentFaces":
                    self.assertEqual(len(constraint.facetElements), len(masterSurface))

                _forces(constraint, np.zeros(constraint.nDof))
                area = _SIDE ** (dimension - 1)
                self.assertAlmostEqual(constraint.totalNormalForce / (-penalty * penetration * area), 1.0, places=12)

                U = 1e-3 * np.random.default_rng(0).standard_normal(constraint.nDof)
                K = residualContributionAndTangent(constraint, U, np.zeros_like(U))[1]
                dP_dU = finiteDifferenceTangent(constraint, U, np.zeros_like(U), h=1e-8)
                np.testing.assert_allclose(K, dP_dU, atol=1e-5 * np.abs(K).max())
                upstreamTests.assertTheBoundIsTheOneOfTheTangent(constraint, U)

    def test_whole_faces_take_the_gauss_points_per_direction(self):
        journal = Journal()
        for dimension in (3, 2):
            for n in (1, 2, 4):
                model, slaveSurface, masterSurface = twoBlockModel(
                    journal, 0.05, facets="wholeFace", dimension=dimension
                )
                constraint = _constraint(
                    journal, model, slaveSurface, masterSurface, integration="wholeFace", gaussPointsPerDirection=n
                )
                self.assertEqual(constraint.nPoints, n ** (dimension - 1))
                _forces(constraint, np.zeros(constraint.nDof))
                self.assertAlmostEqual(constraint.totalNormalForce, -1.0e4 * 0.05 * _SIDE ** (dimension - 1))

    def test_a_surface_mixing_whole_faces_and_facets_is_refused(self):
        journal = Journal()
        model, slaveSurface, masterSurface = twoBlockModel(journal, 0.05, facets="wholeFace")
        _, facetSlave, _ = twoBlockModel(journal, 0.05)
        mixed = ElementSet("mixed", list(slaveSurface) + list(facetSlave))
        with self.assertRaisesRegex(ValueError, "mixes whole element faces and facets"):
            _constraint(journal, model, mixed, masterSurface)

    def test_unknown_integration_and_master_geometry_are_refused(self):
        journal = Journal()
        model, slaveSurface, masterSurface = twoBlockModel(journal, 0.05)
        with self.assertRaisesRegex(ValueError, "unknown integration"):
            _constraint(journal, model, slaveSurface, masterSurface, integration="nodes")
        with self.assertRaisesRegex(ValueError, "masterGeometry"):
            _constraint(journal, model, slaveSurface, masterSurface, masterGeometry="smooth")


class TestTheIntegrationAgainstARigidBody(unittest.TestCase):
    """The contact with a discrete rigid body takes the same integration options of its slave surface."""

    def test_a_uniform_overlap_transmits_the_same_force_whichever_the_integration(self):
        import test_surfacetodiscreterigidbodypenalty as rigidTests

        from edelweissfe.constraints.surfacetodiscreterigidbodypenalty import (
            Constraint as RigidSurfaceContact,
        )
        from edelweissfe.constraints.surfacetodiscreterigidbodypenalty import (
            SurfaceToDiscreteRigidBodyPenaltySchema,
        )

        rigid = rigidTests.TestSurfaceToDiscreteRigidBodyContact()
        rigid.setUp()
        self.addCleanup(rigid.tearDown)
        resultants = []
        for integration in ("triangles", "wholeFace"):
            with self.subTest(integration=integration):
                model, slaveSurface, rigidBody = rigid._blockOnRigidSupport(penetration=0.05)
                configuration = SurfaceToDiscreteRigidBodyPenaltySchema(
                    penalty=1.0e4, searchDistance=1.0, integration=integration
                )
                contactPoints = contactPointsOnFacets(
                    "quadraturePoints", slaveSurface, 3, model, "theContact", integration, 3
                )
                constraint = RigidSurfaceContact(
                    "theContact", model, contactPoints, rigidBody, rigid.journal, configuration=configuration
                )
                constraint.updateConnectivity(model)
                self.assertEqual(constraint.nPoints, 18 if integration == "triangles" else 9)
                resultants.append(_forces(constraint, np.zeros(constraint.nDof)).reshape((-1, 3))[:-2].sum(axis=0))
        np.testing.assert_allclose(resultants[1], resultants[0], rtol=1e-12, atol=1e-12 * np.abs(resultants[0]).max())
        self.assertGreater(np.abs(resultants[0]).max(), 0.0)


class TestSlaveSurfaceQuadrature(unittest.TestCase):
    """The consistent nodal loads of a uniform pressure on a curved or distorted slave face, against an independent
    high-order integration: the points of a facet are weighted with the parent face's own surface Jacobian, as sub-cells
    of the face, so the rule integrates the curved or distorted face, not its flat facets."""

    def _loadErrors(self, mapping) -> dict:
        from test_parentfacegeometry import _referenceIntegrals

        errors = {}
        for name, facets, integration, nPoints in (
            ("triangulated 3", "triangulated", "triangles", 3),
            ("triangulated 6", "triangulated", "triangles", 6),
            ("triangles from whole faces", "wholeFace", "triangles", 3),
            ("wholeFace", "wholeFace", "wholeFace", 3),
            ("wholeFace from facets", "triangulated", "wholeFace", 3),
        ):
            model, slaveSurface, _ = twoBlockModel(Journal(), 0.0, mapping=mapping, facets=facets)
            slave = ContactPointsOnSlaveSurface(slaveSurface, nPoints, model, "c", integration, 3)
            p = 1.0
            loads = dict(zip(slave.surfaceNodes, slave.nodalNormalForces(-p * slave.areas)))
            nodes = slave.parentNodes[0]
            reference = _referenceIntegrals("quad8", np.array([n.coordinates for n in nodes]))
            errors[name] = np.abs(np.array([loads[n] for n in nodes]) - p * reference).max() / np.abs(reference).max()
        return errors

    def test_curved_face(self):
        """Measured: 4.0e-3, 3.7e-5 and 4.7e-4."""

        errors = self._loadErrors(lambda x: np.array([x[0], x[1] + 0.3 * (x[0] - 1.0) ** 2, x[2]]))
        # The integration does not depend on how the surface was given.
        self.assertEqual(errors["triangles from whole faces"], errors["triangulated 3"])
        self.assertEqual(errors["wholeFace from facets"], errors["wholeFace"])
        self.assertLess(errors["triangulated 3"], 5e-3)
        self.assertLess(errors["triangulated 6"], 1e-4)
        self.assertLess(errors["wholeFace"], 1e-3)

    def test_distorted_flat_face(self):
        """A trapezoid with off-centre midside nodes: exact for the 6-point facet rule and the 3 x 3 Gauss rule, 1.3e-3
        for the 3-point facet rule (exact to degree 2 only); weighting the facets with their flat areas instead would
        give 7.2e-2."""

        def distorted(x):
            return np.array([x[0] + 0.2 * x[0] * (2.0 - x[0]), x[1], x[2] * (1.0 + 0.1 * x[0])])

        errors = self._loadErrors(distorted)
        self.assertLess(errors["triangulated 3"], 2e-3)
        self.assertLess(errors["triangulated 6"], 1e-9)
        self.assertLess(errors["wholeFace"], 1e-9)

    def test_subcell_weights_equal_the_flat_facet_areas_on_an_affine_face(self):
        model, slaveSurface, _ = twoBlockModel(Journal(), 0.0)
        slave = ContactPointsOnSlaveSurface(slaveSurface, 3, model, "c")
        for facet, weights in zip(slave.facets, slave.integrationWeights):
            _, area = facetNormalAndMeasure(np.array([n.coordinates for n in facet.nodes]))
            np.testing.assert_allclose(weights, area / 3.0, rtol=1e-13)


class TestTheCurvedMaster(unittest.TestCase):
    """``masterGeometry=parentFaces``: the closest point and the normal of the curved parent faces of the master."""

    #: The curvature of the parabolic cylinder y = c (x - 1)^2, which the quad8 map represents exactly.
    CURVATURE = 0.3

    def _curved(self, x):
        return np.array([x[0], x[1] + self.CURVATURE * (x[0] - 1.0) ** 2, x[2]])

    def _signedDistance(self, point) -> float:
        c = self.CURVATURE
        x = point[0]
        for _ in range(50):
            s = x - 1.0
            f = (x - point[0]) + (c * s * s - point[1]) * 2.0 * c * s
            df = 1.0 + 2.0 * c * (c * s * s - point[1]) + (2.0 * c * s) ** 2
            x -= f / df
        closest = np.array([x, c * (x - 1.0) ** 2, point[2]])
        # Penetration (negative) where the point lies above the master's lower face.
        return -np.linalg.norm(point - closest) if point[1] > closest[1] else np.linalg.norm(point - closest)

    def test_the_gap_is_the_signed_distance_from_the_curved_face(self):
        """On the curved faces the gap of each point is its signed distance from the curved surface, from facets and
        from whole faces; the flat facets of the default measure it to their chords instead."""

        journal = Journal()
        for facets in ("triangulated", "wholeFace"):
            model, slaveSurface, masterSurface = twoBlockModel(journal, 0.02, mapping=self._curved, facets=facets)
            exact = None
            for geometry in ("parentFaces", "facets"):
                constraint = _constraint(journal, model, slaveSurface, masterSurface, masterGeometry=geometry)
                _forces(constraint, np.zeros(constraint.nDof))
                if exact is None:
                    exact = np.array([self._signedDistance(x) for x in constraint.slave.currentPointCoordinates(model)])
                with self.subTest(facets=facets, geometry=geometry):
                    if geometry == "parentFaces":
                        np.testing.assert_allclose(constraint.getGaps(), exact, rtol=0.0, atol=1e-12)
                    else:
                        self.assertGreater(np.abs(constraint.getGaps() - exact).max(), 1e-4)

    def test_a_reprojection_leaves_the_gap_on_a_flat_master_unchanged(self):
        """Sliding the slave within one parent face moves the closest points, and across the seam of two parent faces
        carries points over to the next face; on a flat master the gap is unchanged either way."""

        journal = Journal()
        upstream = upstreamTests.TestIntegratedSurfaceContact()
        upstream.journal = journal
        for twoFaces, offset in ((False, np.array([0.31, 0.0, 0.17])), (True, np.array([0.37, 0.0, 0.0]))):
            with self.subTest(twoFaces=twoFaces):
                if twoFaces:
                    model, slaveSurface, masterSurface = upstream._twoElementMasterModel(penetration=0.01)
                else:
                    model, slaveSurface, masterSurface = twoBlockModel(journal, 0.01)
                field = upstream._addDisplacementField(model)
                constraint = _constraint(journal, model, slaveSurface, masterSurface, masterGeometry="parentFaces")
                shapeFunctionsBefore = constraint._frozenMasterShapeFunctions.copy()
                before, after, gapsBefore, gapsAfter = upstream._slideAndReproject(
                    constraint, model, field, list(slaveSurface.extractNodeSet()), offset
                )
                if twoFaces:
                    self.assertTrue(np.any(np.array(before) != np.array(after)), "no point crossed the seam")
                else:
                    self.assertEqual(before, after)
                    self.assertFalse(np.allclose(shapeFunctionsBefore, constraint._frozenMasterShapeFunctions))
                np.testing.assert_allclose(gapsAfter, gapsBefore, rtol=0.0, atol=1e-15)

    def test_a_tie_is_not_projected_onto_the_curved_faces(self):
        journal = Journal()
        model, slaveSurface, masterSurface = twoBlockModel(journal, 0.05)
        with self.assertRaisesRegex(ValueError, "masterGeometry=parentFaces"):
            _constraint(journal, model, slaveSurface, masterSurface, contactType="tied", masterGeometry="parentFaces")


#: The variants of the friction tests: the dimension, the surfaces, the integration, the master geometry, the kind of
#: contact point.
FRICTION_VARIANTS = (
    (3, "triangulated", "triangles", "facets", "quadraturePoints"),
    (3, "wholeFace", "wholeFace", "parentFaces", "quadraturePoints"),
    (2, "triangulated", "triangles", "parentFaces", "quadraturePoints"),
    (2, "wholeFace", "wholeFace", "facets", "quadraturePoints"),
    (3, "triangulated", "triangles", "facets", "nodes"),
)


class TestFriction(unittest.TestCase):
    """Coulomb friction (``mu``): the shared law of :mod:`edelweissfe.utils.contactfriction` as a law with a history,
    :class:`~edelweissfe.constraints.base.penaltylaw.CoulombFrictionLaw`, at every contact point."""

    #: A slide beyond the regularized stick range of ``slipTolerance=0.05``, which is relative to the size of the
    #: slave element faces: 0.05 * 2 = 0.1 for the one face of side 2.
    REGULARIZED_SLIDE = 2e-1

    def setUp(self):
        self.journal = Journal()

    def _constraint(self, variant, penetration=0.05, **options) -> IntegratedContact:
        dimension, facets, integration, geometry, contactPoints = variant
        model, slaveSurface, masterSurface = twoBlockModel(
            self.journal, penetration, facets=facets, dimension=dimension
        )
        options = {"contactType": "quadratic"} | options
        constraint = _constraint(
            self.journal,
            model,
            slaveSurface,
            masterSurface,
            integration=integration,
            masterGeometry=geometry,
            contactPoints=contactPoints,
            **options,
        )
        self.model = model
        return constraint

    @staticmethod
    def _slide(constraint, amount) -> np.ndarray:
        """Moves the slave nodes of every located point by ``amount`` in x, plus a little noise."""

        U = 1e-4 * np.random.default_rng(5).standard_normal(constraint.nDof)
        U[: constraint._nSlaveDof : constraint.nDim] += amount
        return U

    def test_the_elastic_slip_is_taken_over_the_element_faces(self):
        """slipTolerance is a fraction of the size of the slave element faces -- here one face of side 2 -- as in
        Abaqus/Standard, whether the face is integrated whole, over its facets or at its nodes."""

        for variant in FRICTION_VARIANTS:
            with self.subTest(variant=variant):
                constraint = self._constraint(variant, mu=0.3, slipTolerance=0.05)
                self.assertAlmostEqual(constraint.law.friction.elasticSlip, 0.05 * 2.0)

    def test_the_stick_and_slip_tangents_differentiate_the_residual(self):
        for variant in FRICTION_VARIANTS:
            for slide, state, options in (
                (1e-5, STICK, {"mu": 10.0}),
                (5e-2, SLIP, {"mu": 0.3}),
                (self.REGULARIZED_SLIDE, SLIP, {"mu": 0.3, "slipTolerance": 0.05}),
            ):
                with self.subTest(variant=variant, slide=slide, **options):
                    constraint = self._constraint(variant, **options)
                    U = self._slide(constraint, slide)
                    K = residualContributionAndTangent(constraint, U, U)[1]
                    loaded = constraint.getNormalPressures() > 0.0
                    self.assertTrue(loaded.any(), "no point is in contact -- test is vacuous")
                    np.testing.assert_array_equal(constraint.law.friction.slipState[loaded], state)
                    dP_dU = finiteDifferenceTangent(constraint, U, U, h=1e-8)
                    np.testing.assert_array_equal(constraint.law.friction.slipState[loaded], state, "state flipped")
                    np.testing.assert_allclose(K, dP_dU, atol=1e-6 * np.abs(K).max())

    def test_sliding_points_carry_mu_times_the_pressure(self):
        for variant in FRICTION_VARIANTS:
            with self.subTest(variant=variant):
                constraint = self._constraint(variant, mu=0.3)
                U = self._slide(constraint, 5e-2)
                forces = _forces(constraint, U, U)
                loaded = constraint.getNormalPressures() > 0.0
                np.testing.assert_allclose(
                    constraint.getTangentialTractions()[loaded],
                    0.3 * constraint.getNormalPressures()[loaded],
                    rtol=1e-12,
                )
                frictionless = self._constraint(variant, mu=0.0)
                friction = (forces - _forces(frictionless, U, U)).reshape((-1, constraint.nDim))
                normal = -frictionless.totalNormalForce
                # the friction on the slave opposes its slide and is mu N (up to the noise of the slide, which turns
                # the slip a little out of x); on the master it is the opposite
                nSlaveNodes = constraint._nSlaveDof // constraint.nDim
                self.assertAlmostEqual(friction[:nSlaveNodes, 0].sum(), -0.3 * normal, delta=1e-4 * normal)
                self.assertAlmostEqual(friction[:, 0].sum(), 0.0, delta=1e-9 * normal)
                # the resultants of the law see the friction
                self.assertAlmostEqual(
                    constraint.contactForceOnSlave[0], friction[:nSlaveNodes, 0].sum(), delta=1e-9 * normal
                )
                np.testing.assert_allclose(constraint.contactForceOnMaster, -constraint.contactForceOnSlave, atol=1e-9)

    def test_the_history_is_promoted_on_accept_and_kept_in_a_checkpoint(self):
        variant = FRICTION_VARIANTS[0]
        constraint = self._constraint(variant, mu=10.0)
        U = self._slide(constraint, 1e-5)
        _forces(constraint, U, U)
        friction = constraint.law.friction
        np.testing.assert_array_equal(friction.tractionConverged, 0.0)
        constraint.acceptLastState()
        self.assertGreater(np.abs(friction.tractionConverged).max(), 0.0)
        np.testing.assert_allclose(friction.tractionConverged, friction.tractionCurrent)
        restored = self._constraint(variant, mu=10.0)
        restored.setRestartData({k: v.copy() for k, v in constraint.getRestartData().items()})
        np.testing.assert_array_equal(restored.law.friction.tractionConverged, friction.tractionConverged)
        self.assertNotIn(
            "frictionTractionConverged",
            self._constraint(variant).getRestartData(),
            "no friction, no frictional history",
        )

    def test_a_restart_keeps_the_crease_decision_of_the_uninterrupted_run(self):
        """The frozen normals are history: the first update of the connectivity after a restart compares against them
        whether a point slid over a crease and loses its frictional history. Here the last normals are turned by 90
        degrees, so the uninterrupted run discards the history; the restarted one must do the same, which it does only
        if the checkpoint carries the normals."""

        variant = FRICTION_VARIANTS[0]
        constraint = self._constraint(variant, mu=10.0)
        uninterruptedModel = self.model
        U = self._slide(constraint, 1e-5)
        _forces(constraint, U, U)
        constraint.acceptLastState()
        held = np.linalg.norm(constraint.law.friction.tractionConverged, axis=1) > 0.0
        self.assertTrue(held.any(), "no frictional history -- test is vacuous")
        paired = constraint._assignedFacetIdx >= 0
        normals = constraint._frozenNormals[paired]
        constraint._frozenNormals[paired] = np.cross(normals, [0.0, 0.0, 1.0])
        checkpoint = {k: v.copy() for k, v in constraint.getRestartData().items()}

        restored = self._constraint(variant, mu=10.0)
        restored.setRestartData(checkpoint)

        constraint.updateConnectivity(uninterruptedModel)
        restored.updateConnectivity(self.model)
        np.testing.assert_array_equal(constraint.law.friction.tractionConverged[held], 0.0)
        np.testing.assert_array_equal(
            restored.law.friction.tractionConverged, constraint.law.friction.tractionConverged
        )

    def test_regenerated_points_keep_the_history_of_their_cells(self):
        """A new mesh that regenerates the contact points hands the history on to the points of the cells it keeps."""

        for variant in FRICTION_VARIANTS[:2]:
            with self.subTest(variant=variant):
                constraint = self._constraint(variant, mu=10.0)
                U = self._slide(constraint, 1e-5)
                _forces(constraint, U, U)
                constraint.acceptLastState()
                history = constraint.law.friction.tractionConverged.copy()
                self.assertGreater(np.abs(history).max(), 0.0)
                with mock.patch.object(type(constraint.slave), "isTouchedBy", return_value=True):
                    self.assertTrue(constraint.refresh(self.model, ModelChange(kind=ModelChangeType.REFINEMENT)))
                np.testing.assert_array_equal(constraint.law.friction.tractionConverged, history)

    def test_the_bound_of_the_stiffness_holds_the_friction_and_leaves_its_state(self):
        """Sticking on the flat master, the friction acts along the axes of the tangent plane, and the bound is the one
        of the tangent; slipping, its tangent is not symmetric, and the bound holds it and its symmetric part. Neither
        changes the state of the iterate."""

        variant = FRICTION_VARIANTS[0]
        for slide, mu in ((1e-5, 10.0), (5e-2, 0.3)):
            with self.subTest(slide=slide):
                constraint = self._constraint(variant, mu=mu)
                U = self._slide(constraint, slide)
                _forces(constraint, U, U)
                state = constraint.law.friction.tractionCurrent.copy()
                weights = np.random.default_rng(3).uniform(0.5, 2.0, constraint.nDof)
                bound, boundOfTheTangent, boundOfTheSprings = (np.zeros(constraint.nDof) for _ in range(3))
                constraint.addBoundOfAbsoluteStiffnessTimes(U, U, weights, bound, None)
                np.testing.assert_array_equal(constraint.law.friction.tractionCurrent, state)
                ConstraintBase.addBoundOfAbsoluteStiffnessTimes(constraint, U, U, weights, boundOfTheTangent, None)
                frictionless = self._constraint(variant, mu=0.0)
                frictionless.addBoundOfAbsoluteStiffnessTimes(U, U, weights, boundOfTheSprings, None)
                if mu > 1.0:
                    np.testing.assert_allclose(bound, boundOfTheTangent, rtol=1e-10)
                else:
                    self.assertTrue(np.all(bound >= boundOfTheTangent * (1.0 - 1e-12)))
                self.assertGreater((bound - boundOfTheSprings).max(), 0.0)

    def test_a_slip_tolerance_is_refused_explicitly(self):
        constraint = self._constraint(FRICTION_VARIANTS[0], mu=0.3, slipTolerance=0.005)
        U = np.zeros(constraint.nDof)
        with self.assertRaises(NotImplementedError):
            constraint.computeKernelsExplicit(U, U, np.zeros(constraint.nDof), None)

    def test_friction_is_refused_for_a_tie(self):
        with self.assertRaisesRegex(ValueError, "friction"):
            self._constraint(FRICTION_VARIANTS[0], contactType="tied", mu=0.3)


class TestTheNormalLawsAndTheDamping(unittest.TestCase):
    """The tabular law, the clearance and the contact damping of the integrated contact."""

    def setUp(self):
        self.journal = Journal()

    def test_a_clearance_closes_the_contact_at_its_gap(self):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, 0.0)
        constraint = _constraint(self.journal, model, slaveSurface, masterSurface, clearance=0.01)
        _forces(constraint, np.zeros(constraint.nDof))
        self.assertAlmostEqual(constraint.totalNormalForce, -1.0e4 * 0.01 * _SIDE**2)

    def test_the_tabular_law_takes_its_pressures_from_the_table(self):
        with tempfile.TemporaryDirectory() as directory:
            table = os.path.join(directory, "table.csv")
            with open(table, "w") as f:
                f.write("0.0, -0.01\n100.0, 0.04\n500.0, 0.1\n")
            model, slaveSurface, masterSurface = twoBlockModel(self.journal, 0.05)
            constraint = _constraint(
                self.journal,
                model,
                slaveSurface,
                masterSurface,
                penalty=None,
                contactType="tabular",
                pressureOverclosureTable=table,
            )
            _forces(constraint, np.zeros(constraint.nDof))
            pressure, _ = TabularPressureOverclosure.fromFile(table).pressure(0.05)
            np.testing.assert_allclose(constraint.getNormalPressures(), pressure, rtol=1e-12)

            for options, message in (
                ({"penalty": 1.0e4, "pressureOverclosureTable": table}, "do not give penalty"),
                ({"penalty": None}, "requires a pressureOverclosureTable"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    _constraint(self.journal, model, slaveSurface, masterSurface, contactType="tabular", **options)
        with self.assertRaisesRegex(ValueError, "penalty is required"):
            _constraint(self.journal, model, slaveSurface, masterSurface, penalty=None)

    def test_the_damping_opposes_the_normal_velocity_and_is_explicit_only(self):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, 0.05)
        constraint = _constraint(self.journal, model, slaveSurface, masterSurface, contactDamping=0.1)
        U = np.zeros(constraint.nDof)
        with self.assertRaisesRegex(ValueError, "contactDamping"):
            residualContributionAndTangent(constraint, U, U)

        constraint.setLumpedMassForExplicitDynamics(np.ones(constraint.nDof))
        # the slave approaches the master: its normal relative velocity is negative (the gap closes)
        dU = np.zeros(constraint.nDof)
        dU[1 : constraint._nSlaveDof : constraint.nDim] = 1e-3
        timeStep = TimeStep(1, 1e-3, 1e-3, 1e-3, 1e-3, 1.0)
        damped, undamped = np.zeros(constraint.nDof), np.zeros(constraint.nDof)
        constraint.computeKernelsExplicit(U + dU, dU, damped, timeStep)
        constraint._contactDamping = 0.0
        constraint.computeKernelsExplicit(U + dU, dU, undamped, timeStep)
        damping = -(damped - undamped).reshape((-1, constraint.nDim))
        nSlaveNodes = constraint._nSlaveDof // constraint.nDim
        # the master is pushed down to the slave: the damping on the slave opposes its motion, up the y axis is -n
        self.assertLess(damping[:nSlaveNodes, 1].sum(), 0.0)
        self.assertAlmostEqual(damping.sum(axis=0)[1], 0.0, delta=1e-12 * np.abs(damping).max())


if __name__ == "__main__":
    unittest.main()
