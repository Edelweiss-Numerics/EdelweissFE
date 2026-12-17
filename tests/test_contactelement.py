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
"""The geometry-only whole-face contact elements (:class:`~edelweissfe.elements.contactsurfaceelement.ContactElement`).

They carry no stiffness and no degrees of freedom of their own, so nothing about them is checked by a simulation that
merely converges. What a constraint asks of them is a small set of integration properties, each of which fails in a
way a converging run would not reveal:

* the quadrature must integrate the element's own geometry exactly, since the coupling matrices are such integrals;
* the dual basis must be biorthogonal to the (transformed) standard basis, which is the single property that makes a
  multiplier field condensable and the nodal weights meaningful.

Their shape functions are those of :mod:`~edelweissfe.utils.isoparametricshapes`, tested there for every shape. The
reference values are those of straight-edged elements of known size, where every integral is available in closed
form.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from _hexa20cube import twoBlockModel  # noqa: E402  (tests/ is on sys.path)

import edelweissfe.utils.inputfileparser  # noqa: F401 bootstrap input language
from edelweissfe.config.elementlibrary import getElementClass
from edelweissfe.constraints.base.contactpointsatslavenodes import (
    ContactPointsAtSlaveNodes,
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
    Constraint as SurfaceToSurfaceContact,
)
from edelweissfe.constraints.surfacetodeformablesurfacepenalty import (
    SurfaceToDeformableSurfacePenaltySchema,
)
from edelweissfe.constraints.tie import Constraint as Tie
from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.elements.contactsurfaceelement import (
    SHAPE_OF_CONTACT_ELEMENT,
    ContactElement,
)
from edelweissfe.generators.surfaceelementgenerator import buildContactFacets
from edelweissfe.journal.journal import Journal
from edelweissfe.points.node import Node
from edelweissfe.utils.inputfileparser import parseInputFile
from edelweissfe.utils.isoparametricshapes import NODE_PARAMETRIC_COORDINATES
from edelweissfe.utils.parentfacegeometry import (
    parentFaceAreaElement,
    parentFaceQuadratureRule,
    parentFaceShapeFunctions,
    parentFaceTangents,
)

#: Side length of the flat reference geometries below. The quadrilateral types then span an area of
#: 4, the triangular ones half of that, and a line an arc length of 2.
_SIDE = 2.0


def _referenceCoordinates(elementType: str) -> np.ndarray:
    """A flat, straight-edged element of the given type, laid out along the x axis for the line types and in the
    (x, z) plane at y = 0 for the surface types, mapped affinely from the parametric coordinates of its nodes."""

    natural = NODE_PARAMETRIC_COORDINATES[SHAPE_OF_CONTACT_ELEMENT[elementType]]
    if elementType.startswith("CONLINE"):
        return np.column_stack([0.5 * (natural[:, 0] + 1.0) * _SIDE, np.zeros(len(natural))])
    if elementType.startswith("CONTRI"):
        return np.column_stack([natural[:, 0] * _SIDE, np.zeros(len(natural)), natural[:, 1] * _SIDE])
    return np.column_stack(
        [0.5 * (natural[:, 0] + 1.0) * _SIDE, np.zeros(len(natural)), 0.5 * (natural[:, 1] + 1.0) * _SIDE]
    )


def _element(elementType: str, coordinates: np.ndarray | None = None):
    """One contact element of the given type, built through the element registry, with real nodes attached."""

    coordinates = _referenceCoordinates(elementType) if coordinates is None else coordinates
    element = getElementClass(elementType, "edelweiss")(elementType, 1)
    element.setNodes([Node(i + 1, x) for i, x in enumerate(coordinates)])
    return element, coordinates


def _rule(element, coordinates):
    """Per quadrature point: the shape functions and the weight times the surface Jacobian."""

    points, weights = element.getQuadraturePoints()
    N = parentFaceShapeFunctions(element.ensightType, points)
    dGamma = weights * parentFaceAreaElement(parentFaceTangents(element.ensightType, points, coordinates))
    return N, dGamma


def _distortedQuad8() -> np.ndarray:
    """A curved and distorted CONQUAD8: a trapezoid with off-centre midside nodes, lifted out of its plane."""

    coordinates = _referenceCoordinates("CONQUAD8")
    coordinates[2, 0] += 0.4
    coordinates[4, 0] += 0.25
    coordinates[7, 2] -= 0.2
    coordinates[5, 1] += 0.3
    coordinates[6, 1] -= 0.15
    return coordinates


class TestQuadrature(unittest.TestCase):
    def test_the_rule_integrates_the_element_measure_exactly(self):
        """The sum of Jacobian times weight is the area of a flat element (half that for the triangular types, the
        length for the line types). The coupling matrices are integrals over exactly this measure."""

        for elementType in SHAPE_OF_CONTACT_ELEMENT:
            element, coordinates = _element(elementType)
            _, dGamma = _rule(element, coordinates)
            expected = _SIDE if elementType.startswith("CONLINE") else _SIDE ** 2
            expected *= 0.5 if elementType.startswith("CONTRI") else 1.0
            self.assertAlmostEqual(dGamma.sum(), expected, places=12, msg=elementType)

    def test_the_rule_integrates_the_mass_matrix_exactly(self):
        """The rule is exact for the products of the shape functions on an affine element: a rule of twice the
        points gives the same mass matrix."""

        for elementType in SHAPE_OF_CONTACT_ELEMENT:
            element, coordinates = _element(elementType)
            M_e, _, _ = element.computeLocalMassMatrices(coordinates)

            points, weights = parentFaceQuadratureRule(element.ensightType, 5)
            N = parentFaceShapeFunctions(element.ensightType, points) @ element.getBasisTransformation().T
            dGamma = weights * parentFaceAreaElement(parentFaceTangents(element.ensightType, points, coordinates))
            np.testing.assert_allclose(M_e, N.T @ (dGamma[:, None] * N), atol=1e-14, err_msg=elementType)

    def test_the_quadrature_points_lie_on_the_element(self):
        element, coordinates = _element("CONQUAD8", _distortedQuad8())
        points, _ = element.getQuadraturePoints()
        self.assertEqual(element.getNumberOfQuadraturePoints(), len(points))
        np.testing.assert_allclose(
            element.getCoordinatesAtQuadraturePoints(),
            parentFaceShapeFunctions("quad8", points) @ coordinates,
            atol=1e-15,
        )


class TestDualBasis(unittest.TestCase):
    """The dual basis. Its defining property is biorthogonality against the transformed standard basis."""

    def _assertBiorthogonal(self, elementType, coordinates=None):
        element, coordinates = _element(elementType, coordinates)
        _, D_e, A_e = element.computeLocalMassMatrices(coordinates)
        T_e = element.getBasisTransformation()

        N, dGamma = _rule(element, coordinates)
        coupling = (N @ A_e.T).T @ (dGamma[:, None] * (N @ T_e.T))
        np.testing.assert_allclose(coupling, D_e, atol=1e-13 * dGamma.sum(), err_msg=elementType)

    def test_the_dual_basis_is_biorthogonal_to_the_transformed_basis(self):
        """int(Phi_a Ntilde_b) = delta_ab int(Ntilde_a), recomputed from the element's quadrature rather than read
        back from the matrices the element returns."""

        for elementType in SHAPE_OF_CONTACT_ELEMENT:
            self._assertBiorthogonal(elementType)

    def test_the_dual_basis_is_biorthogonal_on_a_curved_distorted_face(self):
        self._assertBiorthogonal("CONQUAD8", _distortedQuad8())

    def test_the_dual_basis_reproduces_a_constant(self):
        """Summed over the nodes the dual functions are one at every point, so a constant multiplier field is
        represented exactly (the transformation and the inverse of the mass matrix keep the partition of unity)."""

        for elementType in SHAPE_OF_CONTACT_ELEMENT:
            element, coordinates = _element(elementType)
            _, _, A_e = element.computeLocalMassMatrices(coordinates)
            N, _ = _rule(element, coordinates)
            np.testing.assert_allclose((N @ A_e.T).sum(axis=1), 1.0, atol=1e-12, err_msg=elementType)

    def test_the_nodal_weights_of_a_whole_element_are_positive(self):
        """D_e is the tributary measure of each node; on an undistorted element every entry is positive, and they sum
        to the element's measure. The transformation is what buys this for the serendipity and quadratic triangle
        types."""

        for elementType in SHAPE_OF_CONTACT_ELEMENT:
            element, coordinates = _element(elementType)
            _, D_e, _ = element.computeLocalMassMatrices(coordinates)
            _, dGamma = _rule(element, coordinates)
            self.assertTrue(np.all(np.diag(D_e) > 0.0), f"{elementType}: {np.diag(D_e)}")
            self.assertAlmostEqual(np.trace(D_e), dGamma.sum(), places=12, msg=elementType)

    def test_the_transformed_corner_weights_are_their_closed_form(self):
        """The corner weight after the transformation with alpha = 1/3, against its exact value: the corner gains
        alpha times the integrals of its adjacent mid-side functions (CONQUAD8: -1/12 + 2/3 * 1/3 = 5/36 of the
        area)."""

        for elementType, fraction in {"CONQUAD8": 5.0 / 36.0, "CONTRI6": 2.0 / 9.0, "CONLINE3": 7.0 / 18.0}.items():
            element, coordinates = _element(elementType)
            _, D_e, _ = element.computeLocalMassMatrices(coordinates)
            _, dGamma = _rule(element, coordinates)
            self.assertAlmostEqual(D_e[0, 0] / dGamma.sum(), fraction, places=12, msg=elementType)

    def test_the_untransformed_serendipity_corner_weight_is_not_positive(self):
        """The reason for the transformation: without it the corner functions of CONQUAD8 integrate to -A/12 and
        those of CONTRI6 to zero."""

        for elementType, reference in {"CONQUAD8": -1.0 / 12.0 * _SIDE**2, "CONTRI6": 0.0}.items():
            element, coordinates = _element(elementType)
            N, dGamma = _rule(element, coordinates)
            self.assertAlmostEqual(dGamma @ N[:, 0], reference, places=12, msg=elementType)

    def test_the_transformation_keeps_the_partition_of_unity(self):
        for elementType in SHAPE_OF_CONTACT_ELEMENT:
            element, _ = _element(elementType)
            np.testing.assert_allclose(element.getBasisTransformation().sum(axis=0), 1.0, atol=1e-15)

    def test_a_degenerate_face_has_no_dual_basis(self):
        """A face collapsed onto a line has no area: its mass matrix is singular, and the element refuses to return a
        dual basis rather than one that is not biorthogonal."""

        coordinates = _referenceCoordinates("CONQUAD4")
        coordinates[:, 2] = 0.0
        element, _ = _element("CONQUAD4", coordinates)
        with self.assertRaises(ValueError) as ctx:
            element.computeLocalMassMatrices(coordinates)
        self.assertIn("no dual basis", str(ctx.exception))


#: A box with whole-face contact elements on one side, under the implicit dynamic solver.
_NID_DECK = """
*material, name=linearelastic, id=mat
18000, 0.0, 1.0e-3

*section, name=sec, material=mat, type=solid
box_all

*modelGenerator, generator=boxGen, name=box
nX=2
nY=2
nZ=1
lX=1
lY=1
lZ=1
elType=C3D8

*modelGenerator, generator=surfaceElementGenerator, name=gen
surface=box_front
name=topFaces
facets=wholeFace

*job, name=nidwholeface, domain=3d
*solver, solver=NID, name=theSolver

*step, solver=theSolver
maxInc=0.25, startInc=0.25, minInc=1e-6, maxNumInc=100, maxIter=25, stepLength=0.1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixBottom, nSet=box_back, field=displacement, 1=0.0, 2=0.0, 3=0.0
>>dirichlet, name=pushTop, nSet=box_front, field=displacement, 3=-0.01
"""


class TestGeometryOnly(unittest.TestCase):
    def test_every_type_carries_geometry_only(self):
        """A contact element has no material, no state and no kernels: like the flat facets it reports
        ``hasKernels = False``, so that the discrete system leaves it out; and it is a whole face."""

        for elementType in SHAPE_OF_CONTACT_ELEMENT:
            # the registry finds the type in any case
            element, _ = _element(elementType.lower(), _referenceCoordinates(elementType))
            self.assertIsInstance(element, ContactElement)
            self.assertFalse(element.hasKernels, elementType)
            self.assertTrue(element.isWholeFace, elementType)
            self.assertEqual(element.nDof, element.nNodes * len(element.nodes[0].coordinates))
            with self.assertRaises(ValueError):
                element.setMaterial("mat", np.array([]))

    def test_the_implicit_dynamic_solver_runs_with_whole_face_contact_elements(self):
        """NID assembles a consistent mass from every element of the discrete system. A contact element in it has no
        consistent mass and would stop the run; left out, the run is that of the box alone."""

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nidwholeface.inp"
            path.write_text(_NID_DECK)
            model, _ = finiteElementSimulation(parseInputFile(str(path)), verbose=False, suppressPlots=True)

        contactElements = [el for el in model.elements.values() if isinstance(el, ContactElement)]
        self.assertEqual(len(contactElements), 4)
        self.assertFalse(any(isinstance(el, ContactElement) for el in model.elementsWithKernels()))
        U = np.asarray(model.nodeFields["displacement"]["U"])
        self.assertAlmostEqual(U[:, 2].min(), -0.01, places=14)


class TestFacetConstraintsRefuseWholeFaces(unittest.TestCase):
    """The node- and segment-based contact constraints and the tie work on flat facets. A surface of whole faces is
    refused with a message that says how to generate one they accept."""

    def setUp(self):
        self.journal = Journal()

    def _assertRefused(self, build):
        with self.assertRaises(ValueError) as ctx:
            build()
        self.assertIn("facets=triangulated", str(ctx.exception))

    def test_node_to_surface_contact(self):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, 0.05, facets="wholeFace")
        configuration = NodeToDeformableSurfacePenaltySchema(penalty=1.0e4)
        self._assertRefused(
            lambda: NodeToSurfaceContact(
                "c", model, slaveSurface, masterSurface, self.journal, configuration=configuration
            )
        )

    def test_tie(self):
        model, slaveSurface, masterSurface = twoBlockModel(self.journal, 0.0, facets="wholeFace")
        self._assertRefused(lambda: Tie("c", model, slaveSurface, masterSurface, self.journal))

    def test_contact_points_of_a_slave_surface(self):
        model, slaveSurface, _ = twoBlockModel(self.journal, 0.05, facets="wholeFace")
        for kind in ("nodes", "quadraturePoints"):
            self._assertRefused(lambda: contactPointsOnFacets(kind, slaveSurface, 3, model, "c"))

    def test_master_surface_of_the_surface_to_surface_contact(self):
        model, _, masterSurface = twoBlockModel(self.journal, 0.05, facets="wholeFace")
        with model.topology.changes():
            facetsSetName, _ = buildContactFacets(
                model, "slaveFace", "slvFacets", "midside", "facetConsistent", self.journal
            )
        contactPoints = ContactPointsAtSlaveNodes(model.elementSets[facetsSetName], model, "c")
        configuration = SurfaceToDeformableSurfacePenaltySchema(penalty=1.0e4)
        self._assertRefused(
            lambda: SurfaceToSurfaceContact(
                "c", model, contactPoints, masterSurface, self.journal, configuration=configuration
            )
        )


if __name__ == "__main__":
    unittest.main()
