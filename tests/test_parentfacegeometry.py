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
"""The parent-face geometry of the contact surfaces (:mod:`edelweissfe.utils.parentfacegeometry`): the quadrature rule
on a face and the closest-point projection onto a curved face."""

import unittest
from math import factorial

import numpy as np

from edelweissfe.utils.isoparametricshapes import PARAMETRIC_DIMENSION
from edelweissfe.utils.parentfacegeometry import (
    PARENT_FACE_PARAMETRIC_COORDS,
    parentFaceAreaElement,
    parentFaceClosestPoints,
    parentFaceQuadratureRule,
    parentFaceShapeFunctions,
    parentFaceTangents,
)


class TestParentFaceQuadratureRule(unittest.TestCase):
    def test_weights_and_exactness(self):
        """The weights sum to the measure of the parent domain, and the rule integrates every monomial of the degree
        asked for exactly."""

        for faceType in PARENT_FACE_PARAMETRIC_COORDS:
            simplex = faceType.startswith("tria")
            for degree in (1, 2, 3, 4, 5):
                points, weights = parentFaceQuadratureRule(faceType, degree)
                if simplex:
                    # int over the unit triangle of x^i y^j = i! j! / (i + j + 2)!
                    for i in range(degree + 1):
                        j = degree - i
                        exact = factorial(i) * factorial(j) / factorial(i + j + 2)
                        self.assertAlmostEqual(weights @ (points[:, 0] ** i * points[:, 1] ** j), exact, places=13)
                    self.assertAlmostEqual(weights.sum(), 0.5, places=14)
                else:
                    d = PARAMETRIC_DIMENSION[faceType]
                    self.assertAlmostEqual(weights.sum(), 2.0**d, places=14)
                    # exact to the degree per direction: int over [-1, 1] of x^k is 2 / (k + 1) for even k
                    k = degree if degree % 2 == 0 else degree - 1
                    self.assertAlmostEqual(
                        weights @ np.prod(points**k, axis=1), (2.0 / (k + 1)) ** d, places=13, msg=faceType
                    )

    def test_the_consistent_loads_of_a_flat_quad8_face(self):
        """The integrals of the quad8 shape functions over the square [0, 2]^2: -A/12 at the corners, A/3 at the
        midsides, with the rule of degree 4 a contact element of this face uses."""

        xi = PARENT_FACE_PARAMETRIC_COORDS["quad8"]
        coords = np.column_stack([1.0 + xi[:, 0], np.zeros(8), 1.0 + xi[:, 1]])
        points, weights = parentFaceQuadratureRule("quad8", 4)
        J = parentFaceAreaElement(parentFaceTangents("quad8", points, coords))
        np.testing.assert_allclose(
            (weights * J) @ parentFaceShapeFunctions("quad8", points), [-1 / 3] * 4 + [4 / 3] * 4, atol=1e-14
        )


class TestParentFaceClosestPoints(unittest.TestCase):
    def _parabolicFace(self, c: float = 0.4) -> np.ndarray:
        """A quad8 face on the parabolic cylinder y = c (x - 1)^2, which the quad8 map represents exactly."""

        xi = PARENT_FACE_PARAMETRIC_COORDS["quad8"]
        return np.column_stack([1.0 + xi[:, 0], c * xi[:, 0] ** 2, 1.0 + xi[:, 1]])

    @staticmethod
    def _exactClosestPoint(point: np.ndarray, c: float = 0.4) -> np.ndarray:
        """The closest point on y = c (x - 1)^2, z free, by Newton's method in x, independently."""

        x = point[0]
        for _ in range(50):
            s = x - 1.0
            f = (x - point[0]) + (c * s * s - point[1]) * 2.0 * c * s
            df = 1.0 + 2.0 * c * (c * s * s - point[1]) + (2.0 * c * s) ** 2
            x -= f / df
        return np.array([x, c * (x - 1.0) ** 2, point[2]])

    def test_projection_onto_a_curved_face_is_the_exact_closest_point(self):
        coords = self._parabolicFace()
        rng = np.random.default_rng(3)
        points = np.column_stack([rng.uniform(0.2, 1.8, 20), rng.uniform(-0.3, 0.6, 20), rng.uniform(0.1, 1.9, 20)])
        start = np.column_stack([points[:, 0] - 1.0, points[:, 2] - 1.0]) * 0.9  # a rough guess
        nodeCoords = np.repeat(coords[None], 20, 0)
        xi, closest, converged = parentFaceClosestPoints("quad8", nodeCoords, points, start, 1e-13)
        self.assertTrue(converged.all())
        exact = np.array([self._exactClosestPoint(p) for p in points])
        np.testing.assert_allclose(closest, exact, atol=1e-10)
        # The distance vector is normal to the face there (Wriggers 2006, Eqs. 4.4-4.5).
        tangents = parentFaceTangents("quad8", xi, nodeCoords)
        np.testing.assert_allclose(np.einsum("paj,pj->pa", tangents, points - closest), 0.0, atol=1e-10)

    def test_projection_is_clamped_to_the_face(self):
        coords = self._parabolicFace()
        point = np.array([[2.6, 0.5, 2.4]])
        xi, closest, converged = parentFaceClosestPoints("quad8", coords[None], point, np.zeros((1, 2)), 1e-13)
        self.assertTrue(converged.all())
        np.testing.assert_allclose(xi, [[1.0, 1.0]], atol=1e-14)
        np.testing.assert_allclose(closest[0], coords[2], atol=1e-14)

    def test_line_faces(self):
        """On a bar3 arc: from its convex side, where the closest point is inside, and from beyond its centre of
        curvature on the concave side, where Newton's matrix is not positive definite at the start, the Gauss-Newton
        step takes over, and the closest point is an end of the arc."""

        coords = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.3]])
        arc = parentFaceShapeFunctions("bar3", np.linspace(-1.0, 1.0, 20001)[:, None]) @ coords
        for point, inside in ((np.array([[0.7, 1.0]]), True), (np.array([[1.3, -5.0]]), False)):
            xi, closest, converged = parentFaceClosestPoints("bar3", coords[None], point, np.zeros((1, 1)), 1e-13)
            self.assertTrue(converged.all())
            self.assertEqual(abs(xi[0, 0]) < 1.0, inside)
            if inside:
                tangent = parentFaceTangents("bar3", xi, coords)[0, 0]
                self.assertAlmostEqual(float((point[0] - closest[0]) @ tangent), 0.0, places=12)
            # no point of the arc is closer
            self.assertLessEqual(
                np.linalg.norm(point[0] - closest[0]), np.linalg.norm(arc - point[0], axis=1).min() + 1e-12
            )

    def test_a_flat_quad9_face_projects_orthogonally(self):
        xi = PARENT_FACE_PARAMETRIC_COORDS["quad9"]
        coords = np.column_stack([xi[:, 0], xi[:, 1], np.zeros(9)])
        points = np.array([[0.3, -0.6, 0.7], [-0.2, 0.9, -1.1]])
        xiFound, closest, converged = parentFaceClosestPoints(
            "quad9", np.repeat(coords[None], 2, 0), points, np.zeros((2, 2)), 1e-13
        )
        self.assertTrue(converged.all())
        np.testing.assert_allclose(xiFound, points[:, :2], atol=1e-13)

    def test_triangles_are_refused(self):
        with self.assertRaises(ValueError):
            parentFaceClosestPoints("tria6", np.zeros((1, 6, 3)), np.zeros((1, 3)), np.zeros((1, 2)), 1e-13)


if __name__ == "__main__":
    unittest.main()
