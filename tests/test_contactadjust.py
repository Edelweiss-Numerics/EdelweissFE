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
"""Unit tests of the strain-free initial adjustment of a contact pair, as Abaqus' *Contact Pair, ADJUST=a (Abaqus
Interactions Guide 2027x, "Contact Initialization for Contact Pairs in Abaqus/Standard"): open slave nodes within
``a`` along the master normal through the node and overclosed ones of any depth are moved onto the master surface,
``a = 0`` moves the overclosed ones only, and nodes beside the master surface stay."""

import unittest

import numpy as np
from _hexa20cube import twoBlockModel  # noqa: E402  (tests/ is on sys.path)

from edelweissfe.constraints.base.contactadjust import adjustSlaveNodes
from edelweissfe.constraints.base.contactpointsonslavesurface import surfaceFaceNodes
from edelweissfe.elements.contactelement.element import ContactElement
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.points.node import Node

#: The master block's shift along x of the 'beside' case: half the side of the cube.
SHIFT = 1.0


def _slaveYs(slaveSurface) -> np.ndarray:
    nodes = list(dict.fromkeys(node for element in slaveSurface for node in surfaceFaceNodes(element)))
    return np.array([node.coordinates for node in nodes])


class TestContactAdjust(unittest.TestCase):
    def _adjusted(self, penetration, adjust, facets="triangulated", dimension=3, shifted=False):
        journal = Journal(verbose=False)

        def shift(x):
            x = np.array(x, dtype=float)
            if x[1] >= 0.0 and penetration < 0.0:
                x[0] += SHIFT
            return x

        model, slaveSurface, masterSurface = twoBlockModel(
            journal, penetration=penetration, facets=facets, dimension=dimension, mapping=shift if shifted else None
        )
        before = _slaveYs(slaveSurface)
        moved = adjustSlaveNodes(model, list(slaveSurface), list(masterSurface), adjust, "c", journal, "c")
        return before, _slaveYs(slaveSurface), moved

    def test_open_nodes_within_the_zone_are_moved_and_those_beyond_are_not(self):
        for facets in ("triangulated", "wholeFace"):
            for dimension in (3, 2):
                with self.subTest(facets=facets, dimension=dimension):
                    before, after, moved = self._adjusted(-0.01, 0.02, facets, dimension)
                    self.assertEqual(len(moved), len(before))
                    np.testing.assert_allclose(after[:, 1], 0.0, atol=1e-12)
                    tangential = [i for i in range(dimension) if i != 1]
                    np.testing.assert_allclose(after[:, tangential], before[:, tangential], atol=1e-12)
                    before, after, moved = self._adjusted(-0.01, 0.005, facets, dimension)
                    self.assertEqual(moved, [])
                    np.testing.assert_array_equal(after, before)

    def test_overclosed_nodes_are_moved_however_deep(self):
        for adjust in (0.0, 0.01):
            for dimension in (3, 2):
                with self.subTest(adjust=adjust, dimension=dimension):
                    before, after, moved = self._adjusted(0.05, adjust, dimension=dimension)
                    self.assertEqual(len(moved), len(before))
                    np.testing.assert_allclose(after[:, 1], 0.0, atol=1e-12)

    def test_zero_moves_the_overclosed_nodes_only(self):
        before, after, moved = self._adjusted(-1e-4, 0.0)
        self.assertEqual(moved, [])
        np.testing.assert_array_equal(after, before)

    def test_nodes_beside_the_master_surface_stay(self):
        """The master block shifted by half its side: the slave nodes left of it have no master normal through
        them and stay; the others are moved."""

        for dimension in (3, 2):
            with self.subTest(dimension=dimension):
                before, after, moved = self._adjusted(-0.01, 0.02, dimension=dimension, shifted=True)
                beside = before[:, 0] < SHIFT - 1e-12
                self.assertTrue(beside.any() and (~beside).any(), "no node on either side -- test is vacuous")
                np.testing.assert_array_equal(after[beside], before[beside])
                np.testing.assert_allclose(after[~beside, 1], 0.0, atol=1e-12)
                self.assertEqual(len(moved), int(np.sum(~beside)))

    def test_nodes_in_the_wedge_of_a_kink_are_moved_onto_it(self):
        """A master line with a convex kink at the origin, (-1, -0.1) to (0, 0) to (1, -0.1): no face normal passes
        through a node straight above the kink, whose closest point is the kink itself, shared by both faces. It is
        moved onto it; an overclosed node below the kink onto a face, and a node beside the outer end of the master
        line not at all."""

        def line(first, second, number):
            element = ContactElement("CONLINE2", number)
            element.setNodes([first, second])
            return element

        a, b, c = Node(1, np.array([-1.0, -0.1])), Node(2, np.array([0.0, 0.0])), Node(3, np.array([1.0, -0.1]))
        # the node order makes the normal of each master line (its tangent turned by -90 degrees) point up
        master = [line(b, a, 1), line(c, b, 2)]
        above, overclosed, beside = (
            Node(11, np.array([0.0, 0.05])),
            Node(12, np.array([0.0, -0.02])),
            Node(13, np.array([1.5, -0.12])),
        )
        slave = [line(above, overclosed, 3), line(overclosed, beside, 4)]
        moved = adjustSlaveNodes(FEModel(2), slave, master, 0.1, "c", Journal(verbose=False), "c")

        self.assertEqual(set(moved), {above, overclosed})
        np.testing.assert_allclose(above.coordinates, [0.0, 0.0], atol=1e-12)
        # overclosed below the kink, where the normals of both faces pass: onto the closer face
        x, y = overclosed.coordinates
        self.assertAlmostEqual(y, -0.1 * abs(x), delta=1e-12)
        self.assertLess(np.hypot(x, y + 0.02), 0.02)
        np.testing.assert_array_equal(beside.coordinates, [1.5, -0.12])

    def test_a_negative_zone_is_refused(self):
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            self._adjusted(0.0, -0.01)


if __name__ == "__main__":
    unittest.main()
