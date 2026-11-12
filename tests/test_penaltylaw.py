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
"""Unit tests of the shared normal penalty law, independent of any contact formulation: values, signs,
derivatives by finite differences, continuity at the contact point, the bit-identity of the force and the
pressure form, and the unit checks."""

import os
import tempfile
import unittest

import numpy as np

from edelweissfe.constraints.base.penaltylaw import (
    TabularPressureOverclosure,
    activationThreshold,
    checkPenaltyModulus,
    continuedPenaltyForce,
    continuedPressure,
    normalPenaltyForce,
    penetrationPressure,
    resolvePressureOverclosure,
    uzawaPenaltyForce,
    uzawaPressure,
    validatedContactType,
    weightedScale,
)
from edelweissfe.utils.contactfriction import CoulombFriction

LAWS = ("linear", "quadratic")
SCALE = 3.7e4


def _derivative(function, x, h=1e-7):
    return (function(x + h) - function(x - h)) / (2.0 * h)


class TestPenaltyLawValues(unittest.TestCase):
    def test_values_of_both_laws(self):
        p, dp = penetrationPressure("linear", SCALE, 2e-3)
        self.assertEqual((p, dp), (SCALE * 2e-3, SCALE))
        p, dp = penetrationPressure("quadratic", SCALE, 2e-3)
        self.assertAlmostEqual(p, 0.5 * SCALE * 4e-6, delta=1e-15 * SCALE)
        self.assertAlmostEqual(dp, SCALE * 2e-3, delta=1e-12 * SCALE)

    def test_derivatives_by_finite_differences(self):
        for law in LAWS:
            for function in (penetrationPressure, continuedPressure):
                for delta in (1e-3, 0.37) if function is penetrationPressure else (-0.37, -1e-3, 1e-3, 0.37):
                    with self.subTest(law=law, function=function.__name__, delta=delta):
                        exact = function(law, SCALE, delta)[1]
                        numeric = _derivative(lambda x: function(law, SCALE, x)[0], delta)
                        self.assertAlmostEqual(numeric, exact, delta=1e-6 * max(abs(exact), SCALE * 1e-3))

    def test_continuation_is_odd_and_continuous_at_contact(self):
        for law in LAWS:
            for delta in (1e-4, 0.2):
                with self.subTest(law=law, delta=delta):
                    plus, minus = continuedPressure(law, SCALE, delta), continuedPressure(law, SCALE, -delta)
                    self.assertEqual(plus[0], -minus[0])
                    self.assertEqual(plus[1], minus[1])
                    closed = penetrationPressure(law, SCALE, delta)
                    self.assertAlmostEqual(plus[0], closed[0], delta=1e-15 * abs(closed[0]))
                    self.assertAlmostEqual(plus[1], closed[1], delta=1e-15 * abs(closed[1]))
        self.assertEqual(continuedPressure("quadratic", SCALE, 0.0), (0.0, 0.0))

    def test_force_form_is_the_pressure_form_with_flipped_signs(self):
        # bit-identical to the formulas used before the pressure form existed
        for gap in (-0.37, -1e-3, -1e-9):
            self.assertEqual(normalPenaltyForce("linear", SCALE, gap), (SCALE * gap, SCALE))
            self.assertEqual(normalPenaltyForce("quadratic", SCALE, gap), (-0.5 * SCALE * gap**2, -SCALE * gap))
        for gap in (1e-9, 1e-3, 0.37):
            self.assertEqual(continuedPenaltyForce("linear", SCALE, gap), (SCALE * gap, SCALE))
            self.assertEqual(continuedPenaltyForce("quadratic", SCALE, gap), (0.5 * SCALE * gap * gap, SCALE * gap))
        gaps = np.array([-0.3, -1e-3, -1e-7])
        for law in LAWS:
            forces, stiffness = normalPenaltyForce(law, SCALE * np.ones(3), gaps)
            for i, gap in enumerate(gaps):
                self.assertEqual((forces[i], stiffness[i]), normalPenaltyForce(law, SCALE, float(gap)))

    def test_uzawa_increment_is_the_penalty_force_and_releases_linearly(self):
        for law in LAWS:
            for gap in (-0.2, -1e-3, 0.0, 1e-3, 0.2):
                with self.subTest(law=law, gap=gap):
                    expected = normalPenaltyForce(law, SCALE, gap)[0] if gap < 0.0 else SCALE * gap
                    self.assertEqual(uzawaPenaltyForce(law, SCALE, gap), expected)
                    self.assertEqual(uzawaPressure(law, SCALE, -gap), -expected)
            gaps = np.array([-0.2, 0.0, 0.2])
            np.testing.assert_array_equal(
                uzawaPenaltyForce(law, SCALE, gaps), [uzawaPenaltyForce(law, SCALE, float(g)) for g in gaps]
            )

    def test_activation_threshold_is_the_continuation_at_the_noise_floor(self):
        tolerance = 1e-9
        for law in LAWS:
            threshold = activationThreshold(law, SCALE, tolerance)
            self.assertAlmostEqual(threshold, -continuedPressure(law, SCALE, -tolerance)[0], delta=1e-12 * threshold)
            # without a multiplier: closed exactly when the penetration is >= -tolerance
            for delta, closed in ((-2 * tolerance, False), (-0.5 * tolerance, True), (0.0, True)):
                self.assertEqual(continuedPressure(law, SCALE, delta)[0] >= -threshold, closed)
        self.assertEqual(activationThreshold("linear", SCALE, tolerance), SCALE * tolerance)

    def test_weighted_scale_gives_the_law_of_the_pointwise_penetration(self):
        modulus, weight, delta = 1.3e5, 0.25, 2e-3
        for law in LAWS:
            weighted = penetrationPressure(law, weightedScale(law, modulus, weight), weight * delta)[0]
            pointwise = penetrationPressure(law, modulus, delta)[0]
            self.assertAlmostEqual(weighted, pointwise, delta=1e-12 * pointwise)
        self.assertEqual(weightedScale("linear", modulus, weight), modulus / weight)


class TestPenaltyLawChecks(unittest.TestCase):
    def test_contact_type_is_validated(self):
        self.assertEqual(validatedContactType("Quadratic"), "quadratic")
        with self.assertRaisesRegex(ValueError, "is not supported"):
            validatedContactType("cubic")

    def test_quadratic_law_needs_a_given_modulus(self):
        checkPenaltyModulus("linear", 0.0, "c")
        checkPenaltyModulus("quadratic", 1e6, "c")
        with self.assertRaisesRegex(ValueError, "type=quadratic needs penaltyStiffness > 0"):
            checkPenaltyModulus("quadratic", 0.0, "c", "penaltyStiffness")

    def test_quadratic_law_refuses_the_normal_modulus_as_tangential_modulus(self):
        # the default eps_T = normal modulus is a traction per unit slip only under the linear law
        CoulombFriction(1, 3, mu=0.3, slipTolerance=0.0, owner="c").setNormalLaw("linear")
        CoulombFriction(1, 3, mu=0.3, slipTolerance=0.0, tangentPenalty=1e4, owner="c").setNormalLaw("quadratic")
        CoulombFriction(1, 3, mu=0.3, slipTolerance=None, owner="c").setNormalLaw("quadratic")  # default slipTolerance
        CoulombFriction(1, 3, mu=0.0, slipTolerance=0.0, owner="c").setNormalLaw("quadratic")  # frictionless
        with self.assertRaisesRegex(ValueError, "Give tangentPenalty"):
            CoulombFriction(1, 3, mu=0.3, slipTolerance=0.0, owner="c").setNormalLaw("quadratic")
        explicit = CoulombFriction(1, 3, mu=0.3, slipTolerance=None, owner="c")
        explicit.setNormalLaw("quadratic")
        with self.assertRaisesRegex(ValueError, "Give tangentPenalty"):
            explicit.checkExplicitIntegrability()
        with self.assertRaisesRegex(ValueError, "Give tangentPenalty"):
            explicit.constantTangentModulus(1e6)


class TestPressureOverclosure(unittest.TestCase):
    """The clearance and the pressure-overclosure table of Abaqus' *Surface Behavior (Abaqus Keywords Guide
    2027x, *SURFACE BEHAVIOR; Abaqus Interactions Guide 2027x, "Contact Pressure-Overclosure Relationships")."""

    def test_the_table_interpolates_and_extrapolates_with_the_last_slope(self):
        table = TabularPressureOverclosure([0.0, 120.0, 600.0], [-0.005, -0.00499, -0.00498])
        self.assertAlmostEqual(table.clearance, 0.005)
        p, dp = table.pressure(np.array([-0.006, -0.005, -0.004995, -0.00498, -0.00497]))
        np.testing.assert_allclose(p, [0.0, 0.0, 60.0, 600.0, 1080.0], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(dp, [0.0, 0.0, 1.2e7, 4.8e7, 4.8e7], rtol=1e-9)

    def test_a_table_must_start_at_zero_pressure_and_increase(self):
        with self.assertRaisesRegex(ValueError, "start at the pressure 0"):
            TabularPressureOverclosure([1.0, 2.0], [0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "increase strictly"):
            TabularPressureOverclosure([0.0, 2.0], [0.0, 0.0])

    def test_the_clearance_shifts_the_law(self):
        for law in LAWS:
            with self.subTest(law=law):
                for g in (-0.01, 0.0, 0.004):
                    shifted = normalPenaltyForce(law, SCALE, g, clearance=0.005)
                    plain = normalPenaltyForce(law, SCALE, g - 0.005)
                    self.assertEqual(shifted, plain)
        f_n, stiffness = normalPenaltyForce("linear", SCALE, 0.0, clearance=0.005)
        self.assertAlmostEqual(f_n, -SCALE * 0.005)
        self.assertEqual(stiffness, SCALE)

    def test_the_options_of_the_law_are_checked_against_each_other(self):
        with tempfile.TemporaryDirectory() as directory:
            fileName = os.path.join(directory, "table.csv")
            with open(fileName, "w") as f:
                f.write("** pressure, overclosure\n0, -0.005\n120, -0.00499\n")

            table, clearance = resolvePressureOverclosure("c", "tabular", fileName, 0.0, penaltyGiven=False)
            self.assertAlmostEqual(clearance, 0.005)
            self.assertEqual(len(table.pressures), 2)
            self.assertEqual(resolvePressureOverclosure("c", "linear", None, 0.002, penaltyGiven=True), (None, 0.002))

            for args, kwargs, message in (
                (("tabular", None, 0.0), {}, "requires a pressureOverclosureTable"),
                (("tabular", fileName, 0.0), {"penaltyGiven": True}, "do not give penalty"),
                (("linear", fileName, 0.0), {}, "requires type=tabular"),
                (("linear", None, -0.001), {}, "must not be negative"),
                (("tabular", fileName, 0.001), {}, "do not give a clearance"),
                (("linear", None, 0.001), {"augmentedLagrange": True}, "augmentedLagrange"),
                (("tabular", fileName, 0.0), {"augmentedLagrange": True}, "augmentedLagrange"),
            ):
                with self.subTest(message=message):
                    with self.assertRaisesRegex(ValueError, message):
                        resolvePressureOverclosure("c", *args, **{"penaltyGiven": False, **kwargs})


if __name__ == "__main__":
    unittest.main()
