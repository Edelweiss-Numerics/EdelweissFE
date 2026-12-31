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
"""The contact laws with a clearance and of a table of pressures (:mod:`edelweissfe.constraints.base.penaltylaw`):
Abaqus' pressure-overclosure relationships."""

import numpy as np
import pytest

from edelweissfe.constraints.base.penaltylaw import (
    ClearancePenaltyLaw,
    LinearPenaltyLaw,
    QuadraticPenaltyLaw,
    TabularPenaltyLaw,
    penaltyLaw,
    penaltyLaws,
    penaltyLawsAndTheTie,
    penaltyLawsOfTheIntegratedContacts,
)


def assertTheForceIsTheDerivativeOfTheEnergyAndTheStiffnessTheOneOfTheForce(law, area, gaps):
    """By central differences, at gaps away from the kinks of the law: :math:`f_n = \\mathrm{d}\\Pi/\\mathrm{d}g` and
    :math:`\\mathrm{d}f_n/\\mathrm{d}g` the derivative of the force."""

    h = 1e-7
    forces, stiffness = law.normalForce(area, gaps)
    energyAbove, energyBelow = law.storedEnergy(area, gaps + h), law.storedEnergy(area, gaps - h)
    forceAbove, forceBelow = (
        law.normalForce(area, gaps + h)[0],
        law.normalForce(area, gaps - h)[0],
    )
    np.testing.assert_allclose(forces, (energyAbove - energyBelow) / (2 * h), rtol=1e-6)
    np.testing.assert_allclose(stiffness, (forceAbove - forceBelow) / (2 * h), rtol=1e-6)


# --- the clearance --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("contactType", ["linear", "quadratic"])
def test_a_clearance_closes_a_point_below_it_and_no_spring_beyond(contactType):
    """A point closes while its gap is below the clearance :math:`c_0`, also at a positive gap, and gets no spring at
    or above it."""

    law = penaltyLaw(contactType, 1.5, penaltyLawsOfTheIntegratedContacts, clearance=0.02)
    gaps = np.array([0.03, 0.02, 0.019, 0.0, -0.01])
    np.testing.assert_array_equal(law.isClosed(gaps), [False, False, True, True, True])

    (springs,) = law.springs(np.full(5, 2.0), gaps, np.tile([0.0, 0.0, 1.0], (5, 1)))
    np.testing.assert_array_equal(springs.points, [2, 3, 4])


def test_a_clearance_shifts_the_linear_law():
    """Below the clearance :math:`c_0` the force rises linearly from zero, :math:`f_n = k A (g - c_0)`, with the
    stiffness :math:`k A`: surfaces that touch carry the force of the penetration :math:`c_0`."""

    penalty, area, clearance = 1.5, 2.0, 0.02
    kA = penalty * area
    law = penaltyLaw("linear", penalty, penaltyLawsOfTheIntegratedContacts, clearance=clearance)
    gaps = np.array([0.015, 0.0, -0.01])
    forces, stiffness = law.normalForce(area, gaps)
    np.testing.assert_allclose(forces, [-0.015, -0.06, -0.09], rtol=1e-12)
    np.testing.assert_allclose(stiffness, kA)
    np.testing.assert_allclose(law.storedEnergy(area, gaps), 0.5 * kA * (gaps - clearance) ** 2, rtol=1e-12)
    assert law.storedEnergy(area, clearance) == 0.0


@pytest.mark.parametrize("contactType", ["linear", "quadratic"])
def test_the_force_of_a_clearance_is_the_derivative_of_its_energy(contactType):
    law = penaltyLaw(contactType, 1.5, penaltyLawsOfTheIntegratedContacts, clearance=0.02)
    assertTheForceIsTheDerivativeOfTheEnergyAndTheStiffnessTheOneOfTheForce(law, 3.0, np.array([0.015, 0.0, -0.01]))


def test_a_clearance_is_made_from_the_options_and_only_for_the_laws_of_a_penalty_modulus():
    assert type(penaltyLaw("linear", 1.0, penaltyLawsOfTheIntegratedContacts)) is LinearPenaltyLaw
    law = penaltyLaw("Quadratic", 1.0, penaltyLawsOfTheIntegratedContacts, clearance=0.1)
    assert isinstance(law, ClearancePenaltyLaw) and isinstance(law.law, QuadraticPenaltyLaw)
    assert law.name == "quadratic" and law.clearance == 0.1 and law.law.penalty == 1.0

    with pytest.raises(ValueError, match="must not be negative"):
        penaltyLaw("linear", 1.0, penaltyLawsOfTheIntegratedContacts, clearance=-0.1)
    with pytest.raises(ValueError, match="takes neither a clearance"):
        penaltyLaw("tied", 1.0, penaltyLawsAndTheTie, clearance=0.1)
    with pytest.raises(ValueError, match="requires a penalty"):
        penaltyLaw("linear", None, penaltyLawsOfTheIntegratedContacts, clearance=0.1)
    with pytest.raises(ValueError, match="is for type=tabular"):
        penaltyLaw("linear", 1.0, penaltyLawsOfTheIntegratedContacts, pressureOverclosureTable="table.txt")


def test_the_node_based_contacts_take_the_laws_of_a_penalty_modulus_alone():
    assert set(penaltyLaws) == {"linear", "quadratic"}
    with pytest.raises(ValueError, match="is not supported"):
        penaltyLaw("tabular", 1.0)


# --- the table of pressures -----------------------------------------------------------------------------------------

#: A table with a clearance of 0.01, a flat segment and a stiffening one: (pressure, overclosure).
_pressures = np.array([0.0, 10.0, 10.0, 50.0])
_overclosures = np.array([-0.01, 0.0, 0.01, 0.02])


def test_a_table_interpolates_its_pressures_and_continues_with_the_last_slope():
    """At the table points the pressures of the table; between them linear, with the slope of the segment as
    :math:`p'`; zero below the first point; beyond the last, continued with its slope."""

    law = TabularPenaltyLaw(_pressures, _overclosures)
    h = np.array([-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02, 0.03])
    p, dp = law.pressure(h)
    np.testing.assert_allclose(p, [0.0, 0.0, 5.0, 10.0, 10.0, 10.0, 30.0, 50.0, 90.0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dp, [0.0, 0.0, 1000.0, 0.0, 0.0, 4000.0, 4000.0, 4000.0, 4000.0], rtol=1e-12)


def test_a_table_takes_the_area_alone_and_closes_at_its_clearance():
    """The force of a point of area :math:`A` is :math:`-A\\, p(-g)`, its stiffness :math:`A\\, p'(-g)`; a negative
    first overclosure is a clearance: the point closes at that positive gap."""

    law = TabularPenaltyLaw(_pressures, _overclosures)
    assert law.clearance == 0.01
    np.testing.assert_array_equal(law.isClosed(np.array([0.011, 0.01, 0.009])), [False, False, True])

    forces, stiffness = law.normalForce(2.0, np.array([0.005, -0.015]))
    np.testing.assert_allclose(forces, [-10.0, -60.0], rtol=1e-12)
    np.testing.assert_allclose(stiffness, [2000.0, 8000.0], rtol=1e-12)

    # a table that starts at a positive overclosure closes a point only once it penetrates that far
    law = TabularPenaltyLaw([0.0, 1.0], [0.01, 0.02])
    assert law.clearance == -0.01
    np.testing.assert_array_equal(law.isClosed(np.array([0.0, -0.01, -0.011])), [False, False, True])


def test_the_energy_of_a_table_is_the_integral_of_its_pressure():
    """:math:`A \\int_{h_1}^{h} p\\, \\mathrm{d}h`, exactly: the trapezoidal rule on a grid that holds the table
    points is exact for the piecewise linear pressure; zero below the first point."""

    law = TabularPenaltyLaw(_pressures, _overclosures)
    area = 2.0
    for h in (-0.02, -0.01, -0.004, 0.0, 0.007, 0.01, 0.018, 0.035):
        grid = np.union1d(np.linspace(_overclosures[0], max(h, _overclosures[0]), 7), _overclosures)
        grid = grid[grid <= max(h, _overclosures[0])]
        integral = np.trapezoid(law.pressure(grid)[0], grid)
        np.testing.assert_allclose(law.storedEnergy(area, -h), area * integral, rtol=1e-12, atol=1e-15)


def test_the_force_of_a_table_is_the_derivative_of_its_energy():
    law = TabularPenaltyLaw(_pressures, _overclosures)
    gaps = -np.array([-0.005, 0.005, 0.015, 0.03])  # inside the segments, and beyond the table
    assertTheForceIsTheDerivativeOfTheEnergyAndTheStiffnessTheOneOfTheForce(law, 2.0, gaps)


@pytest.mark.parametrize(
    "pressures, overclosures, message",
    [
        ([0.0], [0.0], "at least two"),
        ([0.0, 1.0], [0.0, 0.1, 0.2], "at least two"),
        ([1.0, 2.0], [0.0, 0.1], "start at the pressure 0"),
        ([0.0, 1.0, 2.0], [0.0, 0.1, 0.1], "increase strictly"),
        ([0.0, 2.0, 1.0, 3.0], [0.0, 0.1, 0.2, 0.3], "must not decrease"),
        ([0.0, 1.0, 1.0], [0.0, 0.1, 0.2], "last segment"),
    ],
)
def test_a_table_that_is_not_monotonic_is_refused(pressures, overclosures, message):
    with pytest.raises(ValueError, match=message):
        TabularPenaltyLaw(pressures, overclosures)


def test_a_table_is_read_from_its_file_with_the_options(tmp_path):
    """One 'pressure, overclosure' pair per line, separated by a comma or white space, with comments; a table needs a
    file and takes no clearance of its own."""

    fileName = tmp_path / "table.txt"
    fileName.write_text(
        "** pressure, overclosure\n# a clearance of 0.01\n0.0, -0.01\n\n10.0 0.0\n10.0,0.01\n50, 0.02\n"
    )
    law = penaltyLaw("tabular", None, penaltyLawsOfTheIntegratedContacts, pressureOverclosureTable=str(fileName))
    np.testing.assert_array_equal(law.pressures, _pressures)
    np.testing.assert_array_equal(law.overclosures, _overclosures)

    with pytest.raises(ValueError, match="requires a pressureOverclosureTable"):
        penaltyLaw("tabular", None, penaltyLawsOfTheIntegratedContacts)
    with pytest.raises(ValueError, match="do not give a clearance"):
        penaltyLaw("tabular", None, penaltyLawsOfTheIntegratedContacts, 0.01, str(fileName))

    with pytest.raises(ValueError, match="do not give a penalty"):
        penaltyLaw("tabular", 1.0, penaltyLawsOfTheIntegratedContacts, pressureOverclosureTable=str(fileName))

    fileName.write_text("0.0, -0.01, 3.0\n10.0, 0.0, 3.0\n")
    with pytest.raises(ValueError, match="two columns"):
        TabularPenaltyLaw.fromFile(str(fileName))
