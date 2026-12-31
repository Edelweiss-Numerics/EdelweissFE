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
"""The augmented Lagrange of the node-to-surface contact: the Macaulay bracket of the augmented trial force,
:math:`f_n = \\min(0, \\lambda + \\hat f(g))`, and the Uzawa update of the multiplier by the same force
(:meth:`~edelweissfe.constraints.base.penaltylaw.ContactPenaltyLaw.augmentedNormalForce`,
:meth:`~edelweissfe.constraints.base.penaltylaw.ContactPenaltyLaw.updatedMultiplier`).

The laws are checked point by point: without a multiplier the bracket is the penalty law, with one it presses at an
open gap exactly as long as the multiplier is not used up, force and stiffness are continuous at the contact point,
and the update is a force in every unit system. The constraint is checked on two blocks pressed together: under the
linear law, the multipliers converge over the increments to the exact contact pressure of rigid contact at a fixed,
soft penalty, and once the blocks are pulled apart, the contact transmits no force and its multipliers are released.
"""

import numpy as np
import pytest

from edelweissfe.constraints.base.penaltylaw import (
    LinearPenaltyLaw,
    QuadraticPenaltyLaw,
)
from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.utils.inputfileparser import parseInputFile

LAWS = [LinearPenaltyLaw(2.0), QuadraticPenaltyLaw(2.0)]


@pytest.mark.parametrize("law", LAWS, ids=lambda law: law.name)
def test_without_a_multiplier_the_bracket_is_the_penalty_law(law):
    gaps = np.array([-0.3, -0.01, 0.0, 0.01, 0.3])
    force, stiffness = law.augmentedNormalForce(7.0, gaps, 0.0)

    closed = gaps < 0.0
    lawForce, lawStiffness = law.normalForce(7.0, gaps[closed])
    np.testing.assert_allclose(force[closed], lawForce, rtol=1e-15)
    np.testing.assert_allclose(stiffness[closed], lawStiffness, rtol=1e-15)
    assert np.all(force[~closed] == 0.0) and np.all(stiffness[~closed] == 0.0)


def test_a_multiplier_presses_at_an_open_gap_until_the_linear_trial_force_turns_tensile():
    """Simo and Laursen's form: under the linear law, :math:`f_n = \\min(0, \\lambda + k A g)`, so a multiplier
    presses across an open gap up to :math:`g = -\\lambda / (k A)`, with the stiffness :math:`k A`."""

    law, area, multiplier = LinearPenaltyLaw(8.0), 0.5, -2.0
    kA = law.penalty * area
    gaps = np.array([-0.1, 0.0, 0.25, 0.499, 0.501, 1.0])
    force, stiffness = law.augmentedNormalForce(area, gaps, multiplier)

    np.testing.assert_allclose(force, np.minimum(0.0, multiplier + kA * gaps), rtol=1e-15)
    np.testing.assert_array_equal(stiffness, np.where(gaps < -multiplier / kA, kA, 0.0))


@pytest.mark.parametrize("law", LAWS, ids=lambda law: law.name)
def test_force_and_stiffness_are_continuous_at_the_contact_point(law):
    area, multiplier, eps = 1.5, -1.0, 1e-9
    closedForce, closedStiffness = law.augmentedNormalForce(area, -eps, multiplier)
    openForce, openStiffness = law.augmentedNormalForce(area, eps, multiplier)

    assert openForce == pytest.approx(closedForce, abs=1e-8)
    assert openStiffness == pytest.approx(closedStiffness, abs=1e-8)

    # the stiffness is the derivative of the force, on both sides
    for gap in (-0.2, 0.2):
        h = 1e-6
        force, stiffness = law.augmentedNormalForce(area, gap, multiplier)
        assert force < 0.0, "the check is vacuous where the point does not press"
        derivative = (
            law.augmentedNormalForce(area, gap + h, multiplier)[0]
            - law.augmentedNormalForce(area, gap - h, multiplier)[0]
        ) / (2 * h)
        assert stiffness == pytest.approx(derivative, rel=1e-6)


@pytest.mark.parametrize("law", LAWS, ids=lambda law: law.name)
def test_the_update_takes_over_the_force_and_releases_at_an_open_gap(law):
    area, multiplier = 2.5, -1.0

    # closed: the force of the spring goes to the multiplier, which then carries the whole augmented force
    gap = -0.2
    assert law.updatedMultiplier(area, gap, multiplier) == pytest.approx(
        multiplier + law.normalForce(area, gap)[0], rel=1e-15
    )
    # at the contact point, the multiplier stays: it is the fixed point of the update
    assert law.updatedMultiplier(area, 0.0, multiplier) == multiplier
    # far open: released to zero, never tensile
    assert law.updatedMultiplier(area, 10.0, multiplier) == 0.0


@pytest.mark.parametrize("law", LAWS, ids=lambda law: law.name)
def test_the_update_at_an_open_gap_is_a_force_in_every_unit_system(law):
    """The same state in metres and in millimetres gives the same multiplier, a force: the penalty modulus is
    force/L^3 under the linear law and force/L^4 under the quadratic one, the area L^2, the gap L."""

    exponent = {"linear": 3, "quadratic": 4}[law.name]
    modulus, area, gap, multiplier = 2.0e3, 0.5, 0.01, -20.0
    toMillimetres = 1e3

    inMetres = type(law)(modulus).updatedMultiplier(area, gap, multiplier)
    inMillimetres = type(law)(modulus / toMillimetres**exponent).updatedMultiplier(
        area * toMillimetres**2, gap * toMillimetres, multiplier
    )

    assert inMetres < 0.0, "the check is vacuous for a released multiplier"
    assert inMillimetres == pytest.approx(inMetres, rel=1e-12)


#: Two plane-strain blocks of the same width, one on top of the other, touching. The left edges are on rollers, the
#: bottom of the lower block on rollers too, and the top of the upper block is displaced downwards by 0.1: the
#: stress is uniaxial, the same in both blocks, and the pressure of rigid contact is E / (1 - nu^2) * 0.1 / 2.
TWO_BLOCKS = """
*material, name=LinearElastic, id=linearelastic, provider=edelweiss
100.0, 0.3

*job, name=job, domain=2d
*solver, solver=NIST, name=theSolver

*modelGenerator, generator=planeRectQuad, name=lower
x0=0, y0=0, l=1.0, h=1.0, nX=2, nY=2, elType=CPE4, elProvider=edelweiss

*modelGenerator, generator=planeRectQuad, name=upper
x0=0, y0=1.0, l=1.0, h=1.0, nX=2, nY=2, elType=CPE4, elProvider=edelweiss

*modelGenerator, generator=surfaceElementGenerator, name=slaveFacets
surface=upper_bottom
name=slaveSurf

*modelGenerator, generator=surfaceElementGenerator, name=masterFacets
surface=lower_top
name=masterSurf

*section, name=section1, thickness=1.0, material=linearelastic, type=plane
lower_all
upper_all

*constraint, name=contact, type=nodeToDeformableSurfacePenalty
slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=100.0, type=linear,
searchDistance=0.5, sliding=small, augmentedLagrange=True

*step, solver=theSolver
maxInc=1, minInc=1, maxNumInc=1, maxIter=25, stepLength=1
>>dirichlet, name=lowerBottom, nSet=lower_bottom, field=displacement, 2=0.0
>>dirichlet, name=lowerLeft, nSet=lower_left, field=displacement, 1=0.0
>>dirichlet, name=upperLeft, nSet=upper_left, field=displacement, 1=0.0
>>dirichlet, name=upperTop, nSet=upper_top, field=displacement, 2=-0.1

** hold (the boundary conditions give the increments of a step): the multipliers take over the load, increment after
** increment
*step, solver=theSolver
maxInc=0.05, minInc=0.05, maxNumInc=20, maxIter=25, stepLength=1
"""

#: Pull the top of the upper block up by 0.2, to 0.1 above where it started, in one increment.
PULL_OFF = """
*step, solver=theSolver
maxInc=1, minInc=1, maxNumInc=1, maxIter=25, stepLength=1
>>dirichlet, name=upperTop, nSet=upper_top, field=displacement, 2=0.2
"""


def _runDeck(tmp_path, deck: str):
    path = tmp_path / "deck.inp"
    path.write_text(deck)
    model, _ = finiteElementSimulation(parseInputFile(str(path)), verbose=False, suppressPlots=True)
    return model


def test_the_linear_multipliers_converge_to_the_pressure_of_rigid_contact(tmp_path):
    contact = _runDeck(tmp_path, TWO_BLOCKS).constraints["contact"]
    exactPressure = 100.0 / (1.0 - 0.3**2) * 0.1 / 2.0

    # the soft penalty alone, a spring of the compliance 1 / penalty in series with the blocks, would carry about two
    # thirds of it
    penaltyPressure = 0.1 / (2.0 * (1.0 - 0.3**2) / 100.0 + 1.0 / 100.0)
    assert penaltyPressure < 0.75 * exactPressure, "the check is vacuous for a stiff penalty"

    np.testing.assert_allclose(contact.getNormalPressures(), exactPressure, rtol=1e-6)
    np.testing.assert_allclose(contact.getGaps(), 0.0, atol=1e-8)
    np.testing.assert_allclose(contact._lambdaN, -exactPressure * contact.tributaryAreas, rtol=1e-6)


def test_pulled_apart_the_contact_transmits_no_force_and_releases_its_multipliers(tmp_path):
    contact = _runDeck(tmp_path, TWO_BLOCKS + PULL_OFF).constraints["contact"]

    assert np.all(contact.getGaps() > 0.0)
    assert contact.totalNormalForce == 0.0
    np.testing.assert_array_equal(contact.getNormalPressures(), 0.0)
    np.testing.assert_array_equal(contact._lambdaN, 0.0)
