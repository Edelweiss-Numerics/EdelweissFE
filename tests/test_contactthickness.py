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
"""The thickness of a plane section in the 2D contacts.

A plane element integrates over its thickness ``t``; a 2D contact surface is an edge, and the
contact integrates over its length. Without the thickness the contact force of a uniform pressure
``p`` is ``p L`` against the element's ``sigma L t``: the reported pressure becomes ``sigma t`` and
the contact ``1/t`` times too stiff. Here the uniaxial patch test of two plane blocks (``E = 1000``,
``nu = 0``, ``u_y = -0.02`` over a height of 2, exact pressure 10) is run with ``t = 1`` and
``t = 0.25`` for the three deformable-body contacts (the mortar contact with multipliers and with the penalty,
weighted with the dual and with the standard basis): the pressure is that of the stress, whatever the thickness, and
the reaction scales with it.
"""

import contextlib
import io
import os

import numpy as np
import pytest

from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.utils.inputfileparser import parseInputFile

_DECK = """
*material, name=LinearElastic, id=mat, provider=edelweiss
1000.0, 0.0

*modelGenerator, generator=planeRectQuad, name=lower
x0=0, l=1.0, y0=0, h=1.0
nX=2, nY=1
elType={elType}
elProvider=edelweiss

*modelGenerator, generator=planeRectQuad, name=upper
x0=0, l=1.0, y0=1.0, h=1.0
nX=2, nY=1
elType={elType}
elProvider=edelweiss

*modelGenerator, generator=surfaceElementGenerator, name=gen1
surface = upper_bottom
name    = slaveSurf
{facets}

*modelGenerator, generator=surfaceElementGenerator, name=gen2
surface = lower_top
name    = masterSurf
{facets}

*section, name=secLower, material=mat, type=plane, thickness={t}
lower_all
*section, name=secUpper, material=mat, type=plane, thickness={t}
upper_all

{constraint}

*job, name=thicknessjob, domain=2d
*solver, name=theSolver, solver=NIST

*fieldOutput
>>perNode, name=RFNormal, nSet=lower_bottom, field=displacement, result=P, f(x)='sum(x[:,1])'

*step, solver=theSolver
maxInc=0.5, minInc=1e-4, maxNumInc=100, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixBottom, nSet=lower_bottom, field=displacement, 2=0.0
>>dirichlet, name=pushTop,   nSet=upper_top,    field=displacement, 2=-0.02
>>dirichlet, name=symmX_l, nSet=lower_left, field=displacement, 1=0.0
>>dirichlet, name=symmX_u, nSet=upper_left, field=displacement, 1=0.0
"""

_CONSTRAINTS = {
    "nodeToSurface": (
        "triangulation = midside",
        "*constraint, name=contact, type=nodeToDeformableSurfacePenalty\n"
        "slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=1e7, type=linear, "
        "searchDistance=0.5, sliding=small",
    ),
    "integrated": (
        "triangulation = midside",
        "*constraint, name=contact, type=surfaceToDeformableSurfacePenalty\n"
        "slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=1e7, type=linear, "
        "searchDistance=0.5, sliding=small",
    ),
    "mortarLagrange": (
        "facets = wholeFace",
        "*constraint, name=contact, type=mortarcontact\n"
        "nonMortarSurface=slaveSurf_facets\nmortarSurface=masterSurf_facets\nfield=displacement\ncn=1000.0",
    ),
    "mortarPenalty": (
        "facets = wholeFace",
        "*constraint, name=contact, type=mortarcontact\n"
        "nonMortarSurface=slaveSurf_facets\nmortarSurface=masterSurf_facets\nfield=displacement\n"
        "formulation=penalty\npenaltyStiffness=1e7",
    ),
    "mortarPenaltyStandard": (
        "facets = wholeFace",
        "*constraint, name=contact, type=mortarcontact\n"
        "nonMortarSurface=slaveSurf_facets\nmortarSurface=masterSurf_facets\nfield=displacement\n"
        "formulation=penalty\npenaltyStiffness=1e7\ntestFunctions=standard",
    ),
}


def _run(directory, formulation, elType, t):
    facets, constraint = _CONSTRAINTS[formulation]
    previous = os.getcwd()
    try:
        os.chdir(directory)
        with open("test.inp", "w") as deck:
            deck.write(_DECK.format(elType=elType, facets=facets, constraint=constraint, t=t))
        with contextlib.redirect_stdout(io.StringIO()):
            model, fieldOutputs = finiteElementSimulation(parseInputFile("test.inp"), verbose=False, suppressPlots=True)
    finally:
        os.chdir(previous)
    pressure = np.asarray(model.constraints["contact"].getNormalPressures())
    reaction = float(np.asarray(fieldOutputs.fieldOutputs["RFNormal"].getLastResult()).ravel()[0])
    return pressure[pressure > 0.0], reaction


@pytest.mark.parametrize("elType", ["CPE4", "CPE8"])
@pytest.mark.parametrize("formulation", list(_CONSTRAINTS))
def test_the_contact_pressure_is_the_stress_whatever_the_thickness(formulation, elType, tmp_path):
    exact = 10.0 if formulation == "mortarLagrange" else 10.0 * (1.0 - 5e-5)
    results = {}
    for t in (1.0, 0.25):
        pressure, reaction = _run(tmp_path, formulation, elType, t)
        assert pressure.size > 0, "no contact pressure -- test is vacuous"
        np.testing.assert_allclose(pressure, exact, rtol=1e-6)
        results[t] = reaction
    np.testing.assert_allclose(results[0.25], 0.25 * results[1.0], rtol=1e-8)
