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
"""The 3D contacts on the solid element variants of a face type.

The contacts see of a solid element only its nodes and its face (``hexa8`` or ``hexa20``), so the
enhanced (C3D8E), reduced (C3D20R) and total-Lagrangian (C3D8TL, C3D20TL) variants should behave as
C3D8 and C3D20 do. The patch test of two blocks (E = 1000, nu = 0, u_y = -0.02 over a height of 2) has
the exact contact pressure 10, and for the total-Lagrangian elements the nominal stress of the Saint
Venant-Kirchhoff material at the stretch 0.99. The node-to-surface contact is run on the linear faces
only: on a quadratic face its corners lift off whatever the element (contacttheory, serendipity-liftoff).
C3D8R is left out: the EdelweissFE element integrates with one point and no hourglass control, and a
contact patch test excites its zero-energy modes -- a property of the element, not of the contact. The
2D counterparts are in ``test_contact2d_restart_and_elements``.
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
*modelGenerator, generator=boxGen, name=lower
x0=0, y0=0, z0=0
lX=1.0, lY=1.0, lZ=1.0
nX=2, nY=1, nZ=2
elType={elType}
elProvider=edelweiss
*modelGenerator, generator=boxGen, name=upper
x0=0, y0=1.0, z0=0
lX=1.0, lY=1.0, lZ=1.0
nX=2, nY=1, nZ=2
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
*section, name=section1, material=mat, type=solid
lower_all
upper_all
{constraint}
*job, name=patch3d, domain=3d
*solver, name=theSolver, solver=NIST
*step, solver=theSolver
maxInc=0.5, minInc=1e-4, maxNumInc=100, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixBottom, nSet=lower_bottom, field=displacement, 2=0.0
>>dirichlet, name=pushTop,   nSet=upper_top,    field=displacement, 2=-0.02
>>dirichlet, name=symmX_l, nSet=lower_left, field=displacement, 1=0.0
>>dirichlet, name=symmX_u, nSet=upper_left, field=displacement, 1=0.0
>>dirichlet, name=symmZ_l, nSet=lower_back, field=displacement, 3=0.0
>>dirichlet, name=symmZ_u, nSet=upper_back, field=displacement, 3=0.0
"""

_CONTACTS = {
    "nodeToSurface": "*constraint, name=contact, type=nodeToDeformableSurfacePenalty\n"
    "slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=1e7, type=linear, "
    "searchDistance=0.5, sliding=small",
    "integrated": "*constraint, name=contact, type=surfaceToDeformableSurfacePenalty\n"
    "slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=1e7, type=linear, "
    "searchDistance=0.5, sliding=small",
    "mortar": "*constraint, name=contact, type=mortarcontact\nnonMortarSurface=slaveSurf_facets\n"
    "mortarSurface=masterSurf_facets\nfield=displacement\ncn=1000.0",
    # the penalty mortar contact weighted with the standard basis
    "mortarStandard": "*constraint, name=contact, type=mortarcontact\nnonMortarSurface=slaveSurf_facets\n"
    "mortarSurface=masterSurf_facets\nfield=displacement\nformulation=penalty\npenaltyStiffness=1e7\n"
    "testFunctions=standard",
}

_CASES = [
    (formulation, elType)
    for elType in ("C3D8E", "C3D20R", "C3D8TL", "C3D20TL")
    for formulation in _CONTACTS
    if not (formulation == "nodeToSurface" and "20" in elType)
]


@pytest.mark.parametrize("formulation, elType", _CASES)
def test_every_solid_element_passes_the_contact_patch_test(formulation, elType, tmp_path):
    if formulation.startswith("mortar"):
        facets = "facets = wholeFace"
    else:
        facets = "triangulation = midside" if "20" in elType else ""
    previous = os.getcwd()
    try:
        os.chdir(tmp_path)
        with open("test.inp", "w") as deck:
            deck.write(_DECK.format(elType=elType, facets=facets, constraint=_CONTACTS[formulation]))
        with contextlib.redirect_stdout(io.StringIO()):
            model, _ = finiteElementSimulation(parseInputFile("test.inp"), verbose=False, suppressPlots=True)
    finally:
        os.chdir(previous)
    pressure = np.asarray(model.constraints["contact"].getNormalPressures())
    assert pressure.size > 0 and np.all(pressure > 0.0), "a contact point carries no pressure"
    if elType.endswith("TL"):
        exact, rtol = 0.99 * 1000.0 * 0.5 * (1.0 - 0.99**2), 2e-4
    else:
        exact, rtol = (10.0, 1e-8) if formulation == "mortar" else (10.0 * (1.0 - 5e-5), 1e-8)
    np.testing.assert_allclose(pressure, pressure[0], rtol=1e-8)
    np.testing.assert_allclose(pressure, exact, rtol=rtol)
