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
"""
One friction law for all contact formulations, checked end to end.

The same drag -- a small block pressed onto a larger one and dragged across it, the setup of
``MortarContactFrictionSlide`` -- is computed with the node-to-surface, the integrated
(Gauss-point-to-surface) and the mortar constraint (weighted with the dual and with the standard basis), all
with the same penalty, the same normal law --
the shared one of edelweissfe.constraints.base.penaltylaw, linear and quadratic -- and the same Coulomb law
(mu = 0.3, slip tolerance 0.005). The formulations differ in how they
discretise the contact condition, so the displacements may differ slightly; what may not differ is
the friction law: at the end of the drag every loaded contact point slips with ``|t| = mu p``, and
the friction force transmitted to the lower block is mu times the normal force, for all alike.
"""

import contextlib
import io
import os

import numpy as np
import pytest

from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.utils.inputfileparser import parseInputFile

MU = 0.3

_DECK = """
*material, name=LinearElastic, id=linearelastic, provider=edelweiss
1.8e4, 0.3

*job, name=frictionjob, domain=3d
*solver, solver=NIST, name=theSolver

*modelGenerator, generator=boxGen, name=lower
nX=3, nY=3, nZ=1
x0=0, y0=0, z0=0
lX=2, lY=2, lZ=1
elProvider=edelweiss
elType=C3D8

*modelGenerator, generator=boxGen, name=upper
nX=2, nY=2, nZ=2
x0=0.3, y0=0.7, z0=1.05
lX=0.6, lY=0.6, lZ=1
elProvider=edelweiss
elType=C3D8

*modelGenerator, generator=surfaceElementGenerator, name=gen1
surface = upper_back
name    = slaveSurf
{facetOption}

*modelGenerator, generator=surfaceElementGenerator, name=gen2
surface = lower_front
name    = masterSurf
{facetOption}

*section, name=section1, material=linearelastic, type=solid
lower_all
upper_all

*constraint, name=contact, type={constraintType}
{constraintOptions}

*fieldOutput
>>perNode, name=RFDrag,   nSet=lower_back, field=displacement, result=P, f(x)='sum(x[:,0])'
>>perNode, name=RFNormal, nSet=lower_back, field=displacement, result=P, f(x)='sum(x[:,2])'

*step, solver=theSolver
maxInc=0.34, minInc=1e-6, maxNumInc=200, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixLower, nSet=lower_back, field=displacement, 1=0.0, 2=0.0, 3=0.0
>>dirichlet, name=holdUpper, nSet=upper_front, field=displacement, 1=0.0, 2=0.0, 3=-0.1

*step, solver=theSolver
maxInc=0.1, minInc=1e-6, maxNumInc=200, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixLower, nSet=lower_back, field=displacement, 1=0.0, 2=0.0, 3=0.0
>>dirichlet, name=holdUpper, nSet=upper_front, field=displacement, 1=0.4, 2=0.0, 3=0.0
"""

#: The same drag in two dimensions, plane strain on CPE4: the 2D Line2/CONLINE2 paths of the three
#: formulations. No node of the upper block lies above a node of the lower one at the start.
_DECK_2D = """
*material, name=LinearElastic, id=linearelastic, provider=edelweiss
1.8e4, 0.3

*job, name=frictionjob, domain=2d
*solver, solver=NIST, name=theSolver

*modelGenerator, generator=planeRectQuad, name=lower
nX=3, nY=1
x0=0, y0=0, l=2, h=1
elProvider=edelweiss
elType=CPE4

*modelGenerator, generator=planeRectQuad, name=upper
nX=2, nY=2
x0=0.7, y0=1.05, l=0.6, h=1
elProvider=edelweiss
elType=CPE4

*modelGenerator, generator=surfaceElementGenerator, name=gen1
surface = upper_bottom
name    = slaveSurf
{facetOption}

*modelGenerator, generator=surfaceElementGenerator, name=gen2
surface = lower_top
name    = masterSurf
{facetOption}

*section, name=section1, material=linearelastic, type=plane, thickness=1.0
lower_all
upper_all

*constraint, name=contact, type={constraintType}
{constraintOptions}

*fieldOutput
>>perNode, name=RFDrag,   nSet=lower_bottom, field=displacement, result=P, f(x)='sum(x[:,0])'
>>perNode, name=RFNormal, nSet=lower_bottom, field=displacement, result=P, f(x)='sum(x[:,1])'

*step, solver=theSolver
maxInc=0.34, minInc=1e-6, maxNumInc=200, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixLower, nSet=lower_bottom, field=displacement, 1=0.0, 2=0.0
>>dirichlet, name=holdUpper, nSet=upper_top, field=displacement, 1=0.0, 2=-0.1

*step, solver=theSolver
maxInc=0.1, minInc=1e-6, maxNumInc=200, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixLower, nSet=lower_bottom, field=displacement, 1=0.0, 2=0.0
>>dirichlet, name=holdUpper, nSet=upper_top, field=displacement, 1=0.4, 2=0.0
"""

_FORMULATIONS = {
    "nodeToSurface": dict(
        facetOption="triangulation = midside",
        constraintType="nodeToDeformableSurfacePenalty",
        constraintOptions=(
            f"slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=1e6, type=linear, "
            f"searchDistance=2.0, sliding=small, mu={MU}"
        ),
    ),
    "integrated": dict(
        facetOption="triangulation = midside",
        constraintType="surfaceToDeformableSurfacePenalty",
        constraintOptions=(
            f"slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=1e6, type=linear, "
            f"searchDistance=2.0, mu={MU}"
        ),
    ),
    "mortar": dict(
        facetOption="facets = wholeFace",
        constraintType="mortarcontact",
        constraintOptions=(
            "nonMortarSurface=slaveSurf_facets, mortarSurface=masterSurf_facets, field=displacement, "
            f"formulation=penalty, penaltyStiffness=1e6, mu={MU}"
        ),
    ),
}
#: The mortar contact once more, weighted with the standard basis instead of the dual one.
_FORMULATIONS["mortarStandard"] = dict(
    _FORMULATIONS["mortar"], constraintOptions=_FORMULATIONS["mortar"]["constraintOptions"] + ", testFunctions=standard"
)


#: The quadratic modulus: the same pressure as the linear 1e6 at a penetration of 2e-3 (k = 2 eps_N / d).
_QUADRATIC_PENALTY = "1e9"


def _formulation(formulation: str, law: str) -> dict:
    """The deck options of a formulation under the given normal law."""
    options = dict(_FORMULATIONS[formulation])
    if law == "quadratic":
        text = options["constraintOptions"].replace("type=linear", "type=quadratic")
        text = text.replace("penalty=1e6", f"penalty={_QUADRATIC_PENALTY}")
        text = text.replace("penaltyStiffness=1e6", f"penaltyStiffness={_QUADRATIC_PENALTY}, type=quadratic")
        options["constraintOptions"] = text
    return options


def _runDrag(formulation: str, directory, dimension: int = 3, law: str = "linear"):
    previous = os.getcwd()
    try:
        os.chdir(directory)
        with open("test.inp", "w") as deck:
            deck.write((_DECK if dimension == 3 else _DECK_2D).format(**_formulation(formulation, law)))
        inputFile = parseInputFile("test.inp")
        with contextlib.redirect_stdout(io.StringIO()):
            model, fieldOutputs = finiteElementSimulation(inputFile, verbose=False, suppressPlots=True)
    finally:
        os.chdir(previous)
    drag = float(np.asarray(fieldOutputs.fieldOutputs["RFDrag"].getLastResult()).ravel()[0])
    normal = float(np.asarray(fieldOutputs.fieldOutputs["RFNormal"].getLastResult()).ravel()[0])
    return model.constraints["contact"], drag, normal


@pytest.mark.parametrize("law", ["linear", "quadratic"])
@pytest.mark.parametrize("dimension", [3, 2])
@pytest.mark.parametrize("formulation", list(_FORMULATIONS))
def test_every_formulation_slides_on_the_same_friction_cone(formulation, dimension, law, tmp_path):
    constraint, drag, normal = _runDrag(formulation, tmp_path, dimension, law)
    if law == "quadratic":
        # the deck really runs the quadratic law (mortar: contactType, node-to-surface: type, integrated: its law)
        law = getattr(constraint, "law", None)
        name = law.name if law is not None else getattr(constraint, "contactType", getattr(constraint, "type", None))
        assert name == "quadratic"

    pressures = constraint.getNormalPressures()
    tractions = constraint.getTangentialTractions()
    if tractions.ndim == 2:  # the mortar constraint reports the traction vector
        tractions = np.linalg.norm(tractions, axis=1)
    states = constraint.getSlipStates()
    loaded = pressures > 1e-8 * pressures.max()

    assert loaded.sum() > (3 if dimension == 3 else 1), "hardly any contact point is loaded -- the test is vacuous"
    np.testing.assert_array_equal(states[loaded], 2.0, "every loaded point slips at the end of the drag")
    np.testing.assert_allclose(tractions[loaded], MU * pressures[loaded], rtol=1e-8)

    # The friction resultant on the lower block is mu times its normal resultant -- up to the small
    # inclination of the contact normals the drag tilts the upper block into.
    assert normal > 0.0
    if dimension == 2 and formulation == "nodeToSurface":
        # In 2D the drag tilts the thin lower block, whose facets give the normals here, by about
        # 0.6 degrees: with the pressure-weighted tilt theta of those normals, the resultant on the
        # cone is (mu - tan theta)/(1 + mu tan theta), checked to the solver tolerance.
        normals = np.array([nb for nb, isLoaded in zip(constraint._frozenNormals, loaded) if isLoaded])
        weights = (pressures * constraint.tributaryAreas)[loaded]
        tilt = np.average(normals[:, 0], weights=weights) / np.average(normals[:, 1], weights=weights)
        assert drag / normal == pytest.approx(-(MU - tilt) / (1.0 + MU * tilt), rel=1e-6)
        return
    if formulation.startswith("mortar"):
        # The mortar contact takes its normals from the non-mortar side, the upper block, which the
        # drag tilts about y. With the pressure-weighted tilt theta of those normals, a resultant on
        # the cone is exactly (mu - tan theta)/(1 + mu tan theta): this is what is checked, to the solver
        # tolerance (dual and standard basis alike: within 1.3e-6). The bound around mu below is only a
        # plausibility check: in 2D the tilt is about 1.1 %, 4 % of mu with the dual and 5 % with the
        # standard basis.
        normals = constraint.currentNormals[loaded]
        weights = (pressures * np.abs(constraint.currentNodalWeights))[loaded]
        tilt = np.average(normals[:, 0], weights=weights) / -np.average(normals[:, -1], weights=weights)
        assert drag / normal == pytest.approx(-(MU + tilt) / (1.0 - MU * tilt), rel=1e-5)
        assert drag / normal == pytest.approx(-MU, rel=0.06)
        return
    assert drag / normal == pytest.approx(-MU, rel=0.02)
