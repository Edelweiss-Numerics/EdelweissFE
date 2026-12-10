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
"""The 2D contacts beyond the regression decks: restart, the rigid plane, and the plane element
variants.

* **Restart.** A frictional press-and-drag of two plane blocks, run uninterrupted and resumed from
  checkpoints in either step, for the node-to-surface, the integrated and the mortar contact (penalty
  with friction, weighted with the dual and with the standard basis, and Lagrange, whose multipliers are
  scalar variables). The resumed run must end in
  the identical state, bit for bit, as the 3D contacts do in ``test_contact_restart_frozen_projection``
  and ``test_restart_exhaustive``.
* **Rigid plane.** ``nodeToRigidSurfacePenalty`` is independent of the dimension; a plane block pressed
  against the analytic plane y = 0 by a uniform pressure must carry it.
* **Element variants.** The contacts see of a solid element only its nodes and its face (``quad4`` or
  ``quad8``), so every element of a face type should behave alike; the patch test is run on plane
  stress (CPS4, CPS8), enhanced and reduced integration (CPE4E, CPE8R) and the total-Lagrangian
  variants (CPE4TL, CPE8TL). With nu = 0 plane strain and plane stress coincide, and the exact solution
  is a uniform contact pressure of 10; for the total-Lagrangian elements it is the nominal stress of
  the Saint Venant-Kirchhoff material at the stretch 0.99. The 3D counterparts are in
  ``test_contact_element_variants``.
"""

import contextlib
import io
import os
from pathlib import Path

import numpy as np
import pytest

from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.utils.inputfileparser import parseInputFile

_CONTACTS = {
    "nodeToSurface": (
        "triangulation = midside",
        "*constraint, name=contact, type=nodeToDeformableSurfacePenalty\n"
        "slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=3e5, type=linear, "
        "searchDistance=2.0, sliding=small, mu=0.3, augmentedLagrange=True",
    ),
    "integrated": (
        "triangulation = midside",
        "*constraint, name=contact, type=surfaceToDeformableSurfacePenalty\n"
        "slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=3e5, type=linear, "
        "searchDistance=2.0, sliding=small, mu=0.3",
    ),
    "mortarPenalty": (
        "facets = wholeFace",
        "*constraint, name=contact, type=mortarcontact\nnonMortarSurface=slaveSurf_facets\n"
        "mortarSurface=masterSurf_facets\nfield=displacement\nformulation=penalty\npenaltyStiffness=3e5\nmu=0.3",
    ),
    "mortarPenaltyStandard": (
        "facets = wholeFace",
        "*constraint, name=contact, type=mortarcontact\nnonMortarSurface=slaveSurf_facets\n"
        "mortarSurface=masterSurf_facets\nfield=displacement\nformulation=penalty\npenaltyStiffness=3e5\nmu=0.3\n"
        "testFunctions=standard",
    ),
    "mortarLagrange": (
        "facets = wholeFace",
        "*constraint, name=contact, type=mortarcontact\nnonMortarSurface=slaveSurf_facets\n"
        "mortarSurface=masterSurf_facets\nfield=displacement\ncn=1000.0",
    ),
}

#: Press in step 1, drag in step 2 (the Lagrange mortar, frictionless, slides as well); fixed
#: increments, so that the uninterrupted and the resumed run take the same ones.
_DRAG_DECK = """
*material, name=LinearElastic, id=mat, provider=edelweiss
1.8e4, 0.3

*job, name=drag2d, domain=2d
*solver, solver=NIST, name=theSolver

*modelGenerator, generator=planeRectQuad, name=lower
x0=0, y0=0, l=2, h=1
nX=3, nY=2
elType=CPE8
elProvider=edelweiss

*modelGenerator, generator=planeRectQuad, name=upper
x0=0.7, y0=1.02, l=0.6, h=1
nX=2, nY=2
elType=CPE8
elProvider=edelweiss

*modelGenerator, generator=surfaceElementGenerator, name=gen1
surface = upper_bottom
name    = slaveSurf
{facets}

*modelGenerator, generator=surfaceElementGenerator, name=gen2
surface = lower_top
name    = masterSurf
{facets}

*section, name=section1, material=mat, type=plane, thickness=0.5
lower_all
upper_all

{constraint}
{restart}
*step, solver=theSolver
maxInc=0.25, minInc=0.25, maxNumInc=4, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixLower, nSet=lower_bottom, field=displacement, 1=0.0, 2=0.0
>>dirichlet, name=holdUpper, nSet=upper_top, field=displacement, 1=0.0, 2=-0.08

*step, solver=theSolver
maxInc=0.2, minInc=0.2, maxNumInc=5, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixLower, nSet=lower_bottom, field=displacement, 1=0.0, 2=0.0
>>dirichlet, name=holdUpper, nSet=upper_top, field=displacement, 1=0.2, 2=0.0
"""


def _simulate(path: Path, text: str):
    path.write_text(text)
    previous = os.getcwd()
    try:
        os.chdir(path.parent)
        with contextlib.redirect_stdout(io.StringIO()):
            model, fieldOutputs = finiteElementSimulation(parseInputFile(str(path)), verbose=False, suppressPlots=True)
    finally:
        os.chdir(previous)
    return model, fieldOutputs


def _state(model) -> dict:
    state = {f"{name}/U": np.array(field["U"]) for name, field in model.nodeFields.items()}
    state["time"] = np.array([model.time])
    for name in sorted(model.scalarVariables):
        state[f"scalar {name}"] = np.array([model.scalarVariables[name].value])
    data = model.constraints["contact"].getRestartData() or {}
    for key in sorted(data):
        state[f"contact/{key}"] = np.asarray(data[key])
    return state


@pytest.fixture(scope="module", params=list(_CONTACTS))
def dragRuns(request, tmp_path_factory):
    """(formulation, directory, uninterrupted state, checkpoints) of the 2D drag."""

    directory = tmp_path_factory.mktemp(f"drag2d_{request.param}")
    facets, constraint = _CONTACTS[request.param]
    writer = (
        f"*output, type=restart, name=restart\nwriteInterval=1, baseName={directory / 'ckpt'}, numberOfFilesToKeep=1000"
    )
    model, _ = _simulate(
        directory / "full.inp", _DRAG_DECK.format(facets=facets, constraint=constraint, restart=writer)
    )
    checkpoints = sorted(directory.glob("ckpt_*.h5"), key=lambda p: int(p.stem.split("_")[-1]))
    return request.param, directory, _state(model), checkpoints


def test_the_2d_drag_slides(dragRuns):
    formulation, _, state, checkpoints = dragRuns
    assert len(checkpoints) >= 6, "too few checkpoints to resume from"
    upper = state["displacement/U"]
    assert np.max(np.abs(upper[:, 0])) > 0.1, f"{formulation}: the block did not slide"


@pytest.mark.parametrize("which", ["inStep1", "inStep2"])
def test_a_resumed_2d_contact_ends_in_the_same_state(dragRuns, which, tmp_path):
    formulation, _, reference, checkpoints = dragRuns
    # Step 1 has 4 increments, step 2 five: the second checkpoint lies in step 1, the third from the end
    # in step 2.
    checkpoint = checkpoints[2] if which == "inStep1" else checkpoints[-3]
    facets, constraint = _CONTACTS[formulation]
    model, _ = _simulate(
        tmp_path / "resumed.inp",
        _DRAG_DECK.format(facets=facets, constraint=constraint, restart=f"*restart, readFrom={checkpoint}"),
    )
    resumed = _state(model)
    assert set(resumed) == set(reference)
    for key, values in reference.items():
        assert np.array_equal(resumed[key], values, equal_nan=True), f"{formulation}, resumed {which}: {key} differs"


_RIGID_PLANE_DECK = """
*material, name=LinearElastic, id=mat, provider=edelweiss
1000.0, 0.0

*job, name=rigidplane2d, domain=2d
*solver, solver=NIST, name=theSolver

*modelGenerator, generator=planeRectQuad, name=block
x0=0, y0=0, l=1, h=1
nX=3, nY=2
elType={elType}
elProvider=edelweiss

*section, name=section1, material=mat, type=plane, thickness=1.0
block_all

*constraint, type=nodeToRigidSurfacePenalty, name=floor
nSet=block_bottom
field=displacement
component=1
direction=-1.0
penalty=1e6

*fieldOutput
>>perNode, name=RFtop, nSet=block_top, field=displacement, result=P, f(x)='sum(x[:,1])'

*step, solver=theSolver
maxInc=0.5, minInc=1e-4, maxNumInc=100, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=symmX, nSet=block_left, field=displacement, 1=0.0
>>dirichlet, name=push, nSet=block_top, field=displacement, 2=-0.01
"""


@pytest.mark.parametrize("elType", ["CPE4", "CPE8"])
def test_the_rigid_plane_holds_a_2d_block(elType, tmp_path):
    """The block (E = 1000, nu = 0, height 1) is pushed down by 0.01 onto the plane y = 0: the bottom
    nodes stay at y = 0 up to the penalty, and the springs carry the force of the compressed block. The
    constraint puts one spring of ``penalty`` on every node, not weighted by an area (as in 3D), so the
    nodes of a uniform pressure penetrate in proportion to their consistent nodal load; what is exact is
    the sum, penalty * sum |u_y|, which equals the reaction at the pushed top edge."""

    model, fieldOutputs = _simulate(tmp_path / "test.inp", _RIGID_PLANE_DECK.format(elType=elType))
    bottom = np.array([node.fields["displacement"].values[1] for node in model.nodeSets["block_bottom"]])
    assert np.all(bottom < 0.0), "the bottom nodes must penetrate slightly (penalty)"
    assert np.max(np.abs(bottom)) < 1e-4, "the plane did not hold the block"
    reaction = abs(float(np.asarray(fieldOutputs.fieldOutputs["RFtop"].getLastResult()).ravel()[0]))
    np.testing.assert_allclose(reaction, 10.0, rtol=1e-3)
    np.testing.assert_allclose(1e6 * np.sum(np.abs(bottom)), reaction, rtol=1e-8)


_PATCH_DECK = """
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

*section, name=secLower, material=mat, type=plane, thickness=1.0
lower_all
*section, name=secUpper, material=mat, type=plane, thickness=1.0
upper_all

{constraint}

*job, name=patch2d, domain=2d
*solver, name=theSolver, solver=NIST

*step, solver=theSolver
maxInc=0.5, minInc=1e-4, maxNumInc=100, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixBottom, nSet=lower_bottom, field=displacement, 2=0.0
>>dirichlet, name=pushTop,   nSet=upper_top,    field=displacement, 2=-0.02
>>dirichlet, name=symmX_l, nSet=lower_left, field=displacement, 1=0.0
>>dirichlet, name=symmX_u, nSet=upper_left, field=displacement, 1=0.0
"""

_PATCH_CONTACTS = {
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
    "mortar": (
        "facets = wholeFace",
        "*constraint, name=contact, type=mortarcontact\nnonMortarSurface=slaveSurf_facets\n"
        "mortarSurface=masterSurf_facets\nfield=displacement\ncn=1000.0",
    ),
    "mortarStandard": (
        "facets = wholeFace",
        "*constraint, name=contact, type=mortarcontact\nnonMortarSurface=slaveSurf_facets\n"
        "mortarSurface=masterSurf_facets\nfield=displacement\nformulation=penalty\npenaltyStiffness=1e7\n"
        "testFunctions=standard",
    ),
}


# CPE4R is left out: the EdelweissFE element integrates with one point and no hourglass control, so a
# block of them has zero-energy modes that a contact patch test excites (the pressure is then
# anything) -- a property of the element, not of the contact.
@pytest.mark.parametrize("elType", ["CPS4", "CPS8", "CPE4E", "CPE8R", "CPE4TL", "CPE8TL"])
@pytest.mark.parametrize("formulation", list(_PATCH_CONTACTS))
def test_every_plane_element_passes_the_contact_patch_test(formulation, elType, tmp_path):
    facets, constraint = _PATCH_CONTACTS[formulation]
    model, _ = _simulate(tmp_path / "test.inp", _PATCH_DECK.format(elType=elType, facets=facets, constraint=constraint))
    pressure = np.asarray(model.constraints["contact"].getNormalPressures())
    pressure = pressure[pressure > 0.0]
    assert pressure.size > 0, "no contact pressure -- test is vacuous"
    exact = 10.0 if formulation == "mortar" else 10.0 * (1.0 - 5e-5)
    if elType.endswith("TL"):
        # Finite strain: the contact transmits the nominal stress of the Saint Venant-Kirchhoff material,
        # P = F S = lambda E (lambda^2 - 1) / 2 at the stretch lambda = 0.99 (the penetration of the
        # penalty forms shifts it by 5e-5).
        nominal = 0.99 * 1000.0 * 0.5 * (1.0 - 0.99**2)
        np.testing.assert_allclose(pressure, pressure[0], rtol=1e-8)
        np.testing.assert_allclose(pressure, nominal, rtol=2e-4)
    else:
        np.testing.assert_allclose(pressure, exact, rtol=1e-8)
