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
"""The mortar contact in axisymmetric models (``*job, domain=axisymmetric``), with Marmot's ``CAX4``, ``CAX8`` and
``CAX8R``.

An axisymmetric element integrates over the full ring, ``2 pi R`` with ``R = x_1``; the mortar contact integrates
``D``, ``M`` and the weighted gaps over the ring as well, ``ds -> 2 pi R ds``, and makes the dual basis biorthogonal
with respect to ``2 pi R ds``. Otherwise its forces would be those of a unit thickness against the ring forces of the
elements.

The patch test presses two stacked rings (``1 <= r <= 2``, ``E = 1000``, ``u_z = -0.02`` over a height of 2: uniaxial
stress 10; with ``nu = 0.3`` a radial expansion linear in ``r``, which the elements represent exactly) on matching and
non-matching meshes, with multipliers and with the penalty (weighted with the dual and with the standard basis): the
reaction is that of the full ring, ``10 pi (2^2 - 1^2)``, and the pressure the stress. The
mortar contact refers its pressure to the current length of the surface, as in a plane model, so that with the radial
expansion it is uniform but not exactly the stress of the small-strain elements.
"""

import contextlib
import io

import numpy as np
import pytest

from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.utils.inputfileparser import parseInputFile


@pytest.fixture
def marmotCAXElements():
    """Skip unless Marmot provides the axisymmetric elements CAX4, CAX8 and CAX8R."""

    elementModule = pytest.importorskip("edelweissfe.elements.marmotelement.element")
    for elType in ("CAX4", "CAX8", "CAX8R"):
        try:
            elementModule.MarmotElementWrapper(elType, 1)
        except Exception:
            pytest.skip(f"Marmot has no {elType} element")


_DECK = """
*material, name=LinearElastic, id=mat
1000.0, {nu}

*job, name=axisymmetricMortar, domain=axisymmetric

*modelGenerator, generator=planeRectQuad, name=lower
x0=1.0, l=1.0, y0=0, h=1.0
nX={nLower}, nY=1
elType={elType}

*modelGenerator, generator=planeRectQuad, name=upper
x0=1.0, l=1.0, y0=1.0, h=1.0
nX={nUpper}, nY=1
elType={elType}

*modelGenerator, generator=surfaceElementGenerator, name=gen1
surface = upper_bottom
name    = slaveSurf
facets  = wholeFace

*modelGenerator, generator=surfaceElementGenerator, name=gen2
surface = lower_top
name    = masterSurf
facets  = wholeFace

** The thickness is ignored by the axisymmetric elements, and so by the contact.
*section, name=secLower, material=mat, type=plane, thickness=0.25
lower_all
*section, name=secUpper, material=mat, type=plane, thickness=0.25
upper_all

*constraint, name=contact, type=mortarcontact
nonMortarSurface=slaveSurf_facets
mortarSurface=masterSurf_facets
field=displacement
{formulation}

*solver, name=theSolver, solver=NIST

*fieldOutput
>>perNode, name=RFNormal, nSet=lower_bottom, field=displacement, result=P, f(x)='sum(x[:,1])'

*step, solver=theSolver
maxInc=0.5, minInc=1e-4, maxNumInc=100, maxIter=25, stepLength=1
>>options, name=theSolver, extrapolation=off
>>dirichlet, name=fixBottom, nSet=lower_bottom, field=displacement, 2=0.0
>>dirichlet, name=pushTop,   nSet=upper_top,    field=displacement, 2=-0.02
"""

_FORMULATIONS = {
    "lagrange": "cn=1000.0",
    "penalty": "formulation=penalty\npenaltyStiffness=1e7",
    "penaltyStandard": "formulation=penalty\npenaltyStiffness=1e7\ntestFunctions=standard",
}


def _run(directory, formulation, elType, nLower, nUpper, nu):
    deck = directory / "test.inp"
    deck.write_text(
        _DECK.format(elType=elType, formulation=_FORMULATIONS[formulation], nLower=nLower, nUpper=nUpper, nu=nu)
    )
    with contextlib.redirect_stdout(io.StringIO()):
        model, fieldOutputs = finiteElementSimulation(parseInputFile(str(deck)), verbose=False, suppressPlots=True)
    constraint = model.constraints["contact"]
    pressure = np.asarray(constraint.getNormalPressures())
    reaction = float(np.asarray(fieldOutputs.fieldOutputs["RFNormal"].getLastResult()).ravel()[0])
    return model, constraint, pressure[pressure > 0.0], reaction


@pytest.mark.parametrize("meshes", [(2, 2), (2, 3)], ids=["matching", "nonmatching"])
@pytest.mark.parametrize("elType", ["CAX4", "CAX8", "CAX8R"])
@pytest.mark.parametrize("formulation", list(_FORMULATIONS))
@pytest.mark.parametrize("nu", [0.0, 0.3])
def test_the_contact_pressure_is_the_stress_and_the_reaction_that_of_the_ring(
    marmotCAXElements, nu, formulation, elType, meshes, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    model, constraint, pressure, reaction = _run(tmp_path, formulation, elType, *meshes, nu=nu)
    assert model.axisymmetric
    # The penalty contact gives way by p / penaltyStiffness = 1e-6 of the 0.02 the top is pushed down.
    exact = 10.0 if formulation == "lagrange" else 10.0 * (1.0 - 5e-5)
    assert pressure.size > 0, "no contact pressure -- test is vacuous"
    np.testing.assert_allclose(abs(reaction), exact * np.pi * (2.0**2 - 1.0**2), rtol=1e-6)
    if nu > 0.0:
        # The pressure per current length: uniform, and off by the order of the radial strain.
        np.testing.assert_allclose(pressure, pressure.mean(), rtol=1e-6)
        np.testing.assert_allclose(pressure, exact, rtol=5e-3)
    else:
        np.testing.assert_allclose(pressure, exact, rtol=1e-6)
    D = constraint.lastCoupling.D.toarray()
    # The dual and the standard basis sum to one, so D sums to the ring area of the interface (current length).
    np.testing.assert_allclose(D.sum(), np.pi * (2.0**2 - 1.0**2), rtol=1e-12 if nu == 0.0 else 5e-3)
    if elType == "CAX4":
        offDiagonal = D - np.diag(np.diag(D))
        if formulation == "penaltyStandard":
            # The standard basis is not biorthogonal: D couples neighbouring nodes.
            assert np.abs(offDiagonal).max() > 0.1 * np.abs(np.diag(D)).max()
        else:
            # Biorthogonal with respect to 2 pi R ds: D is diagonal (for the quadratic elements only in the
            # transformed basis, Popp et al. 2012).
            assert np.abs(offDiagonal).max() <= 1e-12 * np.abs(np.diag(D)).max()


def test_without_the_ring_the_reaction_is_not_that_of_the_ring(marmotCAXElements, tmp_path, monkeypatch):
    """The check above is not vacuous: in a plane model of the same deck (``domain=2d``, plane strain elements of
    thickness 0.25) the mortar contact transmits the force of the strip, ``10 * 0.25 * 1``, not that of the ring."""

    monkeypatch.chdir(tmp_path)
    deck = tmp_path / "test.inp"
    text = _DECK.format(elType="CPE4", formulation=_FORMULATIONS["lagrange"], nLower=2, nUpper=3, nu=0.0)
    deck.write_text(text.replace("domain=axisymmetric", "domain=2d"))
    with contextlib.redirect_stdout(io.StringIO()):
        model, fieldOutputs = finiteElementSimulation(parseInputFile(str(deck)), verbose=False, suppressPlots=True)
    assert not model.axisymmetric
    reaction = float(np.asarray(fieldOutputs.fieldOutputs["RFNormal"].getLastResult()).ravel()[0])
    np.testing.assert_allclose(abs(reaction), 10.0 * 0.25 * 1.0, rtol=1e-6)
