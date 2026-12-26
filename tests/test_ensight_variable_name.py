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
"""The ``name`` option of the Ensight ``>>perNode``, ``>>perElement`` and ``>>perQuadraturePoint`` blocks: two field
outputs on different element sets written under one name form one Ensight variable, defined on both parts; two on one
part, or two of different sizes, are refused."""

import contextlib
import io
import os

import numpy as np
import pytest

from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.utils.inputfileparser import parseInputFile

# two separate blocks, each stretched in y: every node of both moves
_DECK = """
*material, name=LinearElastic, id=mat, provider=edelweiss
1000.0, 0.0

*modelGenerator, generator=boxGen, name=lower
x0=0, y0=0, z0=0
lX=1.0, lY=1.0, lZ=1.0
nX=2, nY=1, nZ=2
elType=C3D8
elProvider=edelweiss

*modelGenerator, generator=boxGen, name=upper
x0=0, y0=2.0, z0=0
lX=1.0, lY=1.0, lZ=1.0
nX=2, nY=1, nZ=2
elType=C3D8
elProvider=edelweiss

*section, name=secLower, material=mat, type=solid
lower_all
*section, name=secUpper, material=mat, type=solid
upper_all

*job, name=twoBlocks, domain=3d
*solver, name=theSolver, solver=NIST

*fieldOutput
>>perNode, elSet=lower_all, field=displacement, result=U, name=dispLower
>>perNode, elSet=upper_all, field=displacement, result=U, name=dispUpper

*output, type=ensight, name=export
>>perNode, fieldOutput=dispLower, name=displacement
>>perNode, fieldOutput=dispUpper, name=displacement
>>configuration, overwrite=yes

*step, solver=theSolver
maxInc=1.0, minInc=1e-4, maxNumInc=10, maxIter=25, stepLength=1
>>dirichlet, name=fixLower, nSet=lower_bottom, field=displacement, 2=0.0
>>dirichlet, name=pullLower, nSet=lower_top, field=displacement, 2=0.01
>>dirichlet, name=fixUpper, nSet=upper_bottom, field=displacement, 2=0.0
>>dirichlet, name=pullUpper, nSet=upper_top, field=displacement, 2=0.02
>>dirichlet, name=symmX_l, nSet=lower_left, field=displacement, 1=0.0
>>dirichlet, name=symmX_u, nSet=upper_left, field=displacement, 1=0.0
>>dirichlet, name=symmZ_l, nSet=lower_back, field=displacement, 3=0.0
>>dirichlet, name=symmZ_u, nSet=upper_back, field=displacement, 3=0.0
"""


def _simulate(tmp_path, deck):
    (tmp_path / "test.inp").write_text(deck)
    previous = os.getcwd()
    try:
        os.chdir(tmp_path)
        with contextlib.redirect_stdout(io.StringIO()):
            return finiteElementSimulation(parseInputFile("test.inp"), verbose=False, suppressPlots=True)
    finally:
        os.chdir(previous)


def _withOutputs(fieldOutputs, ensight):
    """The deck with further field outputs and Ensight blocks."""

    deck = _DECK.replace("*output, type=ensight, name=export", fieldOutputs + "\n\n*output, type=ensight, name=export")
    return deck.replace(">>configuration, overwrite=yes", ensight + "\n>>configuration, overwrite=yes")


def test_two_field_outputs_under_one_name_form_one_variable_on_both_parts(tmp_path):
    model, fieldOutputController = _simulate(tmp_path, _DECK)

    variables = [line for line in open(tmp_path / "export.case") if "per node" in line]
    assert len(variables) == 1 and " displacement " in variables[0], variables

    vtk = pytest.importorskip("vtk")
    reader = vtk.vtkEnSightGoldBinaryReader()
    reader.SetCaseFileName(str(tmp_path / "export.case"))
    reader.UpdateInformation()
    times = reader.GetTimeSets()
    lastTime = max(times.GetItem(i).GetRange()[1] for i in range(times.GetNumberOfItems()))
    reader.UpdateTimeStep(lastTime)
    output = reader.GetOutput()
    names = [output.GetMetaData(i).Get(vtk.vtkCompositeDataSet.NAME()) for i in range(output.GetNumberOfBlocks())]
    for part, setName in (("lower_all", "lower_all"), ("upper_all", "upper_all")):
        block = output.GetBlock(names.index(part))
        array = block.GetPointData().GetArray("displacement")
        assert array is not None, part
        labels = [node.label for node in dict.fromkeys(n for el in model.elementSets[setName] for n in el.nodes)]
        expected = np.array([model.nodes[label].fields["displacement"].values for label in labels])
        assert np.abs(expected).max() > 0.0
        written = np.array([array.GetTuple3(i) for i in range(array.GetNumberOfTuples())])
        np.testing.assert_allclose(written, expected, atol=1e-6 * np.abs(expected).max())


def test_two_field_outputs_under_one_name_on_one_part_are_refused(tmp_path):
    deck = _withOutputs(
        "*fieldOutput\n>>perNode, elSet=lower_all, field=displacement, result=U, name=dispLowerAgain",
        ">>perNode, fieldOutput=dispLowerAgain, name=displacement",
    )
    with pytest.raises(Exception, match="defined more than once on part lower_all"):
        _simulate(tmp_path, deck)


def test_two_field_outputs_of_different_sizes_under_one_name_are_refused(tmp_path):
    deck = _withOutputs(
        "*fieldOutput\n>>perNode, elSet=upper_all, field=displacement, result=U, name=uMagnitudeUpper, "
        "f(x)='linalg.norm(x, axis=1)'",
        ">>perNode, fieldOutput=uMagnitudeUpper, name=displacement",
    )
    deck = deck.replace(">>perNode, fieldOutput=dispUpper, name=displacement\n", "")
    with pytest.raises(Exception, match="has 1 component"):
        _simulate(tmp_path, deck)


def test_the_name_of_a_quadrature_point_output(tmp_path):
    deck = _withOutputs(
        "*fieldOutput\n>>perElement, elSet=lower_all, result=stress, name=stressLower, quadraturePoint=0:8",
        ">>perQuadraturePoint, fieldOutput=stressLower, name=stress",
    )
    _simulate(tmp_path, deck)
    variables = [line for line in open(tmp_path / "export.case") if "per element" in line]
    assert len(variables) == 1 and " stress " in variables[0], variables
