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
#  ---------------------------------------------------------------------
"""What the explicit solver (``NED``) needs of the time stepper: that it takes the time increment the solver enforces,
the critical time step. A step whose stepper cannot (``type=adaptive``, the default) is refused at its start, with a
message that names the step type to use.
"""

import pytest

from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.journal.journal import Journal
from edelweissfe.timesteppers.adaptivetimestepper import AdaptiveTimeStepper
from edelweissfe.timesteppers.simpletimestepper import SimpleTimeStepper
from edelweissfe.utils.inputfileparser import parseInputFile

_DECK = """
*material, name=LinearElastic, id=linearelastic, provider=edelweiss
1.0e4, 0.0, 1.0

*section, name=section1, material=linearelastic, type=plane, thickness=1
all

*job, name=nedstepperjob, domain=2d

*modelGenerator, generator=planeRectQuad, name=gen
l=1, h=1, nX=1, nY=1, elType=CPE4, elProvider=edelweiss

*solver, solver=NED, name=theSolver

*step, type=adaptive, solver=theSolver
maxInc=1, minInc=1e-6, maxNumInc=1000, maxIter=25, stepLength=0.02
>>dirichlet, name=base, nSet=gen_bottom, field=displacement, 1=0.0, 2=0.0
"""


def test_a_stepper_declares_whether_it_can_enforce_a_time_increment():
    journal = Journal(verbose=False)
    simple = SimpleTimeStepper(0.0, 1.0, 0.1, 0.1, 1e-3, 100, journal)
    adaptive = AdaptiveTimeStepper(0.0, 1.0, 0.1, 0.1, 1e-3, 100, journal)

    assert simple.canEnforceTimeIncrement and not adaptive.canEnforceTimeIncrement
    assert simple.enforcedTimeIncrement is None and adaptive.enforcedTimeIncrement is None


def test_ned_refuses_a_step_that_cannot_take_the_critical_time_step(tmp_path, monkeypatch):
    inputFile = tmp_path / "test.inp"
    inputFile.write_text(_DECK)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="type=adaptiveForExplicitSimulations"):
        finiteElementSimulation(parseInputFile(str(inputFile)), verbose=False, suppressPlots=True)
