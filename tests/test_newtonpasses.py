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
"""The passes of Newton's method for entities that hold tangents (:mod:`edelweissfe.solvers.base.newtonpasses`).

The elastic elements of a plate get an additional force ``held * K_e * dU``, whose coefficient they hold during a pass.
The coefficient of a state follows from its increment, smoothly or with a jump. Where it is smooth, the passes must find the
state that is in equilibrium with its own coefficient; where it jumps, there may be none, and the last pass decides.
"""

import numpy as np
import pytest

from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.elements.displacementelement.element import DisplacementElement
from edelweissfe.journal.journal import Journal
from edelweissfe.models.discretesystem import DiscreteSystem
from edelweissfe.solvers import nonlinearimplicitstatic
from edelweissfe.solvers.base.newtonpasses import loadOfField
from edelweissfe.solvers.nonlinearimplicitstatic import NIST
from edelweissfe.utils.inputfileparser import parseInputFile

DECK = """
*material, name=LinearElastic, id=elastic, provider=edelweiss
1000, 0.3, 1e-3

*section, name=section1, material=elastic, type=plane, thickness=1
all

*job, name=job, domain=2d
*solver, solver={solver}, name=theSolver

*modelGenerator, generator=planeRectQuad, name=gen
l=10
h=10
nX=2
nY=1
elType=CPE4
elProvider=edelweiss

{extra}
*step, solver=theSolver
stepLength=1, startInc=0.5, maxInc=0.5, minInc=1e-2, maxNumInc=100, maxIter={maxIter}
>>options, name=theSolver, {options}
>>dirichlet, name=left, nSet=gen_left, field=displacement, 1=0
>>dirichlet, name=bottom, nSet=gen_leftBottom, field=displacement, 2=0
>>dirichlet, name=right, nSet=gen_right, field=displacement, 1=0.1
"""


def run(tmp_path, options: str = "extrapolation=off", maxIter: int = 8, solver: str = "NIST", extra: str = ""):
    path = tmp_path / "test.inp"
    path.write_text(DECK.format(options=options, maxIter=maxIter, solver=solver, extra=extra))
    model, _ = finiteElementSimulation(parseInputFile(str(path)), verbose=False, suppressPlots=True)
    return model


@pytest.fixture
def attempts(monkeypatch):
    """The elements of every plate hold a coefficient; what they were asked to hold."""

    class Attempts:
        #: The coefficient of a state: of the largest displacement increment of the element, and the one it holds.
        coefficient = staticmethod(lambda dU, held: 3.0 * dU)
        #: Whether the coefficient is held (else, it is that of every iterate).
        areHeld = True
        #: The number of elements of the plate that have a coefficient, from the first one on.
        nElements = 2
        #: The tangents the solver asked to hold: "accepted" and "current".
        calls = []
        #: The coefficient that every element holds, and that of its last evaluated state, by the element's number.
        held = {}
        ofState = {}

    originalComputeKernels = DisplacementElement.computeKernels

    def computeKernels(self, K, P, U, dU, time, dTime):
        Ke, Pe = np.zeros((self.nDof, self.nDof)), np.zeros(self.nDof)
        originalComputeKernels(self, Ke, Pe, U, dU, time, dTime)
        Ke = Ke.reshape(self.nDof, self.nDof)
        # a KeyError here: the solver evaluates an element before it has said what to hold
        held = Attempts.held[self.elNumber] if Attempts.areHeld else None
        hasCoefficient = self.elNumber <= Attempts.nElements
        ofState = Attempts.coefficient(np.max(np.abs(dU)), held) if hasCoefficient else 0.0
        Attempts.ofState[self.elNumber] = ofState
        coefficient = held if Attempts.areHeld else ofState
        P += Pe + coefficient * Ke @ dU
        K += ((1.0 + coefficient) * Ke).reshape(K.shape)

    def holdTangentsOfAcceptedState(self):
        Attempts.held = {element.elNumber: 0.0 for element in self.elements}
        Attempts.calls.append("accepted")

    def holdTangentsOfCurrentState(self):
        Attempts.held = dict(Attempts.ofState)
        Attempts.calls.append("current")

    monkeypatch.setattr(DisplacementElement, "computeKernels", computeKernels)
    monkeypatch.setattr(DiscreteSystem, "holdsTangents", property(lambda self: Attempts.areHeld))
    monkeypatch.setattr(DiscreteSystem, "holdTangentsOfAcceptedState", holdTangentsOfAcceptedState)
    monkeypatch.setattr(DiscreteSystem, "holdTangentsOfCurrentState", holdTangentsOfCurrentState)
    return Attempts


def reaction(model) -> float:
    return np.abs(model.nodeFields["displacement"]["P"][:, 0]).sum() / 2


def test_the_passes_find_the_state_in_equilibrium_with_its_own_tangents(tmp_path, attempts):
    model = run(tmp_path)
    assert model.time == pytest.approx(1.0)
    assert attempts.calls.count("current") > attempts.calls.count("accepted") > 1

    held = reaction(model)
    attempts.areHeld = False
    assert held == pytest.approx(reaction(run(tmp_path)), rel=1e-4)


def test_one_pass_keeps_the_tangents_of_the_accepted_state(tmp_path, attempts):
    # with any residual tolerated, the only pass ends with the coefficient 0: the plate is linear elastic
    model = run(tmp_path, "extrapolation=off, maxPasses=1, residualToleranceAfterLastPass=100")
    attempts.coefficient = lambda dU, held: 0.0
    U = run(tmp_path).nodeFields["displacement"]["U"]
    np.testing.assert_allclose(model.nodeFields["displacement"]["U"], U, atol=1e-12)


def test_every_attempt_starts_with_the_tangents_of_the_accepted_state(tmp_path, attempts):
    # one pass is not enough, and the increment is cut back until the step fails
    model = run(tmp_path, "extrapolation=off, maxPasses=1, residualToleranceAfterLastPass=1e-9")
    assert model.time < 1.0
    nAttempts = attempts.calls.count("accepted")
    assert nAttempts > 2
    assert attempts.calls[-2:] == ["accepted", "current"]


def test_a_coefficient_that_jumps_is_accepted_after_the_last_pass_if_little_remains(tmp_path, attempts):
    # with the coefficient 0, the state has another one, and with this one, 0 again: no state has its own coefficient
    attempts.nElements = 1
    attempts.coefficient = lambda dU, held: 1e-3 if held == 0.0 else 0.0
    model = run(
        tmp_path,
        "extrapolation=off, maxPasses=3, convergenceCriterion=abaqus, abaqusResidualTolerance=1e-7, "
        "abaqusResidualToleranceAlternative=1e-7",
    )
    assert model.time == pytest.approx(1.0)
    assert attempts.calls.count("current") > attempts.calls.count("accepted")

    attempts.coefficient = lambda dU, held: 1.0 if held == 0.0 else 0.0
    assert run(tmp_path, "extrapolation=off, maxPasses=3").time < 1.0


def test_a_state_accepted_after_the_last_pass_is_reported(tmp_path, attempts, monkeypatch):
    messages = []
    originalMessage = Journal.message
    monkeypatch.setattr(
        Journal,
        "message",
        lambda self, m, *args, **kwargs: (messages.append(m), originalMessage(self, m, *args, **kwargs)),
    )
    run(tmp_path)
    assert not [m for m in messages if "State accepted" in m]
    run(tmp_path, "extrapolation=off, maxPasses=1, residualToleranceAfterLastPass=100")
    assert [m for m in messages if "State accepted, but not in equilibrium with its own tangents after 1 pass(es)" in m]


def test_the_iterations_are_counted_per_pass(tmp_path, attempts, monkeypatch):
    # with a held coefficient, the plate is linear, and a pass needs two iterations at most; all of them need more
    iterations = []
    originalSolveIncrement = NIST.solveIncrement

    def solveIncrement(self, *args):
        result = originalSolveIncrement(self, *args)
        iterations.append(result[3])
        return result

    monkeypatch.setattr(NIST, "solveIncrement", solveIncrement)
    model = run(tmp_path, maxIter=3)
    assert model.time == pytest.approx(1.0)
    assert attempts.calls.count("accepted") == len(iterations)  # no attempt has failed
    assert max(iterations) <= 3
    assert attempts.calls.count("current") > 3 * len(iterations)  # so there were more than three iterations in total


def test_every_pass_may_fall_back_to_the_quasi_newton_method_anew(tmp_path, attempts, monkeypatch):
    fallbacks = []

    class CountedFallback(nonlinearimplicitstatic.QuasiNewtonFallback):
        def __init__(self, isEnabled):
            super().__init__(isEnabled)
            fallbacks.append(self)

    monkeypatch.setattr(nonlinearimplicitstatic, "QuasiNewtonFallback", CountedFallback)
    run(tmp_path, "extrapolation=off, fallBackToQuasiNewton=True")
    # a pass per renewal, as the last renewal of an attempt finds the tangents unchanged
    assert len(fallbacks) == attempts.calls.count("current")


def test_a_dynamic_solver_holds_the_accepted_tangents_before_its_initial_accelerations(tmp_path, attempts, monkeypatch):
    def computeConsistentInertia(self, M):
        M += 1e-3 * np.eye(self.nDof).reshape(M.shape)

    monkeypatch.setattr(DisplacementElement, "computeConsistentInertia", computeConsistentInertia)
    # the fixture raises a KeyError if an element is evaluated before
    model = run(tmp_path, solver="NID")
    assert model.time == pytest.approx(1.0)
    assert attempts.calls[0] == "accepted" and "current" in attempts.calls


def test_the_largest_load_survives_a_restart(tmp_path, attempts, monkeypatch):
    largestLoads = []
    originalSolveIncrement = NIST.solveIncrement

    def solveIncrement(self, *args):
        largestLoads.append(self.largestLoadOfField)
        return originalSolveIncrement(self, *args)

    monkeypatch.setattr(NIST, "solveIncrement", solveIncrement)
    writer = f"*output, type=restart, name=writer\nwriteInterval=1, baseName={tmp_path / 'ckpt'}, numberOfFilesToKeep=9"
    run(tmp_path, extra=writer)
    ofUninterruptedRun = largestLoads.copy()
    assert ofUninterruptedRun[0] is None and ofUninterruptedRun[-1]["displacement"] > 0.0

    largestLoads.clear()
    beforeTheLastIncrement = sorted(tmp_path.glob("ckpt*.h5"))[-2]
    run(tmp_path, extra=f"*restart, readFrom={beforeTheLastIncrement}")
    assert largestLoads == [ofUninterruptedRun[-1]]


def test_without_held_tangents_there_is_one_pass(tmp_path, attempts):
    attempts.areHeld = False
    model = run(tmp_path, "extrapolation=off, maxPasses=1")
    assert model.time == pytest.approx(1.0)
    assert "current" not in attempts.calls


def test_no_pass_at_all_is_refused(tmp_path):
    with pytest.raises(ValueError, match="maxPasses must be at least 1"):
        run(tmp_path, "maxPasses=0")


def test_the_load_of_a_field_is_what_enters_and_leaves_the_body():
    # stretched by 6 in the first direction, held laterally by 1; the node in the middle is in equilibrium
    P = np.array([-2.0, 1.0, -4.0, -1.0, 0.0, 0.0, 6.0, 0.0])
    assert loadOfField(P, 2) == pytest.approx(6.0)
    assert loadOfField(np.zeros(3), 1) == 0.0
