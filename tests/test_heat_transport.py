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
"""The Marmot heat conduction elements (DC*T) through the element wrapper: field, loads and their residual and tangent
convention (see ``test_residual_tangent_convention.py``)."""

import types

import numpy as np
import pytest

from edelweissfe.config.phenomena import getFieldSize, phenomena
from edelweissfe.points.node import Node
from edelweissfe.stepactions.base.nodalloadbase import NodalLoadBase
from edelweissfe.timesteppers.timestep import TimeStep


def _heatElement(elType="DC2D4T", corners=((0, 0), (2, 0), (2, 1), (0, 1)), thickness=3.0):
    elementModule = pytest.importorskip("edelweissfe.elements.marmotelement.element")
    try:
        element = elementModule.MarmotElementWrapper(elType, 1)
    except NotImplementedError:
        pytest.skip(f"this Marmot build has no {elType}")
    element.setNodes([Node(i, np.array(x, dtype=float)) for i, x in enumerate(corners)])
    element.setProperties(np.array([thickness]))
    element.initializeElement()
    element.setMaterial("HEATCONDUCTION", np.array([2.0, 3.0, 1.5, 0.01, 0.0, 20.0]))
    return element


def test_temperature_is_a_scalar_field():
    assert phenomena["temperature"] == "scalar"
    assert getFieldSize("temperature", 3) == 1


def test_heat_element_has_one_temperature_per_node():
    element = _heatElement()
    assert element.fields == [["temperature"]] * 4
    assert element.nDof == 4


def test_heat_flux_is_the_negative_external_load():
    """A heat flux q into the body on the top face (length 2, thickness 3) puts half of 6 q on each of its nodes."""
    element = _heatElement()
    P = np.zeros(4)
    K = np.zeros(16)
    element.computeDistributedLoad("heat flux", P, K, 3, np.array([5.0]), np.zeros(4), 0.0, 1.0)
    expected = np.array([0.0, 0.0, -15.0, -15.0])
    np.testing.assert_allclose(P, expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(K, 0.0)


@pytest.mark.parametrize(
    "loadType, load", [("heat film", [7.0, 290.0]), ("heat radiation", [0.8 * 5.67e-8, 300.0, -273.15])]
)
def test_heat_surface_load_tangent_is_the_derivative_of_its_residual_contribution(loadType, load):
    """Film and radiation depend on the temperature: K = dP/dT of the residual contribution, by central differences,
    and a body warmer than its surroundings loses heat (positive residual contribution)."""
    element = _heatElement()
    nDof = element.nDof
    T = 400.0 + 30.0 * np.sin(np.arange(nDof))

    def contribution(faceID, T):
        P = np.zeros(nDof)
        K = np.zeros(nDof * nDof)
        element.computeDistributedLoad(loadType, P, K, faceID, np.array(load), T, 0.0, 1.0)
        return P, K.reshape((nDof, nDof), order="F")

    for faceID in range(1, 5):
        P, K = contribution(faceID, T)
        h = 1e-4
        KFD = np.column_stack(
            [(contribution(faceID, T + h * e)[0] - contribution(faceID, T - h * e)[0]) / (2 * h) for e in np.eye(nDof)]
        )
        np.testing.assert_allclose(K, KFD, rtol=1e-7, atol=1e-9 * np.abs(K).max())
        assert P.sum() > 0.0


@pytest.mark.parametrize("loadType, nRequired", [("heat flux", 1), ("heat film", 2), ("heat radiation", 3)])
@pytest.mark.parametrize("offset", [-1, 1])
def test_heat_load_with_a_wrong_number_of_values_is_rejected(loadType, nRequired, offset):
    """Too few values would be read past the end of the buffer; extra values (e.g. a film's ``'h, T_inf'`` given as a
    ``heat flux``) would be ignored silently. Both are rejected."""
    element = _heatElement()
    load = np.ones(nRequired + offset)
    with pytest.raises(ValueError, match=f"load has {nRequired + offset} entries, but {nRequired} are required"):
        element.computeDistributedLoad(loadType, np.zeros(4), np.zeros(16), 1, load, np.zeros(4), 0.0, 1.0)


def test_zero_time_increment_lets_no_heat_flow():
    """Nothing flows in a zero time increment (e.g. the zero increment at the beginning of a step): an element at a
    nonuniform but unchanged temperature has no residual, and the loads vanish."""
    element = _heatElement()
    T = np.array([10.0, 50.0, 80.0, 20.0])
    P = np.zeros(4)
    K = np.zeros(16)
    element.computeKernels(K, P, T, np.zeros(4), 0.0, 0.0)
    np.testing.assert_array_equal(P, 0.0)
    element.computeKernels(K, P, T, np.zeros(4), 0.0, 1.0)
    assert np.abs(P).max() > 0.0
    PLoad = np.zeros(4)
    element.computeDistributedLoad("heat film", PLoad, np.zeros(16), 1, np.array([7.0, 20.0]), T, 0.0, 0.0)
    np.testing.assert_array_equal(PLoad, 0.0)


class _PointLoad(NodalLoadBase):
    """A load of 2 on the single degree of freedom of one node of the given field."""

    def __init__(self, field):
        self._field = field

    @property
    def field(self):
        return self._field

    @property
    def nodeSet(self):
        return None

    def getCurrentLoad(self, timeStep):
        return np.array([[2.0]])

    def applyAtStepEnd(self, model, loadParameter=None):
        pass


class _OneDofNumbering:
    @staticmethod
    def locateFieldOnNodeSet(field, nodeSet):
        return np.array([0]), np.array([0])


class _OneDofLocations:
    numbering = _OneDofNumbering


@pytest.mark.parametrize(
    "field, timeIncrement, expected",
    [("temperature", 0.0, 0.0), ("temperature", 0.5, -2.0), ("displacement", 0.0, -2.0), ("displacement", 0.5, -2.0)],
)
def test_point_heat_source_supplies_nothing_in_a_zero_time_increment(field, timeIncrement, expected):
    """A point load on a field whose fluxes are rates (a heat flow in W) supplies nothing while no time passes, like
    the distributed and body loads of the transport elements: the zero increment at the beginning of a step would
    otherwise balance it against the capacity alone and add the heat of one unit of time. Forces are not affected."""
    P = np.zeros(1)
    timeStep = TimeStep(0, timeIncrement, timeIncrement, timeIncrement, timeIncrement, timeIncrement)
    _PointLoad(field).assembleLoad(P, None, None, None, timeStep, _OneDofLocations())
    assert P[0] == expected


class _FakeElement:
    def __init__(self, fields):
        self.fields = fields


class _Journal:
    def __init__(self):
        self.errors = []

    def message(self, *args, **kwargs):
        pass

    def errorMessage(self, errorMessage, senderIdentification):
        """The signature of :meth:`edelweissfe.journal.journal.Journal.errorMessage`."""
        self.errors.append((errorMessage, senderIdentification))


@pytest.mark.parametrize(
    "fields, forceVector, accepted",
    [
        ([["displacement"]] * 8, [0.0, 0.0, -9.81], True),
        ([["displacement"]] * 8, [5.0], False),
        ([["displacement", "nonlocal damage"]] * 8, [0.0, -9.81], False),
        ([["temperature"]] * 8, [5.0], True),
        ([["temperature", "relative humidity"]] * 8, [5.0], False),
        ([["temperature", "relative humidity"]] * 8, [5.0, 0.0], True),
    ],
)
def test_body_force_needs_one_entry_per_dimension_or_per_transported_field(fields, forceVector, accepted):
    """A force on an element with a displacement field has one entry per spatial dimension, the volumetric source of
    a transport element one per field: a vector too short for the elements of the set is rejected when the step
    action is built, with a clear message, not deep in the assembly."""
    from edelweissfe.stepactions.bodyforce import StepAction

    elements = [_FakeElement(fields)]
    model = types.SimpleNamespace(domainSize=3)
    if accepted:
        StepAction("bf", elements, np.array(forceVector), model, _Journal())
    else:
        with pytest.raises(Exception, match="force vector has wrong dimension"):
            StepAction("bf", elements, np.array(forceVector), model, _Journal())


def test_body_force_on_an_element_without_reported_fields_needs_one_entry_per_dimension():
    from edelweissfe.stepactions.bodyforce import StepAction

    assert StepAction._requiredForceVectorSize([object()], 2) == 2
    assert StepAction._requiredForceVectorSize([], 3) == 3


def test_body_force_on_the_heat_element_takes_one_heat_source():
    from edelweissfe.stepactions.bodyforce import StepAction

    element = _heatElement()
    StepAction("bf", [element], np.array([5.0]), types.SimpleNamespace(domainSize=2), _Journal())


def test_a_scalar_expression_on_a_vector_node_field_gives_the_intended_message():
    """Node results are ``(nNodes, dim)``: the message reports the last axis rather than failing with an
    ``IndexError``."""
    from edelweissfe.stepactions.setfield import StepAction

    action = StepAction.__new__(StepAction)
    action.fieldOutput = types.SimpleNamespace(getLastResult=lambda: np.zeros((5, 2)))
    action.value = types.SimpleNamespace(type="scalarExpression")
    action.name = "setTemperature"
    action._journal = _Journal()
    with pytest.raises(Exception):
        action._setFromAnalyticalField()
    assert action._journal.errors == [("Cannot map scalar value to 2-dimensional result.", "setTemperature")]
