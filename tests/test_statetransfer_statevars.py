"""Locating and scaling the named state variables of an element (``adaptivity/statetransfer/base.py``)."""

import numpy as np
import pytest

from edelweissfe.adaptivity.statetransfer.base import (
    EXTENSIVE_STATE_VARS,
    STRAIN_ENERGIES,
    locateStateVars,
    scaleExtensiveStateVars,
)


class _Element:
    """A stand-in with two quadrature points of five state variables each: the stress (2), the elastic strain energy
    and the dissipation; ``slices`` None: it exposes no named state variables."""

    def __init__(self, slices):
        self.slices = slices
        self.state = np.arange(1.0, 11.0)
        self.writes = 0

    def getStateVarSlice(self, name):
        if self.slices is None:
            raise NotImplementedError
        if name not in self.slices:
            raise ValueError(name)
        return self.slices[name]

    def getStateVars(self):
        return self.state.copy()

    def setStateVars(self, values):
        self.state = np.asarray(values).copy()
        self.writes += 1

    def getNumberOfQuadraturePoints(self):
        return 2


_SLICES = {"stress": (0, 2), "elastic strain energy": (2, 1), "dissipation": (4, 1)}


def test_the_state_variables_an_element_carries_are_located_in_the_order_asked():
    assert locateStateVars(_Element(_SLICES), STRAIN_ENERGIES) == [(2, 1)]
    assert locateStateVars(_Element(_SLICES), ("dissipation", "stress")) == [(4, 1), (0, 2)]
    assert locateStateVars(_Element(None), EXTENSIVE_STATE_VARS) == []


def test_only_the_extensive_state_variables_are_scaled():
    element = _Element(_SLICES)

    scaleExtensiveStateVars(element, 0.25)

    expected = np.arange(1.0, 11.0).reshape(2, 5)
    expected[:, [2, 4]] *= 0.25
    np.testing.assert_array_equal(element.state, expected.ravel())


@pytest.mark.parametrize("slices", [None, {"stress": (0, 2)}])
def test_an_element_without_extensive_state_variables_is_left_alone(slices):
    element = _Element(slices)

    scaleExtensiveStateVars(element, 0.25)

    np.testing.assert_array_equal(element.state, np.arange(1.0, 11.0))
    assert element.writes == 0
