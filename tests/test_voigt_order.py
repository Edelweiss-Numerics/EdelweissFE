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
"""One Voigt order, Marmot's ``(11, 22, 33, 12, 13, 23)``, from the conversions to the total-Lagrangian element.

A material is handed strains and returns stresses in that order, whether it is a Python or a Marmot material. An
isotropic material cannot tell two shear components apart, so the element is checked with an orthotropic one.
"""

import numpy as np
import pytest

from edelweissfe.config.materiallibrary import getMaterialClass
from edelweissfe.elements.displacementtlelement.element import DisplacementTLElement
from edelweissfe.materials.base.basehypoelasticmaterial import BaseHypoElasticMaterial
from edelweissfe.materials.hyperelasticadvanced.hyperelasticadvancedi2extended import (
    HyperelasticAdvancedI2ExtendedMaterial,
)
from edelweissfe.points.node import Node
from edelweissfe.utils.residualtangentcheck import centralDifferences
from edelweissfe.utils.voigtnotation import (
    doVoigtMatrix,
    doVoigtStrain,
    doVoigtStress,
    undoVoigtMatrix,
    undoVoigtStrain,
    undoVoigtStress,
)

#: A homogeneous displacement gradient with all shear components different.
_H = np.array([[0.010, 0.020, 0.030], [-0.005, -0.010, 0.015], [0.025, 0.004, 0.020]])

#: An orthotropic elasticity matrix in Marmot's Voigt order: the 13 and the 23 shear moduli differ.
_ORTHOTROPIC = np.diag([300.0, 200.0, 100.0, 40.0, 50.0, 60.0])
_ORTHOTROPIC[0, 1] = _ORTHOTROPIC[1, 0] = 30.0
_ORTHOTROPIC[1, 2] = _ORTHOTROPIC[2, 1] = 20.0

#: Marmot's Voigt order, written out here so that the element is checked against it, not against the conversions.
_MARMOT_VOIGT_ORDER = (np.array([0, 1, 2, 0, 0, 1]), np.array([0, 1, 2, 1, 2, 2]))
_ENGINEERING_SHEAR = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])

#: The unit cube.
_CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)


class _LinearOrthotropicMaterial(BaseHypoElasticMaterial):
    """S = C E, with C in Marmot's Voigt order."""

    def __init__(self, materialProperties: np.ndarray):
        self._materialProperties = materialProperties

    def getNumberOfRequiredStateVars(self) -> int:
        return 0

    def assignCurrentStateVars(self, currentStateVars: np.ndarray):
        pass

    def computeStress(self, stress, dStress_dStrain, dStrain, time, dTime):
        stress += _ORTHOTROPIC @ dStrain
        dStress_dStrain[:] = _ORTHOTROPIC

    def getResult(self, result: str) -> float:
        raise KeyError(result)


def test_the_voigt_order_is_marmots():
    tensor = np.array([[11.0, 12.0, 13.0], [12.0, 22.0, 23.0], [13.0, 23.0, 33.0]])
    assert doVoigtStress(3, tensor).tolist() == [11.0, 22.0, 33.0, 12.0, 13.0, 23.0]
    assert doVoigtStrain(3, tensor).tolist() == [11.0, 22.0, 33.0, 24.0, 26.0, 46.0]
    assert doVoigtStress(2, tensor[:2, :2]).tolist() == [11.0, 22.0, 12.0]
    assert doVoigtStrain(2, tensor[:2, :2]).tolist() == [11.0, 22.0, 24.0]


@pytest.mark.parametrize("dim", [2, 3])
def test_the_conversions_invert_each_other(dim):
    rng = np.random.default_rng(1)
    A = rng.random((dim, dim))
    A = A + A.T
    C = rng.random((dim,) * 4)
    C = C + C.transpose(1, 0, 2, 3)
    C = C + C.transpose(0, 1, 3, 2)
    assert np.allclose(undoVoigtStress(dim, doVoigtStress(dim, A)), A)
    assert np.allclose(undoVoigtStrain(dim, doVoigtStrain(dim, A)), A)
    assert np.allclose(undoVoigtMatrix(dim, doVoigtMatrix(dim, C)), C)
    # the matrix maps the strain to the stress as the fourth-order tensor maps the tensors (engineering shears)
    assert np.allclose(
        doVoigtMatrix(dim, C) @ doVoigtStrain(dim, A), doVoigtStress(dim, np.einsum("ijkl,kl->ij", C, A))
    )


def _orthotropicCube():
    element = DisplacementTLElement("C3D8TL", 1)
    element.setNodes([Node(i + 1, c) for i, c in enumerate(_CUBE)])
    element.setMaterial(_LinearOrthotropicMaterial(np.array([])))
    element.initializeElement()
    return element


def _kernels(element, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    P = np.zeros(element.nDof)
    K = np.zeros((element.nDof, element.nDof))
    element.computeKernels(K, P, U, U, np.array([0.0, 0.0]), 1.0)
    return P, K


def test_the_total_lagrangian_element_hands_marmots_voigt_order_to_an_orthotropic_material():
    element = _orthotropicCube()
    F = np.eye(3) + _H
    E = 0.5 * (F.T @ F - np.eye(3))
    strain = E[_MARMOT_VOIGT_ORDER] * _ENGINEERING_SHEAR
    stress = _ORTHOTROPIC @ strain
    S = np.zeros((3, 3))
    S[_MARMOT_VOIGT_ORDER] = stress
    S[_MARMOT_VOIGT_ORDER[::-1]] = stress

    P, _ = _kernels(element, (_CUBE @ _H.T).flatten())
    element.acceptLastState()

    for qp in range(element.getNumberOfQuadraturePoints()):
        assert np.allclose(element.getResultArray("stress", qp), stress, rtol=1e-12, atol=1e-12)
        assert np.allclose(element.getResultArray("strain", qp), strain, rtol=1e-12, atol=1e-14)
    # homogeneous state: f_a = int dN_a/dX dV . (F S)^T, and on the unit cube int dN_a/dX_J dV = (2 X_aJ - 1) / 4
    integratedGradients = (2 * _CUBE - 1) / 4
    assert np.allclose(P, (integratedGradients @ (F @ S).T).flatten(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("elementType", ["C3D8TL", "CPE4TL", "CPS4TL"])
def test_the_total_lagrangian_tangent_is_the_derivative_of_the_residual(elementType):
    """Covers the B operator and the geometric stiffness against the residual; in 2D the shear stress S12 sits at
    Voigt slot 3 of the element's stress vector, both for plane strain and plane stress."""

    if elementType == "C3D8TL":

        def newElement():
            return _orthotropicCube()

        U = (_CUBE @ _H.T).flatten()
    else:
        square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)

        def newElement():
            element = DisplacementTLElement(elementType, 1)
            element.setNodes([Node(i + 1, c) for i, c in enumerate(square)])
            element.setProperties(np.array([1.0]))
            element.setMaterial(getMaterialClass("linearelastic", "edelweiss")(np.array([1000.0, 0.3])))
            element.initializeElement()
            return element

        U = (square @ _H[:2, :2].T).flatten() + 0.01 * np.array([0, 0, 1, -2, 3, 1, -1, 2])

    # a fresh element for every evaluation: the residual of the first increment is a function of U alone
    _, K = _kernels(newElement(), U)
    K_fd = centralDifferences(lambda u: _kernels(newElement(), u)[0], U, h=1e-7)
    assert np.allclose(K, K_fd, rtol=1e-6, atol=1e-6 * np.abs(K).max())


@pytest.mark.parametrize(
    "energy, differentiation",
    [
        # without C in the energy, the material differentiates with num_dual, with its own 9-component C
        ("mu/2 * (I1/J**(2/3) - 3) + K/8 * (J**2 + 1/J**2 - 2)", "num_dual"),
        ("mu/2 * (I1/J**(2/3) - 3) + K/8 * (J**2 + 1/J**2 - 2) + 0 * C[0, 0]", "autograd"),
    ],
)
def test_the_automatically_differentiated_material_returns_the_kirchhoff_stress_in_marmots_order(
    energy, differentiation
):
    """A compressible neo-Hooke energy, whose Kirchhoff stress is known in closed form, under a deformation with all
    shear components different."""

    pytest.importorskip(differentiation)
    mu, K = 80.0, 100.0
    material = HyperelasticAdvancedI2ExtendedMaterial({"psi_e": energy, "mu": mu, "K": K})
    material.assignCurrentStateVars(np.zeros(1))
    F = np.eye(3) + _H
    stress = np.zeros(6)
    material.computeKirchhoff(stress, np.zeros((3, 3, 3, 3)), F, np.array([0.0, 0.0]), 1.0)

    J = np.linalg.det(F)
    b = F @ F.T
    tau = mu * J ** (-2 / 3) * (b - np.trace(b) / 3 * np.eye(3)) + K / 4 * (J**2 - J**-2) * np.eye(3)
    assert np.allclose(stress, tau[_MARMOT_VOIGT_ORDER], rtol=1e-10, atol=1e-10)
