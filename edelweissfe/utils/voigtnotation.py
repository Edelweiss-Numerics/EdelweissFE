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
#  Daniel Reitmair daniel.reitmair@uibk.ac.at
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

"""Conversions between symmetric second- and fourth-order tensors and their Voigt notation.

There is one Voigt order, Marmot's: ``(11, 22, 33, 12, 13, 23)`` in 3D and ``(11, 22, 12)`` in 2D. The small-strain
B operator, the total-Lagrangian element, the Python materials and the Marmot materials all use it, and so does the
``stress``/``strain`` output of the displacement elements. Strains carry the engineering shear strains
(``2 e12``), stresses the plain components.
"""

import numpy as np

#: The tensor indices ``(i, j)`` of each Voigt component, by dimension.
voigtComponents = {
    2: (np.array([0, 1, 0]), np.array([0, 1, 1])),
    3: (np.array([0, 1, 2, 0, 0, 1]), np.array([0, 1, 2, 1, 2, 2])),
}

#: The Voigt component of each tensor index pair ``(i, j)``, by dimension.
voigtIndexOfTensorComponent = {
    2: np.array([[0, 2], [2, 1]]),
    3: np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]]),
}


def doVoigtStrain(dim, e):
    """Put strain symmetric values into voigt form.

    Parameters
    ----------
    dim
        Dimension of the model.
    e
        Strain in matrix form to be put into voigt form.

    Returns
    -------
    np.ndarray
        The strain in Voigt notation for the corresponding dimension, with engineering shear strains."""

    # the order of the stress, with the shear components doubled
    eVoigt = doVoigtStress(dim, e)
    eVoigt[dim:] *= 2
    return eVoigt


def undoVoigtStrain(dim, e):
    """Put strain symmetric values into matrix form.

    Parameters
    ----------
    dim
        Dimension of the model.
    e
        Strain in voigt form, with engineering shear strains, to be put into matrix form.

    Returns
    -------
    np.ndarray
        The strain in matrix notation for the corresponding dimension."""

    # a copy: halving the engineering shear strains must not change the caller's array
    e = np.array(e, dtype=float)
    e[dim:] /= 2
    return undoVoigtStress(dim, e)


def doVoigtStress(dim, s):
    """Put stress symmetric values into voigt form.

    Parameters
    ----------
    dim
        Dimension of the model.
    s
        Stress in matrix form to be put into voigt form.

    Returns
    -------
    np.ndarray
        The stress in Voigt notation for the corresponding dimension."""

    i, j = voigtComponents[dim]
    return np.asarray(s)[i, j]


def undoVoigtStress(dim, s):
    """Put stress symmetric values into matrix form.

    Parameters
    ----------
    dim
        Dimension of the model.
    s
        Stress in voigt form to be put into matrix form.

    Returns
    -------
    np.ndarray
        The stress in matrix notation for the corresponding dimension."""

    return np.asarray(s)[voigtIndexOfTensorComponent[dim]]


def doVoigtMatrix(dim, C):
    """Put the material tangent moduli into voigt form.

    Parameters
    ----------
    dim
        Dimension of the model.
    C
        4D-Matrix to be put into 2D-matrix.

    Returns
    -------
    np.ndarray
        The tangent modulus in Voigt notation for the corresponding dimension."""

    i, j = voigtComponents[dim]
    return np.asarray(C)[i[:, None], j[:, None], i[None, :], j[None, :]]


def undoVoigtMatrix(dim, C):
    """Put the material tangent moduli into matrix form.

    Parameters
    ----------
    dim
        Dimension of the model.
    C
        2D-Matrix to be put into 4D-matrix.

    Returns
    -------
    np.ndarray
        The tangent modulus as a fourth-order tensor for the corresponding dimension."""

    index = voigtIndexOfTensorComponent[dim]
    return np.asarray(C)[index[:, :, None, None], index[None, None, :, :]]
