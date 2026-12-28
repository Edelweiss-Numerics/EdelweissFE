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
"""The compiled inner loop of :mod:`edelweissfe.numerics.chunkwiseassembly`."""

cimport cython
cimport numpy as cnp
from libc.stdint cimport int32_t

cnp.import_array()


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def addAtDofs(
    cnp.ndarray vectors not None,
    cnp.ndarray dofs not None,
    cnp.ndarray values not None,
    cnp.ndarray isPartReached not None,
    Py_ssize_t dofsPerPart,
):
    """Add the values of one entity to several vectors at its degrees of freedom, also where a degree of freedom occurs
    more than once, and mark the parts of the vectors they lie in. In NumPy::

        np.add.at(vectors, (slice(None), dofs), values)
        isPartReached[dofs // dofsPerPart] = True

    Compiled because it is called once per entity, from many threads at once: it releases the GIL, and reads the arrays
    through their pointers, since making a typed memory view of each in every call would take longer than the additions.

    Parameters
    ----------
    vectors
        The vectors, one per row; C-contiguous, of doubles.
    dofs
        The degrees of freedom of the entity, as :class:`~edelweissfe.numerics.doflocations.DofLocations` locates them:
        contiguous, 32 bit integers. They are not checked against the length of the vectors.
    values
        The values, one row per vector and one column per degree of freedom; C-contiguous, of doubles.
    isPartReached
        One truth value per part of the vectors; contiguous.
    dofsPerPart
        The number of degrees of freedom of a part.
    """

    if not (
        cnp.PyArray_TYPE(vectors) == cnp.NPY_DOUBLE and vectors.ndim == 2 and cnp.PyArray_IS_C_CONTIGUOUS(vectors)
        and cnp.PyArray_TYPE(values) == cnp.NPY_DOUBLE and values.ndim == 2 and cnp.PyArray_IS_C_CONTIGUOUS(values)
        and cnp.PyArray_TYPE(dofs) == cnp.NPY_INT32 and dofs.ndim == 1 and cnp.PyArray_IS_C_CONTIGUOUS(dofs)
        and cnp.PyArray_TYPE(isPartReached) == cnp.NPY_BOOL and cnp.PyArray_IS_C_CONTIGUOUS(isPartReached)
    ):
        raise TypeError(
            "addAtDofs: contiguous arrays of doubles, and of 32 bit integers for the degrees of freedom, only."
        )
    if values.shape[0] != vectors.shape[0] or values.shape[1] != dofs.shape[0]:
        raise ValueError("addAtDofs: one row of values per vector, one column per degree of freedom.")
    if isPartReached.size * dofsPerPart < vectors.shape[1]:
        raise ValueError("addAtDofs: the parts do not cover the vectors.")

    cdef double* vectors_ = <double*> cnp.PyArray_DATA(vectors)
    cdef const int32_t* dofs_ = <const int32_t*> cnp.PyArray_DATA(dofs)
    cdef const double* values_ = <const double*> cnp.PyArray_DATA(values)
    cdef Py_ssize_t nVectors = vectors.shape[0], nDof = vectors.shape[1], nDofsOfEntity = dofs.shape[0]
    cdef cnp.npy_bool* isPartReached_ = <cnp.npy_bool*> cnp.PyArray_DATA(isPartReached)
    cdef Py_ssize_t v, i

    with nogil:
        for i in range(nDofsOfEntity):
            isPartReached_[dofs_[i] // dofsPerPart] = 1
        for v in range(nVectors):
            for i in range(nDofsOfEntity):
                vectors_[v * nDof + dofs_[i]] += values_[v * nDofsOfEntity + i]
