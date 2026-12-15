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
from libc.stdint cimport int32_t, int64_t

cnp.import_array()

ctypedef fused Index:
    int32_t
    int64_t


@cython.boundscheck(False)
@cython.wraparound(False)
def addAtDofs(
    cnp.ndarray vectors not None,
    cnp.ndarray dofs not None,
    cnp.ndarray values not None,
    cnp.ndarray rangeOfDofs not None,
):
    """Add the values of one entity to several vectors at its degrees of freedom:
    ``vectors[v, dofs[i]] += values[v, i]``, also where a degree of freedom occurs more than once. Releases the GIL.

    Called once per entity and increment from many threads: the arrays are read through their pointers. Typed memory
    views would be made anew in every call, and the choice between the index types at the call refers to objects all
    threads share; with free-threaded Python, the threads then wait for each other longer than they compute.

    Parameters
    ----------
    vectors
        The vectors, one per row; C-contiguous, of doubles.
    dofs
        The indices of the entity's degrees of freedom in the vectors, 32 or 64 bit integers, contiguous; not checked
        against their length.
    values
        The values, one row per vector, C-contiguous, of doubles; a row may be longer than ``dofs``, the rest is not
        read.
    rangeOfDofs
        The first degree of freedom anything was added to, and one past the last, of type ``numpy.intp``; widened to
        hold ``dofs``.
    """

    if not (
        cnp.PyArray_TYPE(vectors) == cnp.NPY_DOUBLE
        and vectors.ndim == 2 and cnp.PyArray_IS_C_CONTIGUOUS(vectors)
        and cnp.PyArray_TYPE(values) == cnp.NPY_DOUBLE and values.ndim == 2 and cnp.PyArray_IS_C_CONTIGUOUS(values)
        and cnp.PyArray_TYPE(rangeOfDofs) == cnp.NPY_INTP and rangeOfDofs.ndim == 1 and rangeOfDofs.shape[0] == 2
        and dofs.ndim == 1 and cnp.PyArray_IS_C_CONTIGUOUS(dofs)
    ):
        raise TypeError("addAtDofs: contiguous arrays of doubles, and of integers for the degrees of freedom, only.")
    if values.shape[0] != vectors.shape[0] or values.shape[1] < dofs.shape[0]:
        raise ValueError("addAtDofs: one row of values per vector, at least as long as the degrees of freedom.")

    cdef double* vectors_ = <double*> cnp.PyArray_DATA(vectors)
    cdef const double* values_ = <const double*> cnp.PyArray_DATA(values)
    cdef Py_ssize_t* range_ = <Py_ssize_t*> cnp.PyArray_DATA(rangeOfDofs)
    cdef Py_ssize_t nVectors = vectors.shape[0], nDof = vectors.shape[1], nValues = values.shape[1]
    cdef Py_ssize_t nDofs = dofs.shape[0]
    cdef const void* dofs_ = cnp.PyArray_DATA(dofs)
    cdef int kind = cnp.PyArray_TYPE(dofs)

    if kind == cnp.NPY_INT32:
        with nogil:
            addValues(vectors_, nVectors, nDof, <const int32_t*> dofs_, nDofs, values_, nValues, range_)
    elif kind == cnp.NPY_INT64:
        with nogil:
            addValues(vectors_, nVectors, nDof, <const int64_t*> dofs_, nDofs, values_, nValues, range_)
    else:
        raise TypeError("addAtDofs: the degrees of freedom must be 32 or 64 bit integers.")


cdef void addValues(
    double* vectors,
    Py_ssize_t nVectors,
    Py_ssize_t nDof,
    const Index* dofs,
    Py_ssize_t nDofs,
    const double* values,
    Py_ssize_t nValues,
    Py_ssize_t* rangeOfDofs,
) noexcept nogil:
    """The loops of :func:`addAtDofs`."""

    cdef Py_ssize_t v, i
    cdef Py_ssize_t first = rangeOfDofs[0], end = rangeOfDofs[1]

    for i in range(nDofs):
        if dofs[i] < first:
            first = dofs[i]
        if dofs[i] >= end:
            end = dofs[i] + 1
    rangeOfDofs[0], rangeOfDofs[1] = first, end

    for v in range(nVectors):
        for i in range(nDofs):
            vectors[v * nDof + dofs[i]] += values[v * nValues + i]
