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
from libc.stdint cimport int32_t, int64_t

ctypedef fused Index:
    int32_t
    int64_t


@cython.boundscheck(False)
@cython.wraparound(False)
def addAtDofs(double[:, ::1] vectors, const Index[::1] dofs, const double[:, ::1] values):
    """Add the values of one entity to several vectors at its degrees of freedom:
    ``vectors[v, dofs[i]] += values[v, i]``, also where a degree of freedom occurs more than once. Releases the GIL.

    Parameters
    ----------
    vectors
        The vectors, one per row.
    dofs
        The indices of the entity's degrees of freedom in the vectors; not checked against their length.
    values
        The values, one row per vector; a row may be longer than ``dofs``, the rest is not read.
    """

    cdef Py_ssize_t v, i
    cdef Py_ssize_t nVectors = vectors.shape[0], nDofs = dofs.shape[0]

    if values.shape[0] != nVectors or values.shape[1] < nDofs:
        raise ValueError("addAtDofs: one row of values per vector, at least as long as the degrees of freedom.")

    with nogil:
        for v in range(nVectors):
            for i in range(nDofs):
                vectors[v, dofs[i]] += values[v, i]
