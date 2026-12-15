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
"""Assemble what many independent entities contribute to vectors of the degrees of freedom, chunk by chunk.

An entity such as a particle of a meshfree model couples many nodes, and many entities share each node: in 3D, a particle
reaches some hundred kernel functions. A :class:`~edelweissfe.numerics.scatterdofvector.ScatterDofVector`, which keeps
the contribution of every entity until all are computed and sums them afterwards in one thread, then holds a hundred
times the numbers of the vector it is summed into. Here every chunk of entities sums into vectors of its own right after
each entity is computed, and the vectors of the chunks are added at the end, also in parallel. The contribution of an
entity only passes through a buffer of the size of one entity.

The chunks are consecutive and their sums are added in their order, so the result is the same in every run with the same
number of threads; with another number of threads, the sums are formed in another order, and differ by round-off.
"""

from typing import TYPE_CHECKING, Callable

import numpy as np

from edelweissfe.numerics.addatdofs import addAtDofs

if TYPE_CHECKING:
    from edelweissfe.numerics.doflocations import DofLocations
    from edelweissfe.numerics.dofvector import DofVector


#: The sums of the chunks are added in parts of the vectors of this many degrees of freedom: a part of every sum fits into
#: the cache of a core.
DOFS_PER_PART = 4096


def assembleChunkByChunk(
    entities: list,
    locations: "DofLocations",
    nVectors: int,
    computeContributions: Callable,
    forEachChunk: Callable[[list, Callable], list],
) -> list["DofVector"]:
    """Assemble ``nVectors`` vectors of the degrees of freedom from the contributions of the entities.

    Parameters
    ----------
    entities
        The entities, independent of each other.
    locations
        The locations of the entities in the numbering of the degrees of freedom.
    nVectors
        How many vectors the entities contribute to, e.g. two for a force and a momentum.
    computeContributions
        ``computeContributions(entity, *contributions)`` adds the entity's contribution to each vector to the array for
        that vector, which holds zeros, one value per degree of freedom of the entity.
    forEachChunk
        The solver's loop over chunks of independent entities
        (:meth:`~edelweissfe.solvers.base.nonlinearsolverbase.NonlinearSolverBase.forEachChunk`).

    Returns
    -------
    list[DofVector]
        The vectors, wrapped with the locations.
    """

    ofEntity = locations.ofEntity
    nDof = locations.numbering.nDof

    def sumOfChunk(chunk) -> tuple[int, int, np.ndarray]:
        dofsOfEntities = [ofEntity[entity] for entity in chunk]
        # Memory the sum never touches costs nothing: np.zeros has the operating system hand it out on first use.
        sums = np.zeros((nVectors, nDof))
        rangeOfDofs = np.array([nDof, 0], dtype=np.intp)
        buffer = np.empty((nVectors, max((len(dofs) for dofs in dofsOfEntities), default=0)))
        for entity, dofs in zip(chunk, dofsOfEntities):
            contributions = buffer[:, : len(dofs)]
            contributions[:] = 0.0
            computeContributions(entity, *contributions)
            addAtDofs(sums, dofs, buffer, rangeOfDofs)
        return *rangeOfDofs.tolist(), sums

    sumsOfChunks = forEachChunk(entities, sumOfChunk)
    if not isinstance(sumsOfChunks, list):
        raise TypeError("assembleChunkByChunk: forEachChunk must return the list of what its chunks returned.")

    vectors = [locations.constructDofVector() for _ in range(nVectors)]
    targets = [vector.asPlainArray() for vector in vectors]

    def addSumsOfChunks(partsOfTheVectors):
        for firstOfPart in partsOfTheVectors:
            for first, end, sums in sumsOfChunks:
                # only where the chunk added something: the rest is zero, and reading it would have the operating system
                # hand out the memory the sum never touched
                part = slice(max(first, firstOfPart), min(end, firstOfPart + DOFS_PER_PART))
                if part.start < part.stop:
                    for target, sumOfVector in zip(targets, sums):
                        target[part] += sumOfVector[part]

    forEachChunk(list(range(0, nDof, DOFS_PER_PART)), addSumsOfChunks)

    return vectors
