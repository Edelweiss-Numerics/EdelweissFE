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
r"""Assemble what many independent entities contribute to vectors of the degrees of freedom, chunk by chunk.

The assembly of a vector is the sum over the entities

.. math::

    \boldsymbol{P} = \sum_e \boldsymbol{A}_e^T \boldsymbol{p}_e ,

in which :math:`\boldsymbol{A}_e^T` adds the contribution :math:`\boldsymbol{p}_e` of entity :math:`e` at its degrees of
freedom. Two threads must not add to the same vector at the same time. So the entities are cut into chunks (a chunk:
consecutive entities one thread handles in one go), and the sum is taken in two steps:

1. Every chunk sums its entities into vectors of its own.
2. The sums of the chunks are added. Here the threads share the work by parts of the vectors: each thread adds the sums of
   all chunks for its part.

This is made for entities that couple many nodes, such as the particles of a meshfree model: in 3D, a particle reaches
some hundred kernel functions. A :class:`~edelweissfe.numerics.scatterdofvector.ScatterDofVector`, which keeps the
contribution of every entity until all are computed, then holds a hundred times the numbers of the vector it is summed
into. Here the contribution of an entity only passes through a buffer of the size of one entity.

The chunks are consecutive and their sums are added in their order, so the result is the same in every run with the same
number of threads; with another number of threads, the sums are formed in another order, and differ by round-off.
"""

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import numpy as np

from edelweissfe.numerics.addatdofs import addAtDofs

if TYPE_CHECKING:
    from edelweissfe.numerics.doflocations import DofLocations
    from edelweissfe.numerics.dofvector import DofVector


#: The sums of the chunks are added in parts of the vectors of this many degrees of freedom: a part of every sum fits into
#: the cache of a core.
DOFS_PER_PART = 1024


def assembleChunkByChunk(
    entities: list,
    locations: "DofLocations",
    nVectors: int,
    computeContributions: Callable[[Iterator], None],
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
        The loop over the entities of one chunk, called once per chunk. It is given what it loops over: every entity with
        its degrees of freedom and an array of zeros, one row per vector and one column per degree of freedom of the
        entity, to which it adds the contributions of the entity::

            def computeContributions(entitiesOfChunk):
                for entity, dofs, (force, momentum) in entitiesOfChunk:
                    entity.computeForce(force)
                    entity.computeMomentum(momentum)

    forEachChunk
        The solver's loop over chunks of independent entities
        (:meth:`~edelweissfe.solvers.base.nonlinearsolverbase.NonlinearSolverBase.forEachChunk`).

    Returns
    -------
    list[DofVector]
        The vectors, wrapped with the locations.
    """

    nDof = locations.numbering.nDof

    nParts = nDof // DOFS_PER_PART + 1

    def sumOfChunk(chunk) -> tuple[np.ndarray, np.ndarray]:
        dofsOfEntities = locations.ofEntities(chunk)
        # A chunk reaches a few parts of the vectors only. The others cost nothing: the operating system hands out the
        # memory of np.zeros where it is first used.
        sumsOfChunk = np.zeros((nVectors, nDof))
        isPartReached = np.zeros(nParts, dtype=bool)
        computeContributions(_entitiesWithTheirContributions(chunk, dofsOfEntities, sumsOfChunk, isPartReached))
        return isPartReached, sumsOfChunk

    resultsOfChunks = forEachChunk(entities, sumOfChunk)
    if not isinstance(resultsOfChunks, list):
        raise TypeError("assembleChunkByChunk: forEachChunk must return the list of what its chunks returned.")

    vectors = [locations.constructDofVector() for _ in range(nVectors)]
    chunksReachingPart = np.array([isPartReached for isPartReached, _ in resultsOfChunks]).T.reshape((nParts, -1))

    def addSumsOfChunks(parts):
        targets = [vector.view(np.ndarray) for vector in vectors]
        sumsOfChunks = [sumsOfChunk.view() for _, sumsOfChunk in resultsOfChunks]
        for part in parts:
            first, end = part * DOFS_PER_PART, (part + 1) * DOFS_PER_PART
            for chunk in np.flatnonzero(chunksReachingPart[part]):
                for target, sumOfVector in zip(targets, sumsOfChunks[chunk][:, first:end]):
                    target[first:end] += sumOfVector

    # now the parallel loop runs over the parts of the vectors, not over the entities
    forEachChunk(range(nParts), addSumsOfChunks)

    return vectors


def _entitiesWithTheirContributions(
    entities: list, dofsOfEntities: list[np.ndarray], sums: np.ndarray, isPartReached: np.ndarray
) -> Iterator[tuple[object, np.ndarray, np.ndarray]]:
    """Loop over the entities of a chunk: hand out each with its degrees of freedom and an array of zeros for its
    contributions, and add what the loop wrote into this array to the sums before the next entity.

    Parameters
    ----------
    entities
        The entities of the chunk.
    dofsOfEntities
        The degrees of freedom of each.
    sums
        The vectors the chunk sums into, one per row.
    isPartReached
        For each part of the vectors, whether an entity has a degree of freedom in it; set here.

    Yields
    ------
    tuple[object, numpy.ndarray, numpy.ndarray]
        The entity, its degrees of freedom and the array for its contributions, one row per vector. The next entity uses
        the memory of this array again.
    """

    nVectors = len(sums)
    buffer = np.empty(nVectors * max((len(dofs) for dofs in dofsOfEntities), default=0))

    for entity, dofs in zip(entities, dofsOfEntities):
        contributions = buffer[: nVectors * len(dofs)].reshape((nVectors, len(dofs)))
        contributions.fill(0.0)
        yield entity, dofs, contributions
        addAtDofs(sums, dofs, contributions, isPartReached, DOFS_PER_PART)
