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
#  Alexander Dummer alexander.dummer@uibk.ac.at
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


import numpy as np

from edelweissfe.numerics.doflocations import DofLocations
from edelweissfe.numerics.dofvector import DofVector
from edelweissfe.numerics.parallelizationutilities import (
    chunked_iterable,
    getNumberOfWorkerThreads,
    mapChunksOnWorkers,
    mapTasksInParallel,
)
from edelweissfe.numerics.scatterdofvector import (
    ScatterDofVector,
    ScatterDofVectorTemplate,
)
from edelweissfe.numerics.systemmatrixassembly import SystemMatrixAssembly
from edelweissfe.timesteppers.timestep import TimeStep


def computeElementsInParallel(
    elements: list,
    Un1: DofVector,
    dU: DofVector,
    P: DofVector,
    K: SystemMatrixAssembly,
    F: DofVector,
    timeStep: TimeStep,
) -> tuple[DofVector, SystemMatrixAssembly, DofVector]:
    """
    Compute the elements in parallel for quasi-static anlysis.

    The elements are anything that contributes like an element (a block of the system matrix and a part of the
    internal forces, see :meth:`~edelweissfe.elements.base.baseelement.BaseElement.computeKernels`) and is located in
    the DofVector: the finite elements, and the cells and particles of a meshfree model alike (see
    :attr:`~edelweissfe.models.discretesystem.DiscreteSystem.elements`). Every element writes its forces
    into its own part of a scatter vector, and every worker thread writes the tangents of its elements through blocks of
    its own (:meth:`~edelweissfe.numerics.systemmatrixassembly.SystemMatrixAssembly.blocksOfWorker`). Each worker
    handles a fixed share of the elements in a fixed order (see
    :func:`~edelweissfe.numerics.parallelizationutilities.mapChunksOnWorkers`), so that no two threads write through
    the same blocks at the same time. On the VIJ path every block is a slice of its own, and the assembled matrix does
    not depend on the timing of the threads; on the direct path the workers add their blocks to the shared entries of
    the CSR matrix atomically, in an order set by their timing, so the matrix agrees from run to run to round-off (see
    :ref:`system-matrix-assembly`).

    Parameters
    ----------
    elements : list
        The elements to compute.
    Un1 : DofVector
        The displacement vector.
    dU : DofVector
        The displacement increment vector.
    P : DofVector
        The internal force vector.
    K : SystemMatrixAssembly
        The stiffness matrix being assembled; one worker per thread.
    F : DofVector
        The flux vector.
    timeStep : TimeStep
        The time step.

    Returns
    -------
    P : DofVector
        The internal force vector.
    K : SystemMatrixAssembly
        The stiffness matrix being assembled.
    F : DofVector
        The flux vector.
    """

    scatter_P = (
        P.createScatterVector()
    )  # make a scatter vector; which gives 1) contiguous memory access and 2) thread safety

    time = timeStep.totalTime
    dT = timeStep.timeIncrement

    # One chunk of elements per call, to keep the dispatch overhead negligible.
    def computeElementsOfWorker(worker, elementChunk):
        blocks = K.blocksOfWorker(worker)
        for element in elementChunk:
            Pe = scatter_P[element]
            Ue = Un1[element]
            dUe = dU[element]
            Ke = blocks[element]
            element.computeKernels(Ke, Pe, Ue, dUe, time, dT)
        blocks.flush()

    mapChunksOnWorkers(elements, computeElementsOfWorker, K.numberOfWorkers)

    scatter_P.assembleInto(P)
    scatter_P.assembleInto(F, absolute=True)

    return P, K, F


#: How many chunks of elements each thread is handed in the explicit element loop, so that the
#: executor can balance unequal chunks dynamically; see :func:`computeElementsInParallelForExplicit`.
_chunksPerThread = 16


#: Single-entry cache of the per-chunk gather plan; see :func:`_chunkedGatherPlan`. It holds
#: references to the mappings it was built for, which keeps identity comparison against them sound.
_gatherPlanCache = None


def _chunkedGatherPlan(
    elements: list, locations: DofLocations, chunkSize: int
) -> tuple[ScatterDofVectorTemplate, list]:
    """Build, or reuse, the layout of the scatter buffer of the elements and the flat gather index plan for one chunking
    of them.

    The layout is that of the elements alone, not the one of all located entities
    (:attr:`~edelweissfe.numerics.doflocations.DofLocations.scatterTemplate`): in a model with particles, whose kernel
    functions change as they move, that one would have to be made anew in every increment, which costs more than
    computing the elements.

    Each chunk gets the concatenation of its elements' DOF indices, the offsets at which each
    element's slice begins, and the positions its elements occupy in the scatter buffer -- so a
    worker can gather the whole chunk with one fancy-index, hand out views into the gathered
    buffers, and write the chunk's forces back with one fancy-index.

    The plan is only valid for the element set and DOF layout it was built from. h-adaptivity
    rebuilds the discrete system on every topology change, and a change of the connectivity makes new locations
    (locations are never changed), so identity of the locations is what detects a stale plan. The element count and
    chunk size are compared as well: those would catch a rebuild that somehow preserved the objects, and a stale plan
    here would silently gather the wrong degrees of freedom rather than fail.

    Parameters
    ----------
    elements
        The elements to compute, in the order they will be chunked.
    locations
        The locations of the entities, the plan is built against.
    chunkSize
        Number of elements per chunk.

    Returns
    -------
    tuple[ScatterDofVectorTemplate, list]
        The layout of the scatter buffer the forces are written to, and one
        ``(chunkElements, flatIndices, offsets, scatterIndices)`` tuple per chunk.
    """

    global _gatherPlanCache

    # Read the global once: under PYTHON_GIL=0 another thread may replace it between check and use.
    # The tuple is replaced atomically, so one read is a consistent snapshot.
    cached = _gatherPlanCache

    if cached is not None:
        cachedLocations, cachedChunkSize, nCachedElements, cachedPlan, cachedElements, cachedTemplate = cached
        if (
            cachedLocations is locations
            and cachedChunkSize == chunkSize
            and nCachedElements == len(elements)
            # The plan stores the chunked elements, so an equal-length different collection must miss.
            and cachedElements is elements
        ):
            return cachedTemplate, cachedPlan

    scatterTemplate = ScatterDofVectorTemplate(
        {element: locations[element] for element in elements}, locations.numbering.nDof
    )
    plan = []
    for chunk in chunked_iterable(elements, chunkSize):
        indicesPerElement = [locations[element] for element in chunk]
        offsets = np.zeros(len(chunk) + 1, dtype=np.intp)
        np.cumsum([len(indices) for indices in indicesPerElement], out=offsets[1:])

        # The chunk's slots in the scatter buffer, in the order of its own force buffer.
        scatterSlots = [scatterTemplate.offsetMap[element] for element in chunk]
        scatterIndices = np.concatenate([np.arange(offset, offset + size) for offset, size in scatterSlots])

        plan.append((chunk, np.concatenate(indicesPerElement), offsets, scatterIndices))

    _gatherPlanCache = (locations, chunkSize, len(elements), plan, elements, scatterTemplate)
    return scatterTemplate, plan


def computeElementsInParallelForExplicit(
    elements: list, Un1: DofVector, dU: DofVector, P: DofVector, timeStep: TimeStep
) -> tuple[DofVector, float]:
    """Evaluate the explicit element kernels across the available threads.

    Every chunk of elements works on buffers of its own: the gathered solution and increment, and
    a force buffer its elements write into, which reaches the shared scatter buffer in one indexed
    assignment once the chunk is done. Nothing shared is touched per element, which is what lets
    the loop scale with the GIL disabled; see :func:`_chunkedGatherPlan`.

    Parameters
    ----------
    elements
        The elements to compute.
    Un1
        The solution vector.
    dU
        The solution increment vector.
    P
        The internal force vector, assembled into.
    timeStep
        The time step.

    Returns
    -------
    tuple[DofVector, float]
        The assembled internal force vector, and the summed internal energy.
    """

    time = timeStep.totalTime
    dT = timeStep.timeIncrement

    # One index plan serves both vectors only if they share the same locations.
    if dU.locations is not Un1.locations:
        raise ValueError(
            "The solution and increment vectors are wrapped with different locations, so a shared "
            "gather plan cannot be used for both."
        )

    # Plain ndarray views, so the gather bypasses the DofVector entity lookup.
    Un1_plain = Un1.asPlainArray()
    dU_plain = dU.asPlainArray()

    numThreads = getNumberOfWorkerThreads()

    # Many small chunks per thread for load balancing: inelastic elements (e.g. at a damage front) are
    # more expensive and adjacent in element order.
    chunk_size = (
        max(1, len(elements) // (numThreads * _chunksPerThread)) if numThreads > 1 else min(len(elements), 4000)
    )
    scatterTemplate, plan = _chunkedGatherPlan(elements, Un1.locations, chunk_size)
    scatter_P = ScatterDofVector(scatterTemplate, P.locations)

    def compute_chunk(plannedChunk) -> float:
        chunkElements, flatIndices, offsets, scatterIndices = plannedChunk

        # One gather per chunk; the elements take views into these buffers.
        gatheredU = Un1_plain[flatIndices]
        gatheredDU = dU_plain[flatIndices]

        # The chunk's own force buffer: per-element views into the shared scatter buffer would make
        # all threads contend on its reference count under PYTHON_GIL=0.
        Pe = np.zeros(offsets[-1])

        chunk_psi = 0.0
        for position, element in enumerate(chunkElements):
            begin = offsets[position]
            end = offsets[position + 1]

            element.computeKernelsExplicit(Pe[begin:end], gatheredU[begin:end], gatheredDU[begin:end], time, dT)
            chunk_psi += element.computeInternalEnergy()

        # Each element owns its slot in the scatter buffer, so this assigns rather than accumulates.
        scatter_P[scatterIndices] = Pe

        return chunk_psi

    if numThreads == 1:
        # avoid ThreadPoolExecutor/task dispatch overhead when there is nothing to parallelize
        psi_total = sum(compute_chunk(plannedChunk) for plannedChunk in plan)
    else:
        psi_total = sum(mapTasksInParallel(compute_chunk, plan, numThreads))

    scatter_P.assembleInto(P)

    return P, psi_total
