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

import concurrent.futures
import itertools
import os
import queue
import sys
import threading
from collections.abc import Sequence

_threadPools = {}
_threadPoolsLock = threading.Lock()


def isFreeThreadingSupported() -> bool:
    """Check if free threading is supported in the current build of EdelweissFE.

    Free threading allows for parallel computations using multiple threads.
    This function checks if the current build of EdelweissFE supports this feature.

    Returns:
        bool: True if free threading is supported and the GIL is disabled, False otherwise.
    """
    res = False
    try:
        res = not sys._is_gil_enabled()
    except AttributeError:
        pass

    return res


def getNumberOfThreads() -> int:
    """Get the number of threads available for parallel computations.

    EdelweissFE has a built-in mechanism to determine the number of threads to be used for parallel computations.
    It checks if the environment variable `OMP_NUM_THREADS` is set. If it is
    and can be converted to an integer, that value is used. If not, the function falls back to using a default value of 1.
    The result is clamped to at least 1, since a `ThreadPoolExecutor` requires at least one worker.

    Returns:
        int: Number of threads to be used.
    """

    try:
        env_threads = os.environ.get("OMP_NUM_THREADS")
        num_workers = int(env_threads) if env_threads else 1
    except ValueError:
        num_workers = 1

    return max(1, num_workers)


def getNumberOfWorkerThreads() -> int:
    """The number of threads a parallel computation on the thread pool runs with:
    :func:`getNumberOfThreads` if free threading is available, else 1 -- without free threading the
    workers would only take turns on the GIL, so the work runs serially in the calling thread.

    Returns
    -------
    int
        The number of worker threads, at least 1.
    """

    return getNumberOfThreads() if isFreeThreadingSupported() else 1


def getNumberOfAvailableCpus() -> int:
    """Get the number of CPUs this process is actually permitted to run on.

    This is not the machine's core count. A batch scheduler's cgroup, ``taskset``, and an OpenMP
    runtime honouring ``OMP_PROC_BIND`` all narrow it -- the last of them at the moment it is
    loaded, which in this framework is whenever the first compiled extension is imported.

    Returns
    -------
    int
        The number of CPUs available to this process, or 0 where the platform cannot report it.
    """

    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # pragma: no cover - non-Linux
        return 0


def reportThreadAvailability(numThreads: int, journal, senderIdentification: str):
    """Report how many threads will be used, and warn if the process cannot actually use them.

    A pool of ``numThreads`` workers only runs on ``numThreads`` cores if the process is permitted
    to use that many, and ``OMP_PROC_BIND``/``OMP_PLACES`` are the common reason for it not to be:
    they make the OpenMP runtime pin the thread that loads it to a single place, and every thread
    started afterwards -- the pool's workers included -- inherits that one-core mask. The element
    loop is then serial in fact while still reporting the threads it asked for, and nothing fails,
    so this is worth saying out loud rather than leaving to be discovered by measurement.

    Parameters
    ----------
    numThreads
        The number of threads the solver is about to use.
    journal
        The journal to report to.
    senderIdentification
        The name of the reporting solver.
    """

    journal.message("Using {:} threads".format(numThreads), senderIdentification)

    availableCpus = getNumberOfAvailableCpus()
    if availableCpus and availableCpus < numThreads:
        journal.message(
            "WARNING: this process is allowed to run on {:} CPUs, fewer than the {:} threads it "
            "just asked for, so those threads will take turns on the same cores instead of running "
            "side by side. If OMP_PROC_BIND or OMP_PLACES is set in the environment, unset them "
            "for EdelweissFE: they pin this process to a single place as soon as an OpenMP runtime "
            "is loaded, and every thread started after that inherits the pinning.".format(availableCpus, numThreads),
            senderIdentification,
        )


def getThreadPool(numThreads: int) -> concurrent.futures.ThreadPoolExecutor:
    """Get a persistent thread pool with the requested number of worker threads.

    Pools are created lazily and reused for the lifetime of the process. This avoids
    the cost of spawning and joining worker threads for every parallel computation,
    which the solvers request once per Newton iteration.

    Parameters
    ----------
    numThreads
        The number of worker threads. Clamped to at least 1.

    Returns
    -------
    concurrent.futures.ThreadPoolExecutor
        The persistent thread pool.
    """

    numThreads = max(1, numThreads)

    pool = _threadPools.get(numThreads)
    if pool is None:
        with _threadPoolsLock:
            pool = _threadPools.get(numThreads)
            if pool is None:
                pool = _threadPools[numThreads] = concurrent.futures.ThreadPoolExecutor(max_workers=numThreads)

    return pool


def chunked_iterable(iterable, size):
    """Yield successive n-sized chunks from an iterable."""
    it = iter(iterable)
    while True:
        chunk = tuple(itertools.islice(it, size))
        if not chunk:
            break
        yield chunk


def _raiseTheFirstFailure(failures: dict):
    """Raise the exception of the failure with the lowest number -- the one a serial loop meets first -- and empty
    ``failures``.

    An exception carries its traceback, the traceback holds the frames the exception passed through, and each of these
    frames holds the frame that called it. The traceback of an exception that a worker caught thus reaches every frame
    of the worker's thread, up to the frames of the pool. Whatever these frames hold that holds the exception closes a
    reference cycle: the exception holds the frames, the frames hold the exception. Reference counting never frees a
    cycle, only Python's cyclic garbage collector does, at a time of its own choosing; until then the frames keep alive
    everything they referenced -- in a solver, the arrays of a whole failed attempt at an increment, for every cutback
    anew.

    So a worker does not return its failure: what a call returns stays in the frames of the pool, and in the future of
    the call. It puts the failure into a dictionary of the function that hands out the work -- which the frames of the
    worker hold as well, through the closure -- and the calling thread empties the dictionary here, before the
    exception is raised.

    Parameters
    ----------
    failures
        The exceptions, by the number of the task or chunk that raised them; emptied.
    """

    exception = failures[min(failures)]
    failures.clear()
    try:
        raise exception
    finally:
        del exception


def mapTasksInParallel(work, tasks, numThreads: int) -> list:
    """Call ``work(task)`` for every task on the persistent thread pool, and return what the calls returned, in the
    order of the tasks.

    The pool is handed one call per thread, not one per task: each of these calls takes the next task that is left, in
    the order of the tasks, until none is left. Handing a call to the pool is serial work in the calling thread; this
    way, the serial work per task is one cheap ``put`` into the queue of the tasks instead of one call handed to the
    pool. Handed to the pool one by one, the many small chunks of an element loop (several per thread, for the balance
    of the load) would keep many threads waiting for their next chunk.

    If a call raises, no further task is taken, and the exception is that of the first failing call in the order of the
    tasks -- the one a serial loop meets first. As the tasks are taken in order, every task before it has been called,
    and none of them failed. The calls that are running cannot be stopped, so they are waited for: when this function
    returns or raises, no call is running. Whoever retries after the exception -- the solver repeats an increment with
    a smaller time step when an element raises a ``CutbackRequest`` -- must not have workers of the failed attempt
    still evaluating the same elements and writing into the same arrays as the retry.

    Parameters
    ----------
    work
        Called once per task, with the task.
    tasks
        The tasks, an iterable; it is consumed in the calling thread.
    numThreads
        The number of worker threads of the pool. Clamped to at least 1.

    Returns
    -------
    list
        What ``work`` returned for each task, in the order of the tasks.
    """

    numThreads = max(1, numThreads)
    tasks = list(tasks)
    results = [None] * len(tasks)
    failures = {}
    numbersOfTheTasksLeft = queue.SimpleQueue()
    for taskNumber in range(len(tasks)):
        numbersOfTheTasksLeft.put(taskNumber)
    aCallFailed = threading.Event()

    def takeTasksUntilNoneIsLeft():
        """Call ``work`` for the next task that is left, until none is left or a call failed; a failure goes to
        ``failures``, under the number of its task (see :func:`_raiseTheFirstFailure`)."""
        while not aCallFailed.is_set():
            try:
                taskNumber = numbersOfTheTasksLeft.get_nowait()
            except queue.Empty:
                return
            try:
                results[taskNumber] = work(tasks[taskNumber])
            except BaseException as exception:  # raised in the calling thread, as a serial loop would
                failures[taskNumber] = exception
                aCallFailed.set()
                return

    pool = getThreadPool(numThreads)
    calls = [pool.submit(takeTasksUntilNoneIsLeft) for _ in range(min(numThreads, len(tasks)))]

    try:
        for call in calls:
            call.result()
    except BaseException:  # also a KeyboardInterrupt while waiting must not leave workers running behind it
        aCallFailed.set()
        concurrent.futures.wait(calls)
        failures.clear()  # a failure of a worker would stay behind this exception (see _raiseTheFirstFailure)
        raise

    if failures:
        _raiseTheFirstFailure(failures)

    return results


def mapChunksInParallel(items, work, chunksPerThread: int = 16) -> list:
    """Call ``work(chunk)`` for consecutive chunks of ``items`` on the persistent thread pool, and return what the calls
    returned, in the order of the chunks.

    Meant for a loop over entities (the elements) whose iterations are independent: each call handles a whole chunk, so
    that the cost of handing out tasks stays negligible against the work, and there are several chunks per thread,
    which the threads take one by one from a queue they share (:func:`mapTasksInParallel`), so that they balance chunks
    of unequal cost among them. The results come in the order of ``items``: what is assembled from them is what the
    serial loop assembles.

    Runs serially in the calling thread, as one chunk holding all ``items``, if free threading is not available or one
    thread is asked for.

    When it returns or raises, no call is running. If a call raises, the exception is that of the first failing chunk
    in the order of the chunks, the one a serial loop meets first; the chunks that have not started are not made, and
    the running ones are waited for.

    Parameters
    ----------
    items
        The entities, a sequence (a list, a range) or a sized iterable (a dictionary view).
    work
        Called once per chunk, with a slice of ``items``; a worker must write only to what belongs to its items.
    chunksPerThread
        How many chunks there are per thread. Many balance the load well; fewer are better where every chunk costs
        something of its own, e.g. a vector it sums into.

    Returns
    -------
    list
        What ``work`` returned for each chunk, in order.
    """

    numThreads = getNumberOfWorkerThreads()

    if numThreads == 1:
        return [work(items)]

    if not isinstance(items, Sequence):
        items = list(items)
    chunkSize = max(1, len(items) // (numThreads * chunksPerThread))

    # the calling thread only counts the chunks, each worker cuts its own: cutting all of them here is serial work
    # proportional to the number of entities
    return mapTasksInParallel(
        lambda first: work(items[first : first + chunkSize]), range(0, len(items), chunkSize), numThreads
    )


def mapChunksOnWorkers(items, work, numberOfWorkers: int, chunksPerWorker: int = 4) -> list:
    """Call ``work(worker, chunk)`` for consecutive chunks of ``items``, each chunk on a fixed worker thread, and return
    what the calls returned, in the order of the chunks.

    For an entity loop whose workers write through memory of their own, which no other call may use at the same
    time -- each worker its own scratch array for the blocks of the system matrix (see
    :meth:`~edelweissfe.numerics.systemmatrixassembly.SystemMatrixAssembly.blocksOfWorker`). Unlike
    :func:`mapChunksInParallel`, which hands each chunk to whichever thread is free, the chunks are dealt out to the
    workers in turn: worker ``w`` handles chunks ``w``, ``w + numberOfWorkers``, ..., in this order, so every worker
    meets the same entities in every run. Several chunks per worker, interleaved, spread a region of expensive
    entities (e.g., at a damage front, adjacent in the element order) over all workers.

    Runs serially in the calling thread, as worker 0 with one chunk holding all ``items``, for one worker.

    When it returns or raises, no call is running. If a call raises, the exception is that of the first failing chunk in
    the order of the chunks, the one a serial loop meets first: a worker stops at its first failing chunk, so every
    chunk before the first failing one has run, and none of them failed.

    Parameters
    ----------
    items
        The entities, a sized iterable (a list, a dictionary view).
    work
        Called once per chunk, with the number of the worker (``0 <= worker < numberOfWorkers``) and a tuple of
        consecutive items; a worker must write only to what belongs to its items, or to what belongs to the worker.
    numberOfWorkers
        The number of worker threads.
    chunksPerWorker
        How many chunks each worker is handed.

    Returns
    -------
    list
        What ``work`` returned for each chunk, in order.
    """

    if numberOfWorkers == 1:
        return [work(0, items)]

    chunkSize = max(1, len(items) // (numberOfWorkers * chunksPerWorker))
    chunks = list(chunked_iterable(items, chunkSize))
    results = [None] * len(chunks)
    failures = {}

    def workOfWorker(worker):
        """Call ``work`` for the chunks of this worker, in order, until one fails; a failure goes to ``failures``,
        under the number of its chunk (see :func:`_raiseTheFirstFailure`)."""
        for chunkNumber in range(worker, len(chunks), numberOfWorkers):
            try:
                results[chunkNumber] = work(worker, chunks[chunkNumber])
            except BaseException as exception:  # raised in the calling thread, as a serial loop would
                failures[chunkNumber] = exception
                return

    try:
        mapTasksInParallel(workOfWorker, range(numberOfWorkers), numberOfWorkers)
    except BaseException:  # e.g. a KeyboardInterrupt while waiting for the workers
        failures.clear()  # a failure of a worker would stay behind this exception (see _raiseTheFirstFailure)
        raise

    if failures:
        _raiseTheFirstFailure(failures)

    return results


def floatsOfThisThread(*values: float) -> tuple[float, ...]:
    """New float objects of the given values, which belong to the calling thread alone.

    A number that every thread hands to a method of every entity, e.g. the time, is one Python object all threads share,
    and a compiled (Cython) method counts a reference to each argument it is given: the threads take turns at the count
    (see the page "Parallelization" of the documentation, "What all threads share"). A chunk takes its own floats once,
    before its loop.

    Parameters
    ----------
    *values
        The numbers all threads share.

    Returns
    -------
    tuple[float, ...]
        The same numbers, as objects no other thread knows.
    """

    # The result of an operation is a new object; float(value) would return the shared one, if it is a float already.
    return tuple(value * 1.0 for value in values)


def forEachSliceInParallel(work, length: int, sliceLength: int = 1 << 20) -> list:
    """Call ``work(s)`` for consecutive slices ``s`` that together cover ``range(length)``, on the
    persistent thread pool, and return what the calls returned, in the order of the slices. The threads take the
    slices one by one from a queue they share (:func:`mapTasksInParallel`), so that they balance the load among them.

    Meant for the simple array operations on arrays as long as the system matrix -- zeroing it,
    adding a scaled mass matrix to it (:meth:`~edelweissfe.numerics.systemmatrixassembly.SystemMatrixAssembly.addMatrix`)
    -- which numpy runs on a single thread, and which on a large
    model take seconds per Newton iteration that way. Every call works on its own part of the
    arrays, so the result is bitwise the one of the same operation on the whole array. Short slices
    keep the temporaries of an expression like ``K[s] += a * M[s]`` small.

    Runs serially in the calling thread if free threading is not available or the array fits into
    one slice.

    When it returns or raises, no call is running. If a call raises, the exception is that of the first failing slice
    in the order of the slices, the one a serial loop meets first; the slices that have not started are not made, and
    the running ones are waited for.

    Parameters
    ----------
    work
        Called once per slice, with a :class:`slice` of ``range(length)``; what it returns (e.g. the indices found in
        the slice) is collected.
    length
        The length of the arrays ``work`` operates on.
    sliceLength
        The length of the slices; the last one may be shorter.

    Returns
    -------
    list
        What ``work`` returned for each slice, in order.
    """

    slices = [slice(start, min(start + sliceLength, length)) for start in range(0, length, sliceLength)]
    numThreads = getNumberOfWorkerThreads()

    if numThreads == 1 or len(slices) <= 1:
        return [work(s) for s in slices]

    return mapTasksInParallel(work, slices, numThreads)
