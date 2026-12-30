Parallelization
===============

The parallel solvers (``NISTParallel``, ``NISTPArcLength``, ``NIDParallel``, ``NESTParallel`` and ``NEDParallel``)
compute the elements on a pool of Python threads, which run in parallel on the free-threaded interpreter with the GIL
disabled (``PYTHON_GIL=0``). Compiled parts, such as the assembly of the system matrix, use OpenMP, and so do linear
solvers such as PARDISO (through Intel MKL) and the AMG solvers.

The number of threads is taken from ``OMP_NUM_THREADS``; if it is not set, EdelweissFE runs on one thread. Set it
explicitly for every run:

.. code-block:: console

    PYTHON_GIL=0 OMP_NUM_THREADS=XX edelweissfe INPUT.inp

This ensures that the same number of threads ``XX`` is employed both in EdelweissFE as well as in the underlying
libraries, e.g. Intel MKL if the PARDISO linear solver is used.

Array operations on the thread pool
-----------------------------------

The same thread pool also runs the simple array operations on arrays as long as the system matrix
(zeroing it before the element loop, adding the scaled mass matrix to it), which numpy alone runs
on a single thread. :func:`~edelweissfe.numerics.parallelizationutilities.forEachSliceInParallel`
splits such an operation into slices of the arrays, which the threads take one by one from a queue
they share (:func:`~edelweissfe.numerics.parallelizationutilities.mapTasksInParallel`); the result
is bitwise the serial one.

A loop over independent entities, such as the elements that assemble the mass and the damping of the implicit
dynamic solvers, the entities whose degrees of freedom the :class:`~edelweissfe.numerics.doflocations.DofLocations`
locate in the DOF vector, the entities that fill their parts of the VIJ pattern of the system matrix when the discrete
system is rebuilt, or the elements whose result arrays a field output gathers, runs in chunks of consecutive entities,
:func:`~edelweissfe.numerics.parallelizationutilities.mapChunksInParallel`: each call handles a whole chunk, there are
several chunks per thread, which the threads take one by one from a queue they share, so that they balance chunks of
unequal cost among them, and the results come back in the order of the entities,
so what is assembled from them is what the serial loop assembles. The three passes over the entries of the mass
(which of them couple only time-integrated dofs, the warning about the inertia that is discarded, zeroing it) are
array operations in slices, as above.
Both helpers return, or raise, only when no call is running anymore: if a call raises, the calls that have not started
are not made, the running ones are waited for, and what is raised is the exception of the first failing call in order,
the one a serial loop meets first, so that a caller that retries -- the solver repeats an increment with a smaller time
step when an element asks for it -- never has workers of the failed attempt still computing the elements it is about to
compute again.

SciPy's sparse matrix-vector product is single-threaded as well, so the implicit dynamic solvers
multiply by the mass matrix (the inertia forces, the momentum and the kinetic energy) the same way:
one call per block of consecutive rows of the mass matrix, each block a CSR matrix sharing the mass
matrix' arrays, and each row summed exactly as in the product with the whole matrix.

.. _parallelization_thread_pinning:

Do not set ``OMP_PROC_BIND`` or ``OMP_PLACES``
----------------------------------------------

EdelweissFE's element loop is a Python thread pool, not an OpenMP team, and the two do not mix
well. When ``OMP_PROC_BIND`` (or ``OMP_PLACES``) is set, the OpenMP runtime pins the thread that
loads it to a single place -- and it is loaded as soon as the first compiled extension that links
it is imported, which happens long before any solver starts. Every thread created after that
inherits the one-core mask, so the whole element loop ends up sharing a single core.

Nothing fails when this happens. The pool is created with the requested number of workers, the
results are correct, and the run is simply several times slower than it believes itself to be --
which is why it can survive a long time unnoticed on a cluster, where such variables are often set
by a site module or a job template rather than by the user.

The parallel solvers therefore compare the number of threads they are about to use against the
number of CPUs the process is actually permitted to run on
(:func:`~edelweissfe.numerics.parallelizationutilities.getNumberOfAvailableCpus`, which reads the
affinity mask and so also sees a batch scheduler's cgroup or a ``taskset``), and print a warning
naming ``OMP_PROC_BIND`` when there are fewer CPUs than threads. If you see that warning, unset
those variables for the run:

.. code-block:: console

    unset OMP_PROC_BIND OMP_PLACES
    PYTHON_GIL=0 OMP_NUM_THREADS=XX edelweissfe INPUT.inp

What all threads share
----------------------

On a free-threaded interpreter, the loops over elements and particles run Python code on every core at once, and a
thread that only *reads* a shared object can slow the others down. Python counts how many references to an object exist
(a reference: a variable, a list entry or an argument that refers to the object). The count is written whenever a
reference is taken or given back, and an object all threads use has one count for all of them: the threads take turns
at it. If the loop does little else per particle, more threads do not make it faster: they wait for each other at the
count. In this loop, ``dU``, ``timeStep`` and ``locations`` come from the enclosing function, and all threads use them
for every particle:

.. code-block:: python

    def advance(particles):                                  # slow with many threads
        for particle in particles:
            particle.updatePhysicsExplicit(dU[locations[particle]], timeStep.totalTime, timeStep.timeIncrement)

A function that runs on the threads of the pool is called once per chunk of particles (a chunk: consecutive particles
one thread handles in one go). So it takes what is shared once, before its loop, and works in the loop with objects of
its own:

.. code-block:: python

    def advance(particles):
        increment = dU.view(np.ndarray)
        time, dT = floatsOfThisThread(timeStep.totalTime, timeStep.timeIncrement)
        for particle, dofs in zip(particles, locations.ofEntities(particles)):
            particle.updatePhysicsExplicit(increment[dofs], time, dT)

- *Local names.* A variable of the enclosing function, or an attribute such as ``timeStep.totalTime``, is looked up, and
  its value counted, at every use. A local variable is not.
- *Numbers handed on.* A number is an object as well, and a compiled (Cython) method counts a reference to each argument
  it is given, also to a local variable of the caller. If all threads hand on the same ``timeStep.totalTime``, they
  take turns at its count.
  :func:`~edelweissfe.numerics.parallelizationutilities.floatsOfThisThread` makes the thread floats of its own.
- *Many entries of one dictionary.* :meth:`~edelweissfe.numerics.doflocations.DofLocations.ofEntities` looks up the
  degrees of freedom of a whole chunk in one call. The loop ``for entity in entities: ofEntity[entity]`` counts a
  reference to the dictionary for every entity, also where ``ofEntity`` is a local name: the exception to the first
  point.
- *A view of a shared array.* ``dU.view(np.ndarray)`` is a new array object, which belongs to the thread, on the memory
  all threads share. Indexing it counts references to the view only.
- *Functions of a module.* ``np.empty`` is looked up in the module ``np``, and counted, at every use. Methods of an
  array of the thread (``values.fill(0.0)``, ``values.take(dofs)``) do not go through the module. Where a function of a
  module is needed in the loop, a local name for it, taken before the loop, avoids the lookup.
- *Many writes to one shared array.* ``reached[dofs] = True``, once per particle, counts a reference to ``reached``
  every time. One assignment with the degrees of freedom of the whole chunk,
  ``reached[np.concatenate(dofsOfChunk)] = True``, counts one.
- *Checks of the input.* They belong before the loop: ``isinstance`` with an abstract base class (e.g. ``Sequence``)
  looks the class up in a table all threads share.

It matters where a loop does little per entity. It does not matter for work that is done once per chunk, or for
entities that compute for long: there, choose the version that is easier to read.

.. note::

    The constants in the code of a function, such as the ``:`` in ``values[:, first:last]``, are shared as well. Python
    exempts them from counting if it loads the code from its compiled ``.pyc`` file, but not if it compiles the source
    at the start of the run (observed with Python 3.14). So let Python write these files: do not set
    ``PYTHONDONTWRITEBYTECODE`` for a run from the sources, or compile them before
    (``python -m compileall edelweissfe``), e.g. where they are mounted read-only into a container. The first run after
    a change of the source still compiles it.

Thread-local buffers in the element loop
----------------------------------------

A single buffer for all elements would be an object all threads share: one view per element into it makes every thread
write its reference count. And two threads that write to neighbouring numbers of one array pass the piece of memory
that holds both (a cache line) back and forth.

The explicit element loop therefore gives each chunk of elements buffers of its own -- the gathered
solution and increment, and a force buffer the elements write into -- and places the finished chunk
into the shared scatter buffer in a single indexed assignment. Per element, nothing shared is
touched. The positions each chunk writes to are precomputed once, in
:func:`~edelweissfe.solvers.base.parallelelementcomputation._chunkedGatherPlan`, and reused for as
long as the mesh and the degree-of-freedom layout stay the same. The shared buffer holds the elements alone: in a model
with particles, whose kernel functions change as they move, a layout that also held the particles would have to be made
anew in every increment, which costs more than computing the elements.

The particles of a meshfree model need another scheme. A particle in 3D couples some hundred nodes, so a buffer with a
part for every particle holds a hundred times the numbers of the vector it is summed into, and summing it up in one
thread soon takes longer than the particles themselves.
:func:`~edelweissfe.numerics.chunkwiseassembly.assembleChunkByChunk` sums every chunk into vectors of its own as it
goes, and adds these at the end, in parallel, only the parts of the vectors the chunk reached. Every chunk costs vectors
and additions, so the loop a parallel solver hands to the model for its particles and material points
(:meth:`~edelweissfe.solvers.base.parallelsolver.ParallelSolver.forEachChunk`) cuts fewer chunks per thread than
:func:`~edelweissfe.numerics.parallelizationutilities.mapChunksInParallel` does by itself. It does not know whether the
work sums anything, so the loop that computes the particles gets as few.

This is worth keeping in mind when adding a parallel loop of your own: prefer giving each task its
own buffer and merging once, over having every task write into one shared object as it goes.

Load balancing of the element loop
----------------------------------

The elements are handed to the threads in chunks. It is tempting to cut exactly one chunk per
thread, which minimises the bookkeeping, but that is only right when every element costs the same
-- and in a nonlinear analysis it does not. A quadrature point that is yielding or damaging pays
for a return mapping that an elastic one does not, so the elements along a propagating front are
several times more expensive than the bulk. Those elements are neighbours in the mesh and therefore
neighbours in element order, so chunks cut from that order are systematically unequal, and a
one-chunk-per-thread split makes the whole loop wait for whichever thread happened to draw the
front.

The element loop therefore cuts substantially more chunks than there are threads
(:data:`~edelweissfe.solvers.base.parallelelementcomputation._chunksPerThread`) and lets the threads
take them on demand: each thread takes the next chunk that is left, from a queue all threads share
(:func:`~edelweissfe.numerics.parallelizationutilities.mapTasksInParallel`), so a thread that drew
cheap elements comes back for more work rather than idling while a neighbour finishes. The pool is
handed one call per thread, not one per chunk: handing a call to the pool is serial work in the
calling thread, and with one call per chunk, on many threads, the threads would wait for it. This
costs one plan entry per chunk and nothing per element.
