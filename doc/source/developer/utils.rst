Utilities
=========

EdelweissFE contains several classes and modules,
which are not directly employed by the user,
but very handy if fundamental new functionalities should be added.

Matrix conversion from COO sparse format to CSR format
------------------------------------------------------

Matrix assembly is a critical performance bottleneck in Finite Element simulations, particularly during non-linear implicit or explicit iterations where the system matrix structure (non-zero pattern) remains constant, but its numerical values are updated at every iteration.

The CSR generator (``csrgeneratorv2``) converts COO (Coordinate) format sparse matrices to CSR (Compressed Sparse Row) format efficiently without re-analysing the sparsity pattern: a parallelized C++ engine with OpenMP support, thread-safe memory layouts, cache friendliness, and vectorized operations.

.. seealso::
   :doc:`/developer/assembly` compares this stage-then-gather route against direct scatter-to-CSR assembly, which
   avoids the staging array entirely -- relevant whenever the number of stored contributions greatly
   exceeds the number of matrix entries, as it does for meshfree discretisations.

CSR Generator
~~~~~~~~~~~~~

Module ``edelweissfe.numerics.csrgeneratorv2``

.. autoclass:: edelweissfe.numerics.csrgeneratorv2.CSRGenerator
   :members:

Under the hood, ``csrgeneratorv2`` delegates sparse pattern building and assembly updates to a C++ engine class ``CSRCore`` (defined in ``_csrcore.h``).

Algorithm & Optimization Details
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. **Row-based Partitioning**:
   The rows are divided into partitions based on the number of threads (OpenMP max threads). By default, a heuristic of 4 partitions per thread is used to balance the load evenly across CPU cores.

2. **Parallel Histogram with Thread-Major Offset Layout**:
   To calculate prefix sums and sort edges without atomic contention or cache conflicts:
   - A thread-local count of rows per partition is calculated.
   - The thread counts are reduced to global partition counts.
   - The write offset array ``write_offsets`` is transposed to a **thread-major layout** (indexed as ``[thread][partition]``). Because each thread only writes to its own row in the offsets table, false sharing (cache line contention) is eliminated during the parallel scatter step under high thread counts.

3. **Parallel Scatter (Bucketing)**:
   COO elements (edges) are packed into 64-bit keys (High 32-bit: Row, Low 32-bit: Column) and scattered in parallel into partition buckets using the thread-major offsets.

4. **Parallel Sorting and Symbolic Counting**:
   Each OpenMP thread takes ownership of a subset of partitions, sorts the packed edges using ``std::sort``, and counts the unique non-zeros (nnz). Since partition boundaries map rows uniquely (the row partition assignment ensures no row overlaps partitions), thread-local writes to the ``indptr`` array are completely disjoint and synchronization-free.

5. **Vectorized Assembly Update**:
   When updating the matrix via ``updateInPlace(V)`` or ``updateCSR(V)``, values corresponding to duplicated coordinate entries are summed. Because the lookup array ``gather_sources`` is contiguous in memory, the compiler is able to autovectorize the reduction loops using OpenMP SIMD directives:

   .. code-block:: cpp

      #pragma omp simd reduction(+:sum)
      for (int32_t k = start; k < end; ++k) {
          sum += V_data[gather_sources[k]];
      }

Memory Safety and Lifetime Management
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **Type Safety**:
  The constructor of ``csrgeneratorv2.CSRGenerator`` explicitly casts the input coordinate arrays ``I`` and ``J`` to contiguous memoryviews of type ``int`` (representing 32-bit signed integers, ``np.intc``). This ensures memory safety whatever array type the coordinates come in.

- **In-Place Matrix Updates**:
  ``updateInPlace(V)`` modifies the internal SciPy ``csr_matrix.data`` buffer directly using raw C++ pointers, avoiding any Python object creation or memory allocations during iteration loops. Note that the returned matrix is a live view; its contents are mutated on subsequent update calls.

- **Lifetime of the C++ core**:
  The pattern arrays (``indptr``, ``indices``) of the generated SciPy ``csr_matrix`` point into the ``CSRCore``. The core is owned by a small object, ``_CSRCoreOwner``, held by the generator and by ``_CSRPattern``, the NumPy base object of these arrays: the pattern stays valid as long as the generator or the matrix is referenced, whichever goes last; the gather map, which only the generator reads, goes with the generator. ``addToPattern`` moves the old pattern into its ``_CSRPattern``, so a matrix obtained before keeps a valid pattern. Neither refers to the other, so no reference cycle keeps them alive until Python's cyclic garbage collector runs: a replaced generator is freed right away.


Gathering efficiently of element results
----------------------------------------

Module ``edelweissfe.utils.elementresultcollector``

.. autoclass:: edelweissfe.utils.elementresultcollector.ElementResultCollector
   :members:

Time stepping
-------------

.. automodule:: edelweissfe.timesteppers.base.timestepperbase

.. autoclass:: edelweissfe.timesteppers.base.timestepperbase.TimeStepperBase
   :members:

Module ``edelweissfe.timesteppers.adaptivetimestepper``

.. autoclass:: edelweissfe.timesteppers.adaptivetimestepper.AdaptiveTimeStepper
   :members:

Module ``edelweissfe.timesteppers.simpletimestepper``

.. autoclass:: edelweissfe.timesteppers.simpletimestepper.SimpleTimeStepper
   :members:

Parent element faces and facet quadrature
-----------------------------------------

The canonical face types behind the integrated contact formulation
(:ref:`integrated-contact-algorithm`): the shape functions of a facet's *parent element face*, and
the quadrature rules used to integrate against them over a flat contact facet.

Module ``edelweissfe.utils.parentfacegeometry``

.. automodule:: edelweissfe.utils.parentfacegeometry
   :members:

Creases of a faceted surface
----------------------------

The facets of a contact surface and where they meet: the edges and vertices of Tria3 facets (Line2 in 2D), their
angle-weighted pseudonormals, and which of them lie on a crease. With them, the gap of a point to its closest facet
tells inside from outside also at the corners of a surface (:ref:`integrated-contact`): the gap is the signed distance
to the surface where the closest point lies on a crease, and the distance along the facet normal elsewhere; the two
agree inside a facet, and differ only by the small turn of the normal at a seam of a smooth surface. On a closed
surface (or across interior features of an open one), where the closest point changes rule -- from a crease onto an
edge that is none, or across a seam -- the gap, and a penalty force on it, jumps by at most :math:`1 - \cos 30^\circ`
(about 13 %) of the distance; its sign does not.

Module ``edelweissfe.utils.facetcontactgeometry``

.. autodata:: edelweissfe.utils.facetcontactgeometry.cosOfSmoothNormalChangeLimit

.. autoclass:: edelweissfe.utils.facetcontactgeometry.FacetedSurface
   :members:

.. autoclass:: edelweissfe.utils.facetcontactgeometry.SurfaceFeatures

Contact friction
----------------

The penalty-regularised Coulomb friction law shared by all contact formulations
(:doc:`/theory/contact`, :doc:`/theory/mortar`): stick predictor, radial return, consistent tangent, and
the frictional state of the contact points (history, its transport into a new tangent plane, the
anti-chattering freeze, restart and remapping across a mesh refinement).

Module ``edelweissfe.utils.contactfriction``

.. automodule:: edelweissfe.utils.contactfriction
   :members:

Mortar coupling
---------------

The mortar integrals of a pair of contact surfaces (:doc:`/theory/mortar`): segmentation of the overlap,
the coupling matrices D and M, the weighted gap and their directional derivatives.

Module ``edelweissfe.utils.mortarcoupling``

.. automodule:: edelweissfe.utils.mortarcoupling

Mortar surface geometry
-----------------------

The geometry a segment-to-segment mortar constraint needs and a node-to-surface one does not
(:doc:`/theory/mortar`): the bounding-volume hierarchy that pairs two surfaces, and the auxiliary-plane
projection, polygon clipping and triangulation that turn a pair of facets into the polygon they
share.

Module ``edelweissfe.utils.mortargeometry``

.. automodule:: edelweissfe.utils.mortargeometry
   :members:
