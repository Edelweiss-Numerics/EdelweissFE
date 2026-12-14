Elements
========

Relevant module: ``edelweissfe.config.elementlibrary``

.. automodule:: edelweissfe.config.elementlibrary
   :members:

Provider ``marmot``
-------------------

Relevant module: ``edelweissfe.elements.marmotelement.element``

.. autoclass:: edelweissfe.elements.marmotelement.element.MarmotElementWrapper
   :members:

Heat conduction elements
~~~~~~~~~~~~~~~~~~~~~~~~

Marmot's transport elements ``DC2D3T``, ``DC2D4T``, ``DC2D8T`` (plane, ``type=plane`` section with a thickness),
``DCAX4T``, ``DCAX8T`` (axisymmetric, ``domain=axisymmetric``, :math:`r = x`; a plane section, whose thickness they do
not use) and ``DC3D4T``, ``DC3D8T``, ``DC3D20T`` (solid) carry the scalar field ``temperature`` and take a transport
material such as ``HeatConduction``. They integrate transient heat conduction with the backward Euler method over the
time increment of the step; a material with zero heat capacity gives steady state conduction. Loads:

- ``distributedload`` of ``type=heat flux`` (``magnitude=q``, into the body), ``type=heat film``
  (``magnitude='h, T_inf'``, convection) and ``type=heat radiation`` (``magnitude='c, T_inf, T_0'``,
  :math:`c = \varepsilon\sigma`, :math:`T_0` the absolute zero of the temperature scale; :math:`c \geq 0`,
  :math:`T_\infty \geq T_0` and :math:`T \geq T_0` are required). The amplitude scales all values: use ``f(t)='1'``
  to apply them at once.
- ``bodyforce`` with ``forceVector`` the volumetric heat source.
- The initial temperature is set with ``setfield`` on a ``perNode`` field output of the result ``U`` in the first step.

A zero time increment (such as the one a step begins with) lets no heat flow. Each element decides this by itself,
so in one model either all heat conduction sections have a heat capacity (transient) or none (steady state): an element
without storage next to one with storage would still let heat flow in the zero increment. A nodal heat flux
(``nodeforces`` on the field ``temperature``) supplies nothing in a zero increment. The heat flow at prescribed
temperatures
is the result ``P`` of the field ``temperature``, in W (through the thickness of plane elements, over the full ring of
axisymmetric ones).

.. literalinclude:: ../../../testfiles/marmot/HeatTransientDC2D4T/test.inp
    :language: edelweiss
    :caption: Example: ``testfiles/marmot/HeatTransientDC2D4T/test.inp``

Worked examples with figures (fire exposure of a column section and of a cube, a pipe wall heated to steady state against
its closed form) are in ``examples/HeatTransfer``.

Provider ``marmotsingleqpelement``
----------------------------------

Relevant module: ``edelweissfe.elements.marmotsingleqpelement.element``

.. autoclass:: edelweissfe.elements.marmotsingleqpelement.element.MarmotMaterialWrappingElement
   :members:

.. literalinclude:: ../../../testfiles/marmot/QPMarmotMaterialHypoElastic/test.inp
    :language: edelweiss
    :caption: Example: ``testfiles/marmot/QPMarmotMaterialHypoElastic/test.inp``

.. _provider_edelweiss_elements:

Provider ``edelweiss``
----------------------

The element type definition has to be of the following form:

**Elements**

One of the following element types needs to be included in the definition (``type`` in .inp file).

- **CPE4**    - quadrilateral 2D element with 4 nodes and plane strain.
- **CPE8**    - quadrilateral 2D element with 8 nodes and plane strain.
- **CPS4**    - quadrilateral 2D element with 4 nodes and plane stress.
- **CPS8**    - quadrilateral 2D element with 8 nodes and plane stress.
- **C3D8**    - hexahedron 3D element with 8 nodes.
- **C3D20**    - hexahedron 3D element with 20 nodes.

.. note::
    ``C3D8``/``C3D20`` (and their ``TL`` counterparts) use the standard Abaqus node ordering
    (corner ring 1-4 at :math:`\zeta=-1`, ring 5-8 at :math:`\zeta=+1`), matching the ``marmot``
    provider's elements -- there is only one node-ordering convention across the framework.

**additional Parameters**

The following optional Parameters are also included in the element type definition:

- **R**     - reduced integration for element, at the end of elementType.
- **E**     - extended integration for element, at the end of elementType.
- **N**     - (optional) regular integration, at the end of elementType.
- **TL**    - use the total Lagrangian element, before integration type.

Common base
~~~~~~~~~~~

Both elements below share everything that does not depend on the kinematics -- geometry and quadrature,
material and quadrature-point state, loads, mass and result access -- in a common base class. Each
element adds only how strain and stress follow from the nodal displacements.

Relevant module: ``edelweissfe.elements.base.displacementelementbase``

.. autoclass:: edelweissfe.elements.base.displacementelementbase.DisplacementElementBase
   :members:

Geometrically linear element
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This element uses a geometrically linear approach for the computation.

Relevant module: ``edelweissfe.elements.displacementelement.element``

.. autoclass:: edelweissfe.elements.displacementelement.element.DisplacementElement
   :members:

.. note::
    If R or E is not given by the user, we assume regular integration.

Example of the usage of a quadrilateral element with 4 nodes, regular integration and plane strain.

.. literalinclude:: ../../../examples/CantileverBeam/test4.inp
    :language: edelweiss
    :caption: Example: ``examples/CantileverBeam/test4.inp``

Example of the usage of a quadrilateral element with 8 nodes, regular integration and plane strain for the same example.

.. literalinclude:: ../../../examples/CantileverBeam/test8.inp
    :language: edelweiss
    :caption: Example: ``examples/CantileverBeam/test8.inp``

Example of the usage of a 3D hexahedron element with 8 nodes.

.. literalinclude:: ../../../examples/CantileverBeam/test3D.inp
    :language: edelweiss
    :caption: Example: ``examples/CantileverBeam/test3D.inp``

.. note::
    This element is compatible with the material providers ``edelweiss`` and ``marmothypoelastic``.

.. note::
    This element works with the Cauchy stress :math:`\sigma` and the tangent :math:`\frac{d\sigma}{d\varepsilon}`, where
    :math:`\varepsilon` stands for the linearized strain tensor!

Total Lagrange element
~~~~~~~~~~~~~~~~~~~~~~

This element is geometrically nonlinear and uses the total Lagrange algorithm for finite strain.

Relevant module: ``edelweissfe.elements.displacementtlelement.element``

.. autoclass:: edelweissfe.elements.displacementtlelement.element.DisplacementTLElement
    :members:

.. note::
    This element is compatible with the material providers ``edelweiss`` and ``marmothypoelastic``.

.. note::
    For hyperelastic materials, this element works with the second Piola-Kirchhoff stress :math:`\mathbf{S}` and the tangent
    :math:`\frac{d\mathbf{S}}{d\mathbf{E}}`, where :math:`\mathbf{E}` stands for the Green-Lagrange strain tensor!

    For other materials, this element works with the Kirchhoff stress :math:`\tau` and the tangent
    :math:`\frac{d\tau}{d\mathbf{F}}`, where :math:`\mathbf{F}` stands for the deformation gradient!

Contact facet elements
----------------------

Relevant module: ``edelweissfe.elements.contactsurfaceelement``

Thin, material-less, volume-less elements (``Tria3ContactFacet``/``Line2ContactFacet``) sharing the
ordinary displacement DOFs of a deformable body's boundary nodes, used as the master side of
:doc:`node-to-deformable-surface contact </model/constraints>`. Not user-constructed directly -- see the
:doc:`surfaceElementGenerator </model/generators>` generator.

Because a facet has neither a material nor a state, its kernels, its internal energy and its state
acceptance are all no-ops, and it reports ``hasKernels = False``. The model leaves such an entity out of its
discrete system (:ref:`discrete system <model-discrete-system>`): the facet has no block in the system matrix and no
location, and no solver calls into it on any increment. Its nodes have rows only through the elements that carry
kernels: a node that only a facet touches is numbered but has no row, and the discrete system refuses it, naming the
node. A load on an element set that holds facets, e.g. a body force on ``all``, acts on the elements of the set that
are located.
An element of your own needs to do nothing here: :class:`~edelweissfe.elements.base.baseelement.BaseElement`
reports ``True``, which is right for any element that carries a material.

.. automodule:: edelweissfe.elements.contactsurfaceelement
    :members: __doc__

.. autoclass:: edelweissfe.elements.contactsurfaceelement.Tria3ContactFacet
   :members:

.. autoclass:: edelweissfe.elements.contactsurfaceelement.Line2ContactFacet
   :members:

Whole-face contact elements
---------------------------

Relevant module: ``edelweissfe.elements.contactsurfaceelement``

Geometry-only elements (``CONLINE2``, ``CONLINE3`` in 2D; ``CONQUAD4``, ``CONQUAD8``, ``CONQUAD9``, ``CONTRI3``,
``CONTRI6`` in 3D) that, unlike the flat facets above, keep a whole element face with all of its nodes, including the
mid-side nodes, and hence its curvature. They are created by the :doc:`surfaceElementGenerator </model/generators>`
with ``facets = wholeFace`` (``CONQUAD4``/``CONQUAD8`` from the faces of hexahedra, ``CONLINE2``/``CONLINE3`` from the
edges of quadrilaterals), or from a mesh, as ``*element, type=CONQUAD8, provider=edelweiss``.

They share the base of the facets, :class:`~edelweissfe.elements.contactsurfaceelement.ContactSurfaceElementBase`:
no material, no state, ``hasKernels = False``, so the model leaves them out of its discrete system (no block in the
system matrix, no mass for the implicit dynamic solver). The property ``isWholeFace`` tells them from the facets; the
node- and segment-based contact constraints and the tie work on facets and refuse a surface of whole faces.

The shape of an element is its ``ensightType``, which is also its parent face
(:mod:`~edelweissfe.utils.parentfacegeometry`): its node order and its shape functions are those of
:mod:`~edelweissfe.utils.isoparametricshapes`. On top of them the element provides what a constraint needs to integrate
over the face: a quadrature rule, exact for the products :math:`N_a N_b` of the shape functions on an affine face, and
the dual basis of Wohlmuth (2000) and Popp, Wohlmuth, Gee & Wall (2012),

.. math::

   \Phi = \mathbf{A}_e N, \qquad \mathbf{A}_e = \mathbf{D}_e \mathbf{M}_e^{-1} \mathbf{T}_e, \qquad
   \int \Phi_a \tilde{N}_b \, d\Gamma = \delta_{ab} \int \tilde{N}_a \, d\Gamma,

biorthogonal to the transformed shape functions :math:`\tilde{N} = \mathbf{T}_e N`, whose transformation
:math:`\mathbf{T}_e` moves a share :math:`\alpha = 1/3` of each mid-side function to its two corners, so that the
corner integrals :math:`D_{e,aa}` of the quadratic faces are positive. A face whose mass matrix :math:`\mathbf{M}_e` is
not positive definite (a degenerate face) has no dual basis, and the element raises.

.. autoclass:: edelweissfe.elements.contactsurfaceelement.ContactSurfaceElementBase
   :members: isWholeFace

.. autoclass:: edelweissfe.elements.contactsurfaceelement.ContactElement
   :members: getQuadraturePoints, getBasisTransformation, computeLocalMassMatrices

Implementing your own elements
------------------------------

Relevant module: ``edelweissfe.elements.base.baseelement``

An element follows the rule every entity of the discrete system follows (see
:ref:`residual-and-tangent-convention`): each method adds a residual contribution ``P`` and its tangent
``K = dP/dU``. ``computeKernels(K, P, U, dU, time, dT)`` adds the internal forces and the stiffness matrix -- the
tangent comes first in its arguments; the load methods ``computeDistributedLoad`` and ``computeBodyForce`` add the
*negative* of the external load, and its tangent if the load follows the deformation.

An element carrying a material should also implement
:meth:`~edelweissfe.elements.base.baseelement.BaseElement.updateMaterialProperty`, through which the
:doc:`changeMaterialProperty </analysis/stepactions>` step action changes a material property during an
analysis. Unlike ``setMaterial``, it must keep the element's state: neither reset nor re-initialize the
state variables, and keep the arrays holding them, which field outputs keep viewing.

.. automodule:: edelweissfe.elements.base.baseelement
   :members: