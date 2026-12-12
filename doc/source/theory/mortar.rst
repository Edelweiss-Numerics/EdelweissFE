Mortar contact: theory
======================

This page documents the segment-to-segment (mortar) contact constraint
:mod:`~edelweissfe.constraints.mortarcontact`: what it constrains, how the two contact surfaces are
turned into an integration domain, the dual basis that keeps the multiplier field local, the
semi-smooth treatment of the unilateral condition and the three formulations that enforce it, and
how to use it. The input options are listed under :doc:`/model/constraints`.

It is the counterpart of :doc:`/theory/contact`, which documents the node-to-surface and the
integrated (Gauss-point-to-surface) contacts. The difference is what is constrained: a
node-to-surface method asks whether each slave node has penetrated the opposite surface, the mortar
method integrates the non-penetration condition over the overlap of the two surfaces. That is what
lets it transmit a constant pressure exactly across an interface whose two sides do not share nodes.


The formulation
---------------

The weighted gap
~~~~~~~~~~~~~~~~

The two surfaces are element sets of geometry-only contact elements
(:mod:`~edelweissfe.elements.contactelement.element`), whole faces of the solid elements, as
produced by :mod:`~edelweissfe.generators.surfaceelementgenerator` with ``facets=wholeFace``. One of
them is the *non-mortar* (slave) surface and carries the constraint; the other, the *mortar*
(master) surface, is projected onto it.

Per non-mortar node :math:`I` the gap is required to vanish in a weighted sense,

.. math::

    g_I = \int_\Gamma \Phi_I \, \boldsymbol{n} \cdot \big(\boldsymbol{x}^{(2)} - \boldsymbol{x}^{(1)}\big)
    \, \mathrm{d}\Gamma ,

with :math:`\Phi_I` a dual basis function of node :math:`I` (see :ref:`mortar-dual-basis`), the
normal :math:`\boldsymbol{n}` interpolated from the nodal normals, and the integral running over the
*overlap* of the two surfaces, so that both discretizations enter it. Discretized, the weighted gap
is built from two coupling matrices,

.. math::

    D_{IK} = \int_\Gamma \Phi_I \, N_K \, \mathrm{d}\Gamma , \qquad
    C_{IJ} = \int_\Gamma \Phi_I \, N_J \, \mathrm{d}\Gamma ,

with :math:`K` the non-mortar and :math:`J` the mortar nodes, and their vector-valued counterparts
that carry the normal at the integration points (in two dimensions simply :math:`D_{IK}
\boldsymbol{n}_I` and :math:`C_{IJ} \boldsymbol{n}_I`).

Every nodal quantity acquires a weight, the *nodal mortar weight*

.. math::

    D_{II} = \sum_K D_{IK} = \int_\Gamma \Phi_I \, \mathrm{d}\Gamma :

* :math:`g_I / D_{II}` is the physical opening at the node (positive open);
* :math:`\lambda_I \, D_{II}` is a nodal force, and the multiplier :math:`\lambda_I` the contact
  pressure, positive in compression;
* a node with :math:`D_{II} = 0` has no material opposite it.

For linear elements :math:`D_{II} > 0` at every covered node. For quadratic faces it can become
negative under partial coverage; the pressure is then :math:`\lambda_I \operatorname{sgn} D_{II}`,
and the sign is carried explicitly wherever it decides a branch.


The unilateral condition
~~~~~~~~~~~~~~~~~~~~~~~~

The Signorini conditions -- non-negative pressure, non-negative gap, no pressure where there is a
gap -- are written as one non-smooth complementarity function per node,

.. math::

    C_{n,I} = p_I - \max\left(0,\; p_I - c_n \, g_I / D_{II}\right) = 0 ,

so that node :math:`I` is active where :math:`p_I - c_n \, g_I / D_{II} > 0`. A semi-smooth Newton
method -- the primal-dual active set strategy -- re-decides the active set in every iteration
(Hintermüller, Ito & Kunisch 2002; Hüeber & Wohlmuth 2005; Gitterle et al. 2010). Once the set has
settled, or starts to cycle, it is frozen for the rest of the increment.

The parameter ``cn`` is purely algorithmic: it does not change the converged solution, only the path
to it. Left at 0 it is taken as the smallest Young's modulus of the materials adjacent to the
interface.


Three formulations
~~~~~~~~~~~~~~~~~~

All three share the whole geometric pipeline -- search, projection, clipping, segmentation, nodal
normals, coupling matrices -- and differ only in how the discrete condition is enforced
(``formulation``):

``lagrange`` (default)
    The multipliers are unknowns of the global system, one scalar variable per non-mortar node, and
    the system becomes a saddle-point problem. An active node contributes the constraint row
    :math:`g_I = 0` and the forces :math:`-\lambda_I D_{IK} \boldsymbol{n}_I` and
    :math:`+\lambda_I C_{IJ} \boldsymbol{n}_I`, an inactive one the row :math:`\lambda_I = 0`. The
    condition holds exactly at convergence. Each multiplier row is scaled by the nodal factor of Popp
    et al. 2013 (see :ref:`mortar-boundary-rows`).

``penalty``
    No unknowns are added; the pressure is :math:`\varepsilon_N` (``penaltyStiffness``) times the
    pointwise penetration,

    .. math::

        p_I = \max\left(0,\; z_I + \frac{\varepsilon_N}{|D_{II}|} \, g^{\text{pen}}_I\right) ,
        \qquad g^{\text{pen}}_I = -g_I \operatorname{sgn} D_{II} ,

    with :math:`z_I = 0` for pure penalty. :math:`\varepsilon_N` is the classical pointwise penalty
    parameter (a pressure per length), the same quantity as the ``penalty`` of the node- and
    segment-based contacts. Dividing by the nodal weight makes the penetration the same at every
    node for a uniform pressure, so that the contact patch test is passed at any stiffness.

    The law is the one shared by all penalty contacts (:mod:`~edelweissfe.constraints.base.penaltylaw`,
    option ``type``). The above is ``type=linear``, the default. With ``type=quadratic`` the pressure is
    :math:`\tfrac{1}{2}\varepsilon_N d_I^2` of the pointwise penetration :math:`d_I = g^{\text{pen}}_I/|D_{II}|`,

    .. math::

        p_I = \max\left(0,\; z_I + \tfrac{1}{2}\frac{\varepsilon_N}{D_{II}^2} \, g^{\text{pen}}_I
        \left|g^{\text{pen}}_I\right|\right) ,

    whose stiffness :math:`\varepsilon_N d_I` vanishes continuously at first contact instead of
    jumping to :math:`\varepsilon_N`. :math:`\varepsilon_N` is then a pressure per length squared and has
    to be given (it is not derived), and the law is implicit only. For an open gap the law is continued
    as an odd function, which matters only for a lingering augmented estimate :math:`z_I`.

    The clearance :math:`c_0` (option ``clearance``) shifts the law of the pointwise gap, so that the
    contact closes at the gap :math:`c_0`: the weighted penetration becomes
    :math:`g^{\text{pen}}_I + c_0 |D_{II}|`. With ``type=tabular`` the pressure is that of the
    pressure-overclosure table at the pointwise overclosure, :math:`p_I = p(g^{\text{pen}}_I/|D_{II}|)`,
    with the stiffness :math:`p'/|D_{II}|`; on the open side the table is continued with the slope of
    its first segment, so that the round-off band below treats it like the linear law. Both follow
    Abaqus' ``*Surface Behavior`` and are described with the other penalty contacts
    (:doc:`/theory/contact`). A positive clearance widens the contact search by :math:`c_0`.

    A node is active from a trial pressure slightly below zero on, within the round-off band of a
    closed gap, so that a node exactly in contact does not drop out of the active set by noise. Such a
    node carries the full stiffness :math:`\varepsilon_N/|D_{II}|` but no pressure. Where the bodies
    pull it off, a Newton correction opens it by only about :math:`R / (\varepsilon_N/|D_{II}|)`, which
    can still lie within the band; it would stay active without force, and the residual would shrink per
    iteration only by the ratio of the stiffness of the bodies to the penalty stiffness -- Newton would
    stall. A node is therefore carried within the band on the open side only at the first evaluation that
    finds it there in an increment attempt, and released at every later one. Every assembly counts,
    including the trial steps of a line search, so the node may already be released within the first
    Newton iteration. Each augmentation of the augmented Lagrangian starts this count afresh, since it
    shifts the pressures and begins a new equilibrium iteration.

``penalty`` with ``augmentedLagrange``
    As ``penalty``, with the estimate :math:`z_I` advanced by the penalty pressure after each
    converged equilibrium, :math:`z_I \leftarrow \max(0, z_I + \varepsilon_N \delta_I)` with the
    penetration :math:`\delta_I`, and equilibrium re-established (Uzawa; Puso, Laursen & Solberg 2008).
    The converged result then satisfies the condition to ``augmentationTolerance`` and no longer
    depends on :math:`\varepsilon_N`, which only sets how fast the outer loop converges. The increment
    is the penalty pressure of the law (:func:`~edelweissfe.constraints.base.penaltylaw.uzawaPressure`):
    under ``type=quadratic`` :math:`\tfrac{1}{2}\varepsilon_N \delta_I^2`, which transfers the spring force in
    one step; at an open node the estimate is released with the linear measure under both laws. Under
    the quadratic law the outer loop converges slowly, since the stiffness :math:`\varepsilon_N \delta_I` of
    the law vanishes with the penetration the loop drives to zero.


The geometry and the tangent
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The segmentation, the coupling matrices and the nodal normals depend on the configuration. Two modes
are available (``geometryUpdate``); in both the tangent is that of the residual with the geometry
held fixed, i.e. without the derivatives of the normals and of :math:`D` and :math:`C`. In three
dimensions it is not symmetric, since the weighted gap carries the normal at the integration points
and the forces the nodal one.

``frozen`` (default, and always under explicit dynamics)
    The geometry is built once per increment at the last converged configuration and held fixed for
    the increment. The tangent is then exact for the assembled residual and the Newton iteration
    converges quadratically, but the result carries an error of first order in the increment size,
    since the geometry belongs to the start of the increment.

``incomplete`` (implicit solvers only)
    The geometry is rebuilt at every Newton iterate and held fixed within the Newton step (Hartmann
    2007, Section 6.2.4; the *incomplete linearization* of Popp et al. 2010). The converged state
    satisfies the contact conditions in its own configuration, at the price of a slower Newton
    iteration and a more expensive assembly.

``frozen`` is the robust default. ``incomplete`` pays off where the geometry moves substantially within
an increment, e.g. sliding under coarse increments; at slivers of overlap (see
:ref:`mortar-limitations`) the geometry rebuilt in every iteration is not smooth, and the iteration
may then fail where ``frozen`` converges.


Friction in the mortar setting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``mu > 0`` the ``penalty`` formulation adds Coulomb friction, under the implicit and the
explicit solvers (``lagrange`` with ``mu > 0`` is refused). The law -- elastic stick predictor,
radial return onto the cone, consistent tangent, history, anti-chattering, ``slipTolerance`` -- is the
one shared by all contact formulations of EdelweissFE and is described in the friction section of
:doc:`/theory/contact`. A non-mortar node enters it as a contact point with the coefficients
:math:`\boldsymbol{c} = [D_{IK}, -C_{IJ}] / |D_{II}|`, the measure :math:`A = |D_{II}|`, its nodal
normal and its pressure, so that its slip increment is the mortar-weighted slip
:math:`(\boldsymbol{D}\,\Delta\boldsymbol{u}_s - \boldsymbol{C}\,\Delta\boldsymbol{u}_m)_I / |D_{II}|`
(Yang, Laursen & Meng 2005; Puso, Laursen & Solberg 2008). At every rebuild of the geometry the
history is corrected so that a rigid rotation of the contacting pair is not read as slip (the
objective slip of Yang, Laursen & Meng 2005).

The nodal results -- pressure, frictional traction (as a vector), stick/slip state and opening -- are
available through ``getNormalPressures``, ``getTangentialTractions``, ``getSlipStates`` and
``getGaps``, ordered like the node set ``<name>_nonMortarNodes`` that the constraint registers.


Surfaces and integration
------------------------

Segmentation of the overlap
~~~~~~~~~~~~~~~~~~~~~~~~~~~

In three dimensions the overlap is constructed per non-mortar face as in Popp et al. 2010,
Section 4.1:

#. candidate mortar faces are found through a bounding-volume hierarchy (Ericson 2005), whose boxes
   carry a margin for the motion until the next geometry build;
#. an auxiliary plane is set up through the centre of the non-mortar face, with the nodal normals
   interpolated there as its normal;
#. both faces are projected into that plane, and the projections are clipped against each other
   (Sutherland & Hodgman 1974);
#. the overlap is triangulated into integration cells, each integrated with the seven-point rule of
   Dunavant 1985;
#. each integration point is mapped back onto both faces along the auxiliary normal.

Quadratic faces are split into linear sub-segments for the clipping (Popp et al. 2010, Section 4.2;
the decompositions of Puso, Laursen & Solberg 2008), and the integration points are mapped back onto
the curved faces.

In two dimensions the surfaces are lines (``CONLINE2``, ``CONLINE3``) and no clipping is needed. The
segments follow from projecting the end nodes of each element onto the other side along the
continuous normal field (Popp, Gee & Wall 2009, Section 4):

#. the end nodes of the non-mortar element are projected onto the mortar element along their nodal
   normals, Eq. 44;
#. the end nodes of the mortar element are projected onto the non-mortar element along the normal
   field interpolated from the nodal normals, Eq. 45;
#. the segment is the overlap of the non-mortar element with the projected mortar element; each of
   its two ends is either a non-mortar end node or a projected mortar end node, decided by one
   comparison of the projected mortar node with the end of the non-mortar element, so that coinciding
   nodes on matching meshes bound the segment exactly once;
#. each segment is integrated with a three-point Gauss rule, both sides mapped linearly in the
   segment coordinate, Eqs. 46-(48).

Of a quadratic element only the end nodes are projected. The gap is taken along the nodal normal of
each non-mortar node, :math:`\boldsymbol{D}_n = \boldsymbol{D}\,\boldsymbol{n}_j` (Popp et al. 2009,
Eq. 50), rather than along normals at the integration points as in three dimensions. An element
parallel to the projection direction -- the side of a block standing on the interface -- has no
projection and no overlap; a projection that does not converge is reported.


.. _mortar-dual-basis:

The dual basis
~~~~~~~~~~~~~~

The multiplier is discretized in a basis :math:`\Phi` biorthogonal to the (transformed) standard
basis :math:`\tilde N`,

.. math::

    \int_\Gamma \Phi_a \, \tilde N_b \, \mathrm{d}\Gamma = \delta_{ab} \int_\Gamma \tilde N_a \,
    \mathrm{d}\Gamma

(Wohlmuth 2000). This makes the slave coupling diagonal for linear elements, so that a nodal
multiplier belongs to one node and the constraint stays local. The coefficients are computed per face
over the part of the face that is actually integrated (Popp, Seitz, Gee & Wall 2013, Section 4.1;
Cichosz & Bischoff 2011 in two dimensions).

For the quadratic faces ``CONQUAD8``, ``CONTRI6`` and ``CONLINE3`` a basis transformation is applied
first, which shifts a fraction :math:`\alpha` of each mid-side function onto its two corners (Popp,
Wohlmuth, Gee & Wall 2012):

.. math::

    \tilde N_c = N_c + \alpha \left( N_{m_1} + N_{m_2} \right) , \qquad
    \tilde N_m = \left( 1 - 2\alpha \right) N_m .

Without it the corner functions of an eight-node face integrate to :math:`-A/12`, those of a six-node
triangle to zero, and the dual basis would not exist. Popp et al. 2012 require :math:`\alpha > 1/8`
(quad8) and :math:`\alpha > 0` (tri6) for undistorted elements and suggest :math:`1/5`;
:math:`\alpha < 1/2` keeps the transformation regular. EdelweissFE takes :math:`\alpha = 1/3` (the value
of Farah 2018); this is the implementation's choice within the conditions of Popp et al. 2012.
``CONTRI6`` and ``CONLINE3`` are then pointwise non-negative, the corner function of the eight-node face has a
small negative part (minimum :math:`-1/324`, against :math:`-0.0706` at :math:`1/5`). Where :math:`\tilde N`
itself weights the gap (``testFunctions=standard``, :ref:`mortar-test-functions`), ``CONQUAD8`` takes
:math:`\alpha = 3/8`, the smallest value without a negative part, so that the nodal weight of a face covered
only in part is never negative. The dual basis has negative parts by construction and keeps :math:`1/3`,
which moves less of the mid-side weight to the corners (corner and mid-side integrals :math:`5A/36` and
:math:`A/9`, against :math:`A/6` and :math:`A/12` at :math:`3/8`). On hex20 models, the dual basis with
:math:`3/8` lost convergence after the peak of a pull-out test that passes with :math:`1/3`, and an anchor
channel weighted with the standard basis passed its second load drop with :math:`3/8` but not with
:math:`1/3`. ``CONQUAD9`` needs no transformation.
For quadratic faces :math:`D` is not diagonal and is used in full.

Where the covered part of a face is a sliver -- the system :math:`\int \tilde N_a \tilde N_b` of the
integrated part is singular, condition number above :math:`10^{12}` -- no basis biorthogonal on it
exists. The dual basis of the whole face is not biorthogonal on the sliver and gives weights of either
sign (down to :math:`-0.45` of the largest weight on the hex20 model of an anchor channel). Such a face
is weighted with :math:`\tilde N` instead, a Petrov-Galerkin mix of standard and dual weighting in the
sense of Popp, Seitz, Gee & Wall 2013, confined to the slivers; it is reported as a degenerate overlap.


.. _mortar-test-functions:

Test functions of the penalty form
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The weighted gap :math:`g_I = \int \Psi_I \, g` and the rows of :math:`D` and :math:`C` are weighted
with the test functions :math:`\Psi`. ``testFunctions=dual``, the default, takes the dual basis
:math:`\Phi`; under ``formulation=penalty`` the option ``testFunctions=standard`` takes the non-negative
transformed basis :math:`\tilde N` (:math:`\alpha = 3/8` for ``CONQUAD8``) instead, the weighting of the mortar penalty methods of Puso &
Laursen 2004 and Fischer & Wriggers 2005. Both are consistent mortar discretizations of the same
condition; on a given mesh they differ.

``dual``
    For a gap interpolated by :math:`\tilde N` the weighted gap is the nodal gap times the nodal weight:
    the contact conditions of the nodes are decoupled, and :math:`D` is diagonal for linear faces
    (which ``formulation=lagrange`` needs to condense its multipliers, so it always uses ``dual``).
    :math:`\Phi` is negative on part of each face, however. Where a face is covered only in part, the
    biorthogonality on the covered part extrapolates a gap that varies within the face from the covered
    part to the node, and a gap that is nowhere negative can be weighted into a penetration
    (Pinto Carvalho, Couto Carneiro, Andrade Pires & Popp 2023). Faces that end at an edge of the other
    surface, slopes and steps under the face, or curved surfaces discretized differently on the two sides
    make such penetrations large: the hex20 model of an anchor channel (bolt head with slopes, plate
    over a slot) has weighted penetrations of hundreds of millimetres at nodes with 0.1 % coverage in its
    zero increment, and the analysis fails there.
``standard``
    :math:`\tilde N \ge 0`, so the weighted gap is not negative where the pointwise gap is not, also on
    faces covered in part; the anchor channel above runs. The rows couple the conditions of neighbouring
    nodes: a node that closes shifts the weighted gaps of its neighbours. Where the boundary of the contact
    zone moves -- a head lifting off during softening, say -- pairs of neighbouring nodes can switch
    between open and closed from one Newton iteration to the next, and the increment may fail where
    ``dual`` converges (observed on a pull-out test with a damaging concrete, hex8, which ``dual`` solves).

``dual`` is the choice for interfaces whose faces are covered as a whole; ``standard`` for interfaces
with partial coverage and gaps that vary within a face.

The initial adjustment (``adjust``) is a correction of the geometry and measures the opening near each node
with :math:`\tilde N` whichever test functions the analysis uses: it moves only nodes where the surfaces
do overlap. Under ``dual`` the dual weighted gaps can still be negative afterwards -- the dual weighting
of that mesh, not an overclosure (in the anchor-channel model an adjustment to the dual openings moved
nodes by up to 0.8 mm beside gaps of 0.2--0.4 mm).


Nodal normals
~~~~~~~~~~~~~

The normal of a non-mortar node is the average of the unit element normals of the adjacent faces,
each evaluated at the node, normalized again (Popp et al. 2010; Farah 2018):

.. math::

    \boldsymbol{n}_I = \frac{\sum_{e \ni I} \boldsymbol{n}_I^e}{\left\| \sum_{e \ni I}
    \boldsymbol{n}_I^e \right\|} , \qquad
    \boldsymbol{n}_I^e = \frac{\boldsymbol{x}_{,\xi}(\boldsymbol{\xi}_I^e) \times
    \boldsymbol{x}_{,\eta}(\boldsymbol{\xi}_I^e)}{\left\| \boldsymbol{x}_{,\xi}(\boldsymbol{\xi}_I^e)
    \times \boldsymbol{x}_{,\eta}(\boldsymbol{\xi}_I^e) \right\|} .

In 2D the element normal is the tangent turned by -90 degrees. Evaluated at the node, the normal
follows the curvature of quadratic faces. A node whose element normals cancel -- a surface folding back
onto itself, a face of zero size -- has no normal; it is reported and never becomes active. Across a sharp edge -- a
step between a shaft and a head, say -- it averages normals that are far apart and belongs to neither
face: a contact surface should not be carried across such an edge in one piece.


.. _mortar-boundary-rows:

Boundary rows and the choice of sides
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A non-mortar face that the other surface covers only in part integrates its basis functions over the
covered piece alone, so the entries of its rows in :math:`D` and :math:`C` become small. Under
``formulation=lagrange`` each row is therefore scaled by the nodal factor :math:`\kappa_I` of Popp,
Seitz, Gee & Wall 2013, Section 4.2 -- the integrated fraction of the node's faces, one for a fully
covered node -- and the pressure is recovered as :math:`\bar\lambda_I / \kappa_I`. One factor per row
leaves the constraint unchanged. The penalty form needs no scaling: its pressure is a pointwise law of
the penetration.

Which surface is the non-mortar one matters where the surfaces differ in extent. With the **smaller**
surface on the non-mortar side every one of its faces is fully covered, and no boundary row arises at
all (Cichosz & Bischoff 2011 show the effect by exchanging the sides). The decks
``MortarContactPunchEdge`` (favourable choice) and ``MortarContactPartialOverlap`` (unfavourable) are
the same configuration with the two choices.


Explicit dynamics with the mortar contact
-----------------------------------------

Only ``formulation=penalty`` can be integrated explicitly. ``lagrange`` is refused, since its
multipliers carry no inertia and an explicit increment solves no system; ``augmentedLagrange`` is
refused, since its outer loop runs only after a converged implicit equilibrium and would silently
never run.

The geometry is rebuilt every ``contact-update-frequency`` increments of the explicit solver rather
than in every time step, since the segmentation dominates the cost of the constraint and a node moves
far less than a face size in between. Where a contact node has moved, since the last build, by more
than the search boxes were widened for, the geometry is rebuilt at once, so that a fast approach
cannot close a gap the search left out.

A penalty stiffness adds its own frequency, which the element-based critical time step does not
contain. The contact stiffness of one node is rank one, :math:`(\varepsilon_N / |D_{II}|)
\boldsymbol{v}_I \boldsymbol{v}_I^{\mathsf T}` with :math:`\boldsymbol{v}_I = \boldsymbol{w}_I
\otimes \boldsymbol{n}_I`, and Gershgorin's theorem bounds the largest eigenvalue of
:math:`\boldsymbol{M}^{-1}\boldsymbol{K}` (Kulak 1989; Ghesquière-Diérickx et al. 2026):

.. math::

    \omega^2 \le \varepsilon_N R , \qquad
    R = \max_a \frac{1}{m_a} \sum_I \frac{|v_{I,a}| \, \|\boldsymbol{v}_I\|_1}{|D_{II}|} ,
    \qquad
    \Delta t \le \frac{2}{\sqrt{\varepsilon_N R}} .

The explicit solver bounds its time increment with the stiffness of the constraints after every evaluation of
the net force (:doc:`criticaltimestep`, the bound of the tangent of the constraint). Without a given
``penaltyStiffness`` the stiffness is adapted to the time increment instead: it is derived as half the largest value
the current time increment can carry, :math:`\varepsilon_N = 2/(\Delta t^2 R)`, re-derived at every geometry
rebuild. The solver's bound is not this one: it takes the rows of the tangent itself together with the elements at
the degrees of freedom they share, so that it may still lower the time increment somewhat (the explicit mortar decks
run with time increments about 8 % smaller than before the bound). A given value that exceeds the constraint's bound
is reported. With friction the tangential stick spring shares the bound row by row.

In two dimensions the integrals of :math:`\mathbf{D}`, :math:`\mathbf{M}` and the gap matrices are taken over
the area of the non-mortar element: its length times the thickness of the plane section, or, in an axisymmetric model
(``*job, domain=axisymmetric``), its ring area :math:`\int 2 \pi R \, \mathrm{d}s` with :math:`R = x_1` of the
reference coordinates. The dual basis is then made biorthogonal with respect to :math:`2 \pi R \, \mathrm{d}s`, so
that :math:`\mathbf{D}` stays diagonal.

Every closed node carries a viscous damper in parallel to its normal spring, ``contactDamping``
(0.03 unless given, the Abaqus/Explicit default) times the critical damping of the node, as for the
other penalty contacts (see :doc:`/theory/contact`, "Viscous contact damping"). It removes the ringing
of the undamped penalty spring, which the Coulomb cone otherwise averages into a too-low frictional
resistance.


Mesh refinement and restart
---------------------------

The constraint follows an h-adaptive refinement of either surface: the surface element generator
regenerates the contact elements, and the constraint rebuilds its contact system from them before the
next increment. A node that survives the refinement keeps its state (frictional history, augmented
estimate, active-set entry, multiplier); a new node takes the frictional history and the augmented
estimate interpolated from the old face it lies on, and the history is returned onto the friction cone
at the next rebuild. Under ``formulation=lagrange`` the scalar variables are re-created. A restart of a
refined run replays the refinement first and then restores the contact state by node label.


.. _mortar-usage:

Using the mortar contact
------------------------

Setting up the two surfaces
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both surfaces are element sets of contact elements. They are usually generated from surfaces of the
solids by :mod:`~edelweissfe.generators.surfaceelementgenerator` with ``facets=wholeFace``, which
creates one contact element per solid face on the solid's own nodes, collected in the element set
``<name>_facets``:

.. list-table::
    :header-rows: 1
    :widths: 40 30 30

    * - solid elements
      - face
      - contact element
    * - two-dimensional, linear
      - two-node line
      - ``CONLINE2``
    * - two-dimensional, quadratic
      - three-node line
      - ``CONLINE3``
    * - ``hexa8``
      - four-node quadrilateral
      - ``CONQUAD4``
    * - ``hexa20``
      - eight-node quadrilateral
      - ``CONQUAD8``

The constraint also accepts ``CONQUAD9``, ``CONTRI3`` and ``CONTRI6``, but since EdelweissFE has no
solid elements with such faces, they can only come from a hand-written element set.

In two dimensions the faces are the edges of the plane elements (``CPE4``/``CPS4`` give ``CONLINE2``,
``CPE8``/``CPS8`` give ``CONLINE3``), and the surfaces are given exactly as in three dimensions: a
block from ``planeRectQuad`` provides ``<name>_bottom``, ``<name>_right``, ``<name>_top`` and
``<name>_left``, and a ``*surface`` lists element sets with their edge numbers (see
:ref:`contact-2d-surfaces`). The deck ``MortarContactPatch2DMatching`` is a complete 2D example.

The constraint checks the two sets when it is created and when the geometry is first built:

* both must contain contact elements only, and they must not share a node -- two surfaces glued
  together are not a contact problem (use a tie constraint);
* each surface must be consistently wound, and the non-mortar normals must point towards the mortar
  surface; otherwise a warning names the offending facets (inverted facets or swapped sides).

**Which surface is the non-mortar one** is the most important decision of the setup. The constraint
acts on the non-mortar side: its nodes carry the gaps, the pressures and, under
``formulation=lagrange``, the unknowns. Put the **smaller** surface there, so that it is covered by
the other one everywhere (see :ref:`mortar-boundary-rows`); a non-mortar surface that extends beyond
a loaded mortar surface attracts part of the force onto its nodes outside the contact zone (see
:ref:`mortar-limitations`).

A contact surface should not run across a sharp edge of the body (see the nodal normals above). The
constraint registers its non-mortar nodes, in the order of its results, as the node set
``<name>_nonMortarNodes``.


A first example
~~~~~~~~~~~~~~~

Two blocks generated by ``boxGen`` (here ``lower`` and ``upper``), the top face of the lower block
as the non-mortar side and the bottom face of the upper one as the mortar side, with the default
Lagrange multiplier formulation::

    *modelGenerator, generator=surfaceElementGenerator, name=gen1
    surface = lower_top
    name    = nonMortarSurf
    facets  = wholeFace

    *modelGenerator, generator=surfaceElementGenerator, name=gen2
    surface = upper_bottom
    name    = mortarSurf
    facets  = wholeFace

    *constraint, name=contact, type=mortarcontact
    nonMortarSurface=nonMortarSurf_facets
    mortarSurface=mortarSurf_facets
    formulation=lagrange

Nothing else has to be set: ``cn`` (and, for the penalty forms, ``penaltyStiffness``) are derived from
the adjacent materials and the mesh, and the values used are written to the journal once, when the
geometry is first built. Where the surfaces start apart, ``penaltyStiffness`` is derived at the first
build at which they overlap and reported then.


Options
~~~~~~~

The complete descriptions are listed under :doc:`/model/constraints` (``mortarcontact``); in short:

.. list-table::
    :header-rows: 1
    :widths: 24 14 62

    * - option
      - default
      - meaning
    * - ``nonMortarSurface``
      - required
      - element set of the non-mortar (slave) surface
    * - ``mortarSurface``
      - required
      - element set of the mortar (master) surface
    * - ``field``
      - ``displacement``
      - the field the constraint acts on
    * - ``formulation``
      - ``lagrange``
      - ``lagrange`` (multipliers, exact) or ``penalty``
    * - ``testFunctions``
      - ``dual``
      - weighting of the gap and of :math:`D`, :math:`C`: ``dual`` or, ``penalty`` only, ``standard`` (see
        :ref:`mortar-test-functions`)
    * - ``geometryUpdate``
      - ``frozen``
      - ``frozen`` (geometry of the last converged state, per increment) or ``incomplete`` (rebuilt
        at every Newton iterate); implicit solvers only, explicit dynamics always uses ``frozen``
    * - ``cn``
      - 0 (derived)
      - parameter of the active-set test, ``lagrange`` only; a stress per length
    * - ``penaltyStiffness``
      - 0 (derived)
      - :math:`\varepsilon_N`, pressure per unit penetration (per unit penetration squared under
        ``type=quadratic``, where it must be given), ``penalty`` only
    * - ``type``
      - ``linear``
      - normal penalty law of ``penalty``: ``linear``, ``quadratic`` or ``tabular``
        (:mod:`~edelweissfe.constraints.base.penaltylaw`); ``quadratic`` and ``tabular`` are implicit
        only
    * - ``pressureOverclosureTable``
      - not given
      - file of the pressure-overclosure table of ``type=tabular`` (Abaqus' ``*Surface Behavior,
        pressure-overclosure=TABULAR``), ``penalty`` only
    * - ``clearance``
      - 0
      - Abaqus' clearance :math:`c_0`: the contact closes at the pointwise gap :math:`c_0`; ``penalty``
        without ``augmentedLagrange`` only
    * - ``augmentedLagrange``
      - ``False``
      - outer correction loop for ``penalty``; implicit solvers only
    * - ``augmentationTolerance``
      - 1e-6
      - relative change of the pressure estimate that ends the outer loop
    * - ``maxAugmentations``
      - 10
      - largest number of outer iterations per increment
    * - ``mu``
      - 0
      - Coulomb friction coefficient, ``penalty`` only
    * - ``tangentPenalty``
      - 0 (= :math:`\varepsilon_N`)
      - stick stiffness, a traction per unit slip
    * - ``slipTolerance``
      - 0.005 implicit, off explicit
      - elastic slip as a fraction of the facet size; replaces ``tangentPenalty`` by a
        pressure-proportional stiffness (implicit solvers; Abaqus' default). ``0`` keeps the constant
        stiffness, a given ``tangentPenalty`` too
    * - ``contactDamping``
      - 0.03 explicit
      - viscous damping of the normal contact spring as a fraction of critical damping, explicit
        dynamics only (see :doc:`/theory/contact`, "Viscous contact damping")
    * - ``adjust``
      - not given
      - strain-free initial adjustment, as Abaqus' ``*Contact Pair, ADJUST``: non-mortar nodes within
        this distance of the mortar surface, and the overclosed ones, are moved onto it before the
        analysis starts, first node-wise, then to zero opening in the weighted sense of the standard
        basis (see :ref:`mortar-test-functions` and :doc:`/theory/contact`, "Parameter guidance")

An option that the chosen formulation does not use (``cn`` under ``penalty``, ``penaltyStiffness``
and ``type`` under ``lagrange``) is reported as ignored.


Which formulation
~~~~~~~~~~~~~~~~~

.. list-table::
    :header-rows: 1
    :widths: 28 24 24 24

    * -
      - ``lagrange``
      - ``penalty``
      - ``penalty`` + ``augmentedLagrange``
    * - non-penetration
      - exact
      - up to :math:`p/\varepsilon_N`
      - up to ``augmentationTolerance``
    * - extra unknowns
      - one per non-mortar node
      - none
      - none
    * - result depends on :math:`\varepsilon_N`
      - --
      - yes
      - no
    * - friction (``mu > 0``)
      - no
      - yes
      - yes
    * - implicit solvers
      - yes
      - yes
      - yes
    * - explicit dynamics (``NED``)
      - no
      - yes
      - no

* ``lagrange`` is the reference when no friction is needed. Its unknowns make the system a saddle
  point; they are ordinary scalar variables of the model and are therefore part of the convergence
  check, the restart and the regression references.
* ``penalty`` keeps the system size. The interface behaves like a stiff layer: the penetration is the
  pressure divided by :math:`\varepsilon_N`, uniformly over the interface. It is the only choice for
  friction and for explicit dynamics.
* ``penalty`` with ``augmentedLagrange`` removes that compliance at the cost of re-solving the
  equilibrium a few times per increment.


Choosing the parameters
~~~~~~~~~~~~~~~~~~~~~~~

``cn``
    Best left at its default, the smallest Young's modulus of the materials adjacent to the interface.
    It does not change the converged solution, only how quickly the active set settles. If the journal
    reports that no Young's modulus was found (e.g. for a material without one), a fallback is used
    and ``cn`` should be set. Since its unit is a stress per length, the default suits models whose
    lengths are of order one; for a model in much larger or smaller units it may need scaling.

``penaltyStiffness``
    Left at 0 it is derived as :math:`\varepsilon_N = 10\,E/h`, with :math:`E` the smallest adjacent
    Young's modulus and :math:`h` the characteristic face size of the non-mortar surface, at the first
    overlap of the surfaces. The literature gives the scale, not a value: Ghesquière-Diérickx et al.
    2026 quote :math:`\alpha E/h` with :math:`\alpha` between :math:`10^1` and :math:`10^4`, and
    Wriggers 2006, Remark 6.4, recommends choosing the penalty with the mesh size. The factor 10 is
    the default of the linear penalty method of Abaqus/Standard, "10 times a representative underlying
    element stiffness" (Abaqus Interactions Guide 2026x, "Contact Constraint Enforcement Methods in
    Abaqus/Standard"); reading that stiffness per unit area as :math:`E/h` is this implementation's. A
    larger value reduces the penetration and worsens the conditioning of the system (Wriggers 2006,
    Section 6.3.2): the residual then stalls at a higher round-off floor, which a fixed absolute
    residual tolerance may not reach. It is the same quantity as the
    ``penalty`` of :mod:`~edelweissfe.constraints.nodetodeformablesurfacepenalty` and
    :mod:`~edelweissfe.constraints.surfacetodeformablesurfacepenalty`, so a value may be carried
    between them. Under explicit dynamics it is bounded by the time increment (see the section on
    explicit dynamics above).

``augmentationTolerance``, ``maxAugmentations``
    The defaults suit most cases. With the augmented loop the converged result no longer depends on
    :math:`\varepsilon_N`; a larger :math:`\varepsilon_N` only makes the loop converge in fewer
    iterations. Reaching ``maxAugmentations`` is reported: the increment was then accepted on a
    pressure estimate that had not settled.

``geometryUpdate``
    ``frozen`` is the robust default: quadratic Newton convergence and the cheapest assembly; the
    error of holding the geometry over an increment shrinks with the increment size. ``incomplete``
    makes the result independent of the increment size, for large sliding or rotation within an
    increment, at a linear Newton rate and with the risk described under :ref:`mortar-limitations`.

``mu``, ``tangentPenalty``, ``slipTolerance``
    With friction under the implicit solvers, ``slipTolerance`` is 0.005 unless given (the default of
    the Abaqus penalty friction, Abaqus Interactions Guide 2026x, "Frictional Behavior"): it lets every
    sticking node slip elastically by up to that fraction of the facet size, whatever its pressure,
    and keeps the stick/slip state of lightly loaded nodes from chattering. The history is then the
    elastic slip, so stick or slip does not follow the changes of the nodal pressure within the
    Newton iteration (see the friction section of :doc:`/theory/contact`). ``tangentPenalty`` (or
    ``slipTolerance=0``) selects the constant stick stiffness instead; its default follows
    :math:`\varepsilon_N`, which is also the default under explicit dynamics.

Element type
    ``CONQUAD8`` is the quadratic face to prefer. ``CONQUAD9`` receives no basis transformation, and
    its nodal weights can turn negative under partial coverage (reported).


Implicit solvers
~~~~~~~~~~~~~~~~

The constraint needs no solver option of its own. What happens inside the solver:

* The active set is re-decided in every Newton iteration (semi-smooth Newton); once it has settled
  it is frozen for the rest of the increment. If it has not settled after 20 iterations it is frozen
  as it is, and this is reported -- the increment then converged on a set that was not confirmed; a
  smaller increment is the remedy.
* Under ``frozen`` the geometry is rebuilt once per increment at the last converged state. A gap that
  closes within one increment by more than the search margin is not seen until the next increment;
  such a motion is reported, and smaller increments are the remedy.
* Under ``formulation=penalty`` an increment is never accepted on its first, extrapolated state, since
  the contact forces of that state have not been equilibrated.
* The augmented loop runs after each converged equilibrium of an increment; the solver then iterates
  again until the estimate has settled.
* Under ``formulation=lagrange`` the residual of a multiplier row is a weighted gap, a length times an
  area, checked against the absolute tolerance of the scalar variables (``fluxResidualTolerance``,
  entry ``scalar variables``, changed with ``*updateConfiguration``). For models far above unit
  length this bound can fall below the rounding of the gap, and the tolerance has to be raised.


With the explicit solver
~~~~~~~~~~~~~~~~~~~~~~~~

With the explicit solver ``NED`` use ``formulation=penalty`` (with or without ``mu``). The solver
option ``contact-update-frequency`` sets after how many increments the geometry is rebuilt at the
latest; it is rebuilt earlier where the nodes move beyond the search margin. A smaller value follows
the changing geometry more closely and costs more. ``penaltyStiffness`` is best left at 0: it is
then derived from the stability bound of the current time increment and re-derived when the
geometry is rebuilt. A given value above that bound is reported together with the factor by which it
or the ``courant-number`` would have to be lowered::

    *solver, solver=NED, name=theSolver
    expect-second-order-fields="displacement"
    courant-number=0.8
    contact-update-frequency=10

    *constraint, name=contact, type=mortarcontact
    nonMortarSurface=nonMortarSurf_facets
    mortarSurface=mortarSurf_facets
    formulation=penalty


Output of the contact results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The nodal results are available as functions of the constraint, ordered like the node set
``<name>_nonMortarNodes``, and can be written with ``>>fromExpression`` like any other field output:

``getNormalPressures()``
    contact pressure, positive in compression (under ``lagrange`` the multiplier, recovered as a
    traction);
``getTangentialTractions()``
    frictional traction vector in global components, shape ``(nodes, dimension)``;
``getSlipStates()``
    0 open, 1 stick, 2 slip;
``getGaps()``
    normal opening, positive open, negative penetrating.

For example (the constraint named ``contact``)::

    *fieldOutput
    >>fromExpression, name=contactPressure, nSet=contact_nonMortarNodes, expression='model.constraints["contact"].getNormalPressures()'
    >>fromExpression, name=contactSlipState, nSet=contact_nonMortarNodes, expression='model.constraints["contact"].getSlipStates()'

At a node whose faces are covered only by a thin strip, the pressure is the coefficient of a dual
shape function over a small support and can exceed the pressure around it; the force the node
transmits is correct. The resultant contact force is most easily checked through the reaction forces
of the supports.


Messages and what to do about them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each warning is written once per constraint.

.. list-table::
    :header-rows: 1
    :widths: 45 55

    * - message (short)
      - meaning and remedy
    * - surfaces share nodes (error)
      - the two sets touch; contact needs two separate meshes
    * - inconsistently wound / normals point away from the mortar surface
      - inverted facets or swapped sides; check the surfaces passed to the generator
    * - no Young's modulus found, fallback used
      - set ``cn`` or ``penaltyStiffness`` explicitly
    * - active set frozen by the iteration cap
      - the active set did not settle; reduce the increment size
    * - converged active set not self-consistent
      - nodes would change their state after convergence; reduce the increment size
    * - augmented Lagrange stopped at ``maxAugmentations``
      - raise ``maxAugmentations`` or ``penaltyStiffness``, or reduce the increment
    * - contacting nodes with < 1 % coverage
      - non-mortar nodes at the edge of the contact zone; put the smaller surface on the non-mortar side
    * - nodes with negative mortar weight
      - ``CONQUAD9`` faces under partial coverage, and slightly ``CONQUAD8`` faces with ``dual`` (the
        corner function has a small negative part at :math:`\alpha = 1/3`); prefer ``CONQUAD8``, or the
        smaller surface as non-mortar
    * - non-convex sub-segment / Gauss point projection not converged
      - strongly distorted faces; the result is less accurate there
    * - degenerate overlap, standard basis used there
      - a face covered by a sliver only; its rows are weighted with :math:`\tilde N` (see
        :ref:`mortar-dual-basis`)
    * - penalty stiffness needs a smaller time increment
      - explicit dynamics: lower ``penaltyStiffness`` or ``courant-number`` by the factor given
    * - contact nodes moved by more than the search reserve within an increment
      - implicit, ``frozen``: a contact closing within the increment may be missed; reduce the increment
        size


Verification
------------

* **Patch tests** -- a constant pressure across a non-matching interface, against the closed-form
  uniaxial solution, in two and three dimensions and in both element orders
  (``MortarContactPatch``, ``MortarContactPatchQuadratic``, ``MortarContactPatchHexa8``,
  ``MortarContactPatchHexa20``): displacements to round-off, contact pressure exact at every node.
  ``MortarContactPatchHexa8`` works at a hundred times the length scale of the others.
* **Unilateral condition** -- ``MortarContactSeparation`` (closing, separating and closing again),
  ``MortarContactTilted`` (an interface partly closed and partly open; ``tests/test_mortarsignorini.py``
  checks the Signorini conditions of its converged state), ``MortarContactPartialOverlap`` and
  ``MortarContactPunchEdge`` (partial coverage, the two choices of sides).
* **Penalty and augmented Lagrange** -- ``MortarContactPenaltyHexa20``.
* **Friction** -- ``MortarContactFrictionSlide`` (implicit) and ``NEDMortarContactFriction``
  (explicit); ``tests/test_mortarfriction.py``, and ``tests/test_contactfriction_consistency.py`` for the
  shared law across the three contact formulations.
* **Explicit dynamics** -- ``NEDMortarContact``; the stability bound in ``tests/test_mortarcontact.py``.
* **Two dimensions** -- the 2D counterparts ``MortarContactPatch2DMatching`` (a matching quadratic
  interface, every node on a node of the other side), ``MortarContactPenalty2D``,
  ``MortarContactFrictionSlide2D``, ``MortarContactSeparation2D``, ``MortarContactPartialOverlap2D``
  and ``NEDMortarContact2D``; the Signorini and friction-cone checks run on them too, and the 2D
  segmentation, tangent and stability bound are tested on CONLINE2/CONLINE3 lines in
  ``tests/test_mortarcontact.py``.
* **Tangent** -- against central differences of the residual with the geometry held fixed, for all
  seven contact element types, both formulations, and friction in stick and slip
  (``tests/test_mortarcontact.py``); the increment-size independence of ``incomplete`` in
  ``tests/test_mortargeometryupdate.py``.
* **Building blocks** -- clipping, triangulation, coupling matrices and their row-sum identity
  :math:`\sum_K D_{IK} = \sum_J C_{IJ}`, coverage, dual basis and basis transformation
  (``tests/test_mortarcontact.py``, ``tests/test_contactelement.py``).
* **Refinement and restart** -- ``tests/test_contact_amr_restart.py``.
* **Robustness on a real geometry** -- the defects found on the hex20 model of an anchor channel, one
  class each in ``tests/test_mortarrobustness.py``: exact broad phase, Gauss points within the reach of
  the search, node-wise and weighted adjustment (both test functions), the sparsity pattern from the
  first increment and under ``incomplete``, sets shared by more than 255 nodes, dual weights under partial
  coverage and on slivers, the weighting of ``standard`` and the option itself.


.. _mortar-limitations:

Known limitations
-----------------

Slivers at the end of a loaded surface
    Where the mortar surface ends while still transmitting full pressure (a flat punch, a bearing
    plate) and the non-mortar surface continues beyond it, the faces just outside the punch tilt under
    load and acquire a sliver of overlap. Their nodes are constrained like any other, and part of the
    force (a few percent, decreasing slowly under refinement) lands on them. The total force is
    unaffected. It does not arise with the smaller surface on the non-mortar side.

Non-smooth geometry under ``geometryUpdate=incomplete``
    At slivers and where edges of the two meshes coincide, the clipped geometry changes
    non-smoothly with the displacements; rebuilt in every Newton iteration, this can keep the
    iteration from converging (in particular for very stiff penalties), where ``frozen`` converges.

Curved edges of quadratic faces
    The integration cells follow the chords of the linear sub-segments, so a uniform pressure is
    transferred exactly only up to the quadrature of the cells that straddle a curved edge.

Not implemented
    Self-contact, friction under ``formulation=lagrange``, condensation of the multipliers.


Sources of the mortar formulation
---------------------------------

* B. I. Wohlmuth, *A mortar finite element method using dual spaces for the Lagrange multiplier*,
  SIAM J. Numer. Anal. **38** (2000) 989--1012.
* B. Yang, T. A. Laursen, X. Meng, *Two dimensional mortar contact methods for large deformation
  frictional sliding*, Int. J. Numer. Methods Eng. **62** (2005) 1183--1225.
* M. A. Puso, T. A. Laursen, J. Solberg, *A segment-to-segment mortar contact method for quadratic
  elements and large deformations*, Comput. Methods Appl. Mech. Eng. **197** (2008) 555--566.
* S. Hüeber, B. I. Wohlmuth, *A primal-dual active set strategy for non-linear multibody contact
  problems*, Comput. Methods Appl. Mech. Eng. **194** (2005) 3147--3166.
* M. Hintermüller, K. Ito, K. Kunisch, *The primal-dual active set strategy as a semismooth Newton
  method*, SIAM J. Optim. **13** (2002) 865--888.
* A. Popp, M. W. Gee, W. A. Wall, *A finite deformation mortar contact formulation using a primal-dual
  active set strategy*, Int. J. Numer. Methods Eng. **79** (2009) 1354--1391.
* A. Popp, M. Gitterle, M. W. Gee, W. A. Wall, *A dual mortar approach for 3D finite deformation
  contact with consistent linearization*, Int. J. Numer. Methods Eng. **83** (2010) 1428--1465.
* M. Gitterle, A. Popp, M. W. Gee, W. A. Wall, *Finite deformation frictional mortar contact using a
  semi-smooth Newton method with consistent linearization*, Int. J. Numer. Methods Eng. **84** (2010)
  543--571.
* T. Cichosz, M. Bischoff, *Consistent treatment of boundaries with mortar contact formulations using
  dual Lagrange multipliers*, Comput. Methods Appl. Mech. Eng. **200** (2011) 1317--1332.
* A. Popp, B. I. Wohlmuth, M. W. Gee, W. A. Wall, *Dual quadratic mortar finite element methods for 3D
  finite deformation contact*, SIAM J. Sci. Comput. **34** (2012) B421--B446.
* A. Popp, A. Seitz, M. W. Gee, W. A. Wall, *Improved robustness and consistency of 3D contact
  algorithms based on a dual mortar approach*, Comput. Methods Appl. Mech. Eng. **264** (2013) 67--80.
* S. Hartmann, *Kontaktanalyse dünnwandiger Strukturen bei großen Deformationen*, Dissertation,
  Bericht Nr. 49, Institut für Baustatik und Baudynamik, Universität Stuttgart, 2007.
* P. Farah, A. Popp, W. A. Wall, *Segment-based vs. element-based integration for mortar methods in
  computational contact mechanics*, Comput. Mech. **55** (2015) 209--228.
* M. A. Puso, T. A. Laursen, *A mortar segment-to-segment contact method for large deformation solid
  mechanics*, Comput. Methods Appl. Mech. Eng. **193** (2004) 601--629.
* K. A. Fischer, P. Wriggers, *Frictionless 2D contact formulations for finite deformations based on the
  mortar method*, Comput. Mech. **36** (2005) 226--244.
* R. Pinto Carvalho, A. M. Couto Carneiro, F. M. Andrade Pires, A. Popp, *An efficient algorithm for
  rigid/deformable contact interaction based on the dual mortar method*, Comput. Mech. **71** (2023),
  doi:10.1007/s00466-022-02226-2.
* P. Farah, *Mortar methods for computational contact mechanics including wear and general volume
  coupled problems*, Dissertation, Technische Universität München, 2018.
* P. Wriggers, *Computational Contact Mechanics*, 2nd ed., Springer, 2006.
* I. E. Sutherland, G. W. Hodgman, *Reentrant polygon clipping*, Commun. ACM **17** (1974) 32--42.
* D. A. Dunavant, *High degree efficient symmetrical Gaussian quadrature rules for the triangle*,
  Int. J. Numer. Methods Eng. **21** (1985) 1129--1148.
* C. Ericson, *Real-Time Collision Detection*, Morgan Kaufmann, 2005.
* Dassault Systèmes, *Abaqus Interactions Guide 2026x*: "Contact Damping", "Frictional Behavior",
  "Contact Constraint Enforcement Methods in Abaqus/Standard"; *Abaqus Keywords Guide 2026x*:
  ``*FRICTION``; *Abaqus Theory Guide 2026x*: "Coulomb friction".
* Ansys, *LS-DYNA Theory Manual R16*, 2025, Section 30.11 (Contact damping).
* R. F. Kulak, *Critical time step estimation for three-dimensional explicit impact analysis*, Argonne
  National Laboratory, CONF-8907161, 1989.
* Y.-J. Kwon, J.-G. Kim, S. S. Cho, J. A. González, *A general bipenalty formulation for explicit
  contact-impact analysis with a parameter selection criterion*, Int. J. Numer. Methods Eng. **126**
  (2025) e7614.
* T. Ghesquière-Diérickx, J.-F. Molinari, G. Anciaux, *Stability of extrinsic cohesive zone model with
  penalty-based contact in explicit dynamic fragmentation simulations*, Mech. Mater. **215** (2026)
  105581.
