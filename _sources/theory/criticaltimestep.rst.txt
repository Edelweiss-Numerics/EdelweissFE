Theory: the critical time step of an explicit analysis
======================================================

An explicit analysis (``NED``, :doc:`/analysis/solvers`) solves no system of equations: it divides the net force by a
lumped mass and steps on. The price is that it is stable only below a time increment, the *critical time step*. This
page explains where that limit comes from, why EdelweissFE estimates it instead of computing it, how the estimates of
the parts of a model are combined, what penalty constraints add to them, what the estimates do not see, and when each
estimate is taken anew. The code is :mod:`~edelweissfe.solvers.base.criticaltimestep`.

Where the limit comes from
--------------------------

Linearize the equation of motion about the current state, :math:`\boldsymbol{M}\ddot{\boldsymbol{u}} +
\boldsymbol{C}\dot{\boldsymbol{u}} + \boldsymbol{K}\boldsymbol{u} = \boldsymbol{0}`, with the lumped (diagonal) mass
:math:`\boldsymbol{M}`, damping :math:`\boldsymbol{C}` and the tangent stiffness :math:`\boldsymbol{K}`. In the
eigenvectors of :math:`\boldsymbol{M}^{-1}\boldsymbol{K}` it falls apart into single oscillators
:math:`\ddot{q} + \omega^2 q = 0`. The central difference method applied to one of them,

.. math::

   q_{n+1} - 2 q_n + q_{n-1} = -\omega^2 \Delta t^2 q_n ,

has the amplification factors :math:`z` with :math:`z^2 - (2 - \omega^2\Delta t^2) z + 1 = 0`. Their product is one;
they stay on the unit circle -- the oscillation neither grows nor decays -- as long as :math:`|2 - \omega^2 \Delta t^2|
\le 2`, i.e. :math:`\omega \Delta t \le 2`. Beyond, one of them is real and larger than one, and that mode grows
without bound. The whole system is stable if its highest mode is:

.. math::

   \Delta t \le \Delta t_\mathrm{crit} = \frac{2}{\omega_\mathrm{max}}, \qquad
   \omega_\mathrm{max}^2 = \lambda_\mathrm{max}(\boldsymbol{M}^{-1}\boldsymbol{K}) .

The damping does not lower this limit in ``NED``, which takes the damping force with the mean of the velocities before
and after the update. (The stabilization of V-NSNI particles does, a damping inside their internal force: see "The
damping in the internal force of the particles" below.) A field with a damping but no inertia (a first-order nonlocal
field) is integrated by forward Euler, :math:`\boldsymbol{C}\dot{\boldsymbol{u}} + \boldsymbol{K}\boldsymbol{u} =
\boldsymbol{0}`, stable for :math:`\Delta t \le 2/\lambda_\mathrm{max}(\boldsymbol{C}^{-1}\boldsymbol{K})`.

Why bounds, not eigenvalues
---------------------------

:math:`\omega_\mathrm{max}` of the assembled system is one eigenvalue of a matrix the explicit method otherwise never
assembles. Computing it -- by a few power or Lanczos iterations on the assembled tangent -- costs more than many
increments, and it changes as the state changes. What the method needs is not the eigenvalue but a time increment that
is *safe*: a lower bound of :math:`\Delta t_\mathrm{crit}`, from an upper bound of :math:`\omega_\mathrm{max}`, at a
cost small against an increment. Two such bounds are used:

* **The element eigenvalue inequality.** The highest frequency of an assembled mesh is not larger than the highest
  frequency of its elements, each taken alone with its own lumped mass:
  :math:`\omega_\mathrm{max}^2 \le \max_e \lambda_\mathrm{max}(\boldsymbol{M}_e^{-1}\boldsymbol{K}_e)` (the Rayleigh
  quotient of the mesh is a weighted mean of the elements' quotients). An element's eigenvalue problem is small, and
  Marmot bounds it with the element's own strain operator and the largest wave speed of its material, which holds for
  every element order and distortion of the geometry it is taken on -- where the classic "element length over wave
  speed" is exact only for a linear bar. A finite-strain element of Marmot takes its reference geometry, with the
  wave speed at its current deformation: for a strongly deformed element, that no longer bounds its eigenvalue, and
  the elements' policy rests on an assumption (see "When an estimate is taken anew").
* **Row sums.** The particles of a meshfree model (RKPM) have no such inequality: the stiffness of a particle couples
  nodes at which its own lumped mass vanishes. Every eigenvalue :math:`\lambda` of a matrix is bounded by its largest
  absolute row sum (Gershgorin), and more sharply by the Collatz-Wielandt bound of its absolute value with positive
  weights. EdelweissMeshfree applies it to the mass-scaled stiffness :math:`\boldsymbol{M}^{-1/2}\boldsymbol{K}
  \boldsymbol{M}^{-1/2}` with weights per field -- or, with ``carry-critical-time-step-weights``, with weights carried
  from estimate to estimate and refined by one step of the power iteration each time
  (:class:`~edelweissfe.solvers.base.criticaltimestep.CriticalTimeStepOfEntitiesWithOwnInertia`, "Carried weights")
  --, and Marmot bounds the row sums of every particle without assembling its stiffness (EdelweissMeshfree,
  ``MPMDiscreteSystem.criticalTimeStepOfEntitiesWithOwnInertia``).

Both are bounds from above for :math:`\omega_\mathrm{max}`, so the time increment they give is safe; how far below the
true limit it lies is the price of not computing the eigenvalue.

**Words.** A *bound* is on the side of the eigenvalue: an upper bound of :math:`\omega_\mathrm{max}^2`, as the
element eigenvalue inequality, Gershgorin's or Collatz-Wielandt's give it. An *estimate* is on the side of time: a
part's lower bound of its critical time step, made from such a bound
(:class:`~edelweissfe.solvers.base.criticaltimestep.CriticalTimeStepEstimate`). The *time increment* is what a step
takes, at most ``courant-number`` times the critical time step. The code, its options and its journal use these words
in this sense only.

How the parts combine
---------------------

A model may hold finite elements and particles. Their degrees of freedom are disjoint -- ``NED`` refuses a node that
both would carry -- so the matrix :math:`\boldsymbol{M}^{-1}\boldsymbol{K}` of the model is block diagonal in the two
parts, its eigenvalues are those of the parts, and the critical time step of the model is the **smallest** of the
parts' (as far as the parts' own stiffness goes; what penalty constraints add is explained below):

.. math::

   \Delta t = \text{courant-number} \times \min\left(\Delta t_\mathrm{crit}^\mathrm{elements},\,
   \Delta t_\mathrm{crit}^\mathrm{particles}\right) .

``courant-number`` is the one safety factor: the fraction of the estimated limit the analysis runs at. A part gives
its estimate as an object (:class:`~edelweissfe.solvers.base.criticaltimestep.CriticalTimeStepEstimate`), whose value
is the part's critical time step, and which, in a derived class, also holds what it was made from: what is added to a
part's stiffness can be added to its estimate there
(:class:`~edelweissfe.solvers.base.criticaltimestep.CriticalTimeStepEstimateOfTheDofs`). With penalty constraints, a
third value joins the minimum (below). It is not the constraints' own: it is the critical time step of the parts *with*
the constraints' rows added at the degrees of freedom they couple, never above the parts' own estimates
(:class:`~edelweissfe.solvers.base.criticaltimestep.CriticalTimeStepWithThePenaltyConstraints` says why the minimum
with the parts is kept all the same).

**The damping in the internal force of the particles.** The stabilization of V-NSNI particles is a damping: it is a
part of their internal force, formed from the velocity of the increment just taken,
:math:`\boldsymbol{v}_{n-1/2}`, and acts on the velocity :math:`\boldsymbol{v}_{n+1/2}`. Unlike the damping ``NED``
takes with the mean of the two, it lowers the stability limit. With the mass-scaled stiffness :math:`\boldsymbol{K}` and
damping :math:`\boldsymbol{C}`, the mode that changes its sign from increment to increment neither grows nor decays for

.. math::

   \lambda_\mathrm{max}\left(\Delta t^2\, \boldsymbol{K} + 2 \Delta t\, \boldsymbol{C}\right) = 4 ,

which is :math:`2/\omega_\mathrm{max}` without the damping, and :math:`2/\lambda_\mathrm{max}(\boldsymbol{C})` where the
damping dominates. The particles bound the row sums of :math:`|\boldsymbol{K}|` and :math:`|\boldsymbol{C}|` separately,
in one pass, so this equation is solved for :math:`\Delta t` and no time increment has to be assumed in the estimate.
The rows of a penalty constraint add to those of :math:`\boldsymbol{K}`.

This damping grows with the square of the second gradients of the shape functions. Where a body is stretched so far that
a particle loses its cover of kernel functions, they grow without bound within a few increments, and the critical time
step, which falls with the inverse of the damping, collapses with them. No assumed fall per increment follows that, so
particles with such a damping are estimated in every increment (see "When an estimate is taken anew"). A support that is
wide enough for the stretch avoids the state itself.

Penalty constraints
-------------------

A penalty constraint -- a contact, a support held by a penalty, a spring between two nodes -- is a set of springs. A
spring :math:`p` measures a stretch :math:`g_p`, e.g. the gap of a contact point; the vector with which it acts on the
degrees of freedom is the gradient of the stretch, :math:`\boldsymbol{a}_p = \partial g_p / \partial \boldsymbol{u}`,
and a spring of stiffness :math:`k_p` adds :math:`k_p\,\boldsymbol{a}_p\boldsymbol{a}_p^T` to the stiffness of the
nodes it couples. For a contact point, :math:`k_p` is what the contact law gives the point at its gap: the penalty
times the area :math:`A_p` of the point for the linear law, zero while the gap is open. With Coulomb friction
(:ref:`contact-friction`) a closed point has tangential springs too, taken with the stiffness of sticking and the
coupling of slipping, since it may switch between the two within the next increment.

Such a constraint owns no degrees of freedom: it couples those of the parts, and has no critical time step of its own
to take the minimum with -- the spring *adds* to the frequencies of the nodes it couples. A mass :math:`m` on a spring
:math:`k_1` (an element) and held by a penalty :math:`k_2` oscillates with :math:`\omega^2 = (k_1 + k_2)/m`, not with
the larger of the two. Adding the constraint's largest frequency to the parts' largest one would be safe but blunt: a
stiff contact far from the smallest element would lower the time increment of the whole model.

**The estimate: the constraint adds where it acts.** For every degree of freedom :math:`i` of the finite elements, let
:math:`\omega_i^2` be the largest :math:`\lambda_e = (2/\Delta t_e)^2` of the elements at :math:`i`, and let

.. math::

   r_i = \frac{1}{\sqrt{M_i}} \sum_j |K^\mathrm{c}_{ij}| \frac{1}{\sqrt{M_j}}

be the row sum of the absolute value of the constraints' stiffness, scaled by the lumped mass on both sides (every
constraint gives it: ``addBoundOfAbsoluteStiffnessTimes``). Then

.. math::

   \omega_\mathrm{max}^2 \le \Lambda = \max_i \left(\omega_i^2 + r_i\right) .

At a degree of freedom no constraint couples, :math:`r_i = 0` and the elements' estimate stands; a constraint lowers the
critical time step only if the frequency it adds at its nodes, on top of the elements' there, exceeds the largest one
of the model. For a mass :math:`m` held by a penalty :math:`k` alone, :math:`r = k/m` and the estimate is the exact
:math:`2\sqrt{m/k}`; for two equal masses joined by a penalty, :math:`r = 2k/m`, again exact.

**Why it is safe: lend the constraint a part of the mass.** The argument of the element eigenvalue inequality holds for
*any* split of the lumped mass among the pieces of the stiffness: if :math:`\boldsymbol{K} = \sum_a
\boldsymbol{K}_a` and :math:`\boldsymbol{M} = \sum_a \boldsymbol{M}_a` (all diagonal, nonnegative), then

.. math::

   \boldsymbol{x}^T\boldsymbol{K}\boldsymbol{x} = \sum_a \boldsymbol{x}^T\boldsymbol{K}_a\boldsymbol{x}
   \le \sum_a \lambda_a\, \boldsymbol{x}^T\boldsymbol{M}_a\boldsymbol{x}
   \le \max_a \lambda_a \; \boldsymbol{x}^T\boldsymbol{M}\boldsymbol{x} ,
   \qquad \lambda_a = \lambda_\mathrm{max}(\boldsymbol{M}_a^{-1}\boldsymbol{K}_a) .

The constraint has no mass of its own, so it is lent the fraction :math:`\theta_i = r_i/\Lambda` of the mass of every
degree of freedom it couples, and the elements keep the rest, :math:`(1 - \theta_i) M_i`.

* The constraint with the masses :math:`\theta_i M_i`: by the row sums with the weights :math:`\sqrt{\theta_i}`
  (Collatz-Wielandt), its largest eigenvalue is at most :math:`\max_i r_i/\theta_i = \Lambda`.
* An element with the masses :math:`(1-\theta_i)` times its own: its eigenvalue grows at most by :math:`1/(1 -
  \max_{i \in e}\theta_i)`, and :math:`\lambda_e \le \omega_i^2 \le \Lambda - r_i = \Lambda (1 - \theta_i)`
  at each of its nodes, so it stays below :math:`\Lambda`.

Every piece is below :math:`\Lambda` with its share of the mass, so the whole is. The argument is only as safe as each
:math:`\lambda_e` is a bound of its element: the estimate is each element's own, and the one of the Python elements
lies above their exact critical time step (EdelweissFE#323). The argument is the Rayleigh quotient's, which sees the
symmetric part of a stiffness only, :math:`\boldsymbol{x}^T\boldsymbol{K}\boldsymbol{x} =
\boldsymbol{x}^T\tfrac{1}{2}(\boldsymbol{K} + \boldsymbol{K}^T)\boldsymbol{x}`; so :math:`r_i` has to bound the row
sums of the absolute value of the constraint's symmetric part. A penalty spring is symmetric (a closed point with a
frozen projection), and the elements' estimate bounds their elastic stiffness; the tangent of a frictional contact
while it slips is not (the coupling of its normal and tangential parts, :ref:`friction-tangent`), and its symmetric
part is bounded entry by entry by :math:`\tfrac{1}{2}(|\boldsymbol{K}^\mathrm{c}| + |\boldsymbol{K}^\mathrm{c}|^T)`,
whose row sums the bound takes there (below, "From the tangent, or from the springs").

**The particles: the rows inside their field matrix.** The tangent of gradient-enhanced particles is not symmetric,
and their estimate is not a bound per degree of freedom: it is the Perron root of their field matrix
:math:`\boldsymbol{Q}` of the largest weighted row sums per block of fields (EdelweissMeshfree,
``CriticalTimeStepEstimateFromTheFieldMatrix``), which bounds every eigenvalue of any matrix whose absolute value it
bounds block by block. So the constraint's rows go there. Entry by entry,
:math:`|\boldsymbol{S} + \boldsymbol{S}^\mathrm{c}| \le |\boldsymbol{S}| + |\boldsymbol{S}^\mathrm{c}|`, with
:math:`\boldsymbol{S}` and :math:`\boldsymbol{S}^\mathrm{c}` the mass-scaled stiffness of the particles and of the
constraint. A constraint that couples degrees of freedom of one field block :math:`g` adds at most :math:`r_i` to the
weighted row sum of :math:`i` within :math:`g`, where the weights are constant on that field; so :math:`Q_{gg}` raised
to :math:`\max_{i \in g} (Z_{ig} + r_i)`, with :math:`Z_{ig}` the particles' own row sum of :math:`i` within
:math:`g`, bounds the block row sums of :math:`|\boldsymbol{S}| + |\boldsymbol{S}^\mathrm{c}|`, and the Perron root of
a nonnegative matrix grows with its entries. This holds for any matrix, symmetric or not.

**With carried weights, the rows are taken with the weights.** The Collatz-Wielandt bound holds for every positive
weight vector :math:`\boldsymbol{w}`: :math:`\rho(\boldsymbol{A}) \le \max_i (\boldsymbol{A}\boldsymbol{w})_i / w_i`
for a nonnegative matrix :math:`\boldsymbol{A}`, here :math:`|\boldsymbol{S}| + |\boldsymbol{S}^\mathrm{c}|`. So the
particles' weighted rows and the constraint's must be rows of the same weighted matrix: with the weights :math:`w_i`
of the particles' estimate, ``NED`` takes the rows of the constraints as

.. math::

    r_i = \frac{1}{w_i \sqrt{M_i}} \sum_j |K^\mathrm{c}_{ij}| \frac{w_j}{\sqrt{M_j}} ,

and the largest row of :math:`\boldsymbol{W}^{-1}(|\boldsymbol{S}| + |\boldsymbol{S}^\mathrm{c}|)\boldsymbol{W}`
bounds the particles with the constraints, whatever the weights are and whatever state they were refined at. The rows
taken with weights of one would be those of another matrix, and bound nothing together with the particles' weighted
rows. The weights an estimate leaves for the next are the image of the weights under the matrix of the two together,
one step of its power iteration
(:class:`~edelweissfe.solvers.base.criticaltimestep.CriticalTimeStepOfEntitiesWithOwnInertia`, "Carried weights").

*A degree of freedom outside the particles.* A constraint may couple the particles with a degree of freedom that is not
theirs and has no stiffness of its own, e.g. of the reference point of a rigid body in contact. It is a row and a column
of the same matrix, with a weight of its own and the row :math:`r_i` alone, which the elements' estimate takes (a point
mass has :math:`\omega_i = 0`).

*The elements take the same rows.* Their argument above holds with them: with the weights
:math:`u_i = w_i \sqrt{\theta_i}`, the constraint with the masses :math:`\theta_i M_i` is bounded by

.. math::

    \max_i \frac{1}{u_i} \sum_j \frac{|K^\mathrm{c}_{ij}|\, u_j}{\sqrt{\theta_i M_i\, \theta_j M_j}}
    = \max_i \frac{r_i}{\theta_i} .

A constraint that couples particles and finite elements at once -- a projectile of elements on a slab of particles --
is taken with the larger of the two: :math:`\Lambda` of the elements, and the particles' field matrix with the rows
added. This is not proven: the elements' argument needs the Rayleigh quotient, which the unsymmetric particles do not
have, and the particles' needs a bound per block, which the elements do not give.

**A penalty on a field integrated by forward Euler** (the tie of a first-order nonlocal field,
:ref:`a nonlocal field across the tie <contact-tie-fields>`). Its row sums are scaled by the lumped damping,
:math:`r_i = \sum_j |K^\mathrm{c}_{ij}| / \sqrt{C_i C_j}`, which bounds the rate
:math:`\lambda(\boldsymbol{C}^{-1}\boldsymbol{K})` as the mass-scaled rows bound :math:`\omega^2`: added to the rate
of a part, :math:`\Delta t \le 2/\max_i(\lambda_i + r_i)` -- the argument above, with the damping lent instead of
the mass. For a dashpot :math:`c` held by a penalty :math:`k` alone, :math:`r = k/c` and the estimate is the exact
:math:`2c/k`. The particles bound their first-order fields in their own block and take the rows there. The finite
elements bound no rate of a first-order field -- Marmot's elements leave the forward Euler limit of a first-order
nonlocal field unbounded --, so at their degrees of freedom :math:`\lambda_i = 0`: the rows of the constraints are
bounded alone, :math:`\Delta t \le 2/\max_i r_i` over the first-order degrees of freedom they couple, and the
elements' own rate stays outside the estimate, as it is without the constraints ("What the estimate does not see").

**With multi-point constraints** (a ``tie`` of a fine mesh to a coarse one, hanging nodes), a slave moves with its
masters, :math:`u_s = \sum_a N_{sa} u_a`, and the system that oscillates is the condensed one,
:math:`\boldsymbol{T}^T \boldsymbol{K} \boldsymbol{T}` over the independent degrees of freedom :math:`\boldsymbol{y}`,
:math:`\boldsymbol{u} = \boldsymbol{T}\boldsymbol{y}`, with the slave masses folded onto the masters, :math:`\tilde{M}_m
= M_m + \sum_s N_{sm} M_s`. A spring at a slave acts on its masters: its row sums are taken with the weights of the
masters, :math:`w_s = \sum_a |N_{sa}| w_a`, and folded onto them by :math:`|\boldsymbol{T}|`, since
:math:`|\boldsymbol{T}^T \boldsymbol{K}^\mathrm{c} \boldsymbol{T}| \le |\boldsymbol{T}|^T |\boldsymbol{K}^\mathrm{c}|
|\boldsymbol{T}|` entry by entry, whatever the signs of the coefficients
(:meth:`~edelweissfe.numerics.mpctransformation.MultiPointConstraintTransformation.foldRowSumsOfAbsoluteCoefficients`).

So does an element at a slave: it acts on the masters through :math:`\boldsymbol{T}^T \boldsymbol{K}_e
\boldsymbol{T}`, so a master takes the largest :math:`\lambda_e` of the elements at it *and at its slaves*
(:meth:`~edelweissfe.numerics.mpctransformation.MultiPointConstraintTransformation.foldLargestOntoMasters`), and the
rows of the constraints meet it there. Without that fold, a stiff element at a slave would be missing at its master
just where a penalty there adds the most. The element at the slave sees :math:`u_s^2`, which the masters must pay for
with mass. With coefficients that are nonnegative and sum to one -- a ``tie``, the hanging nodes of linear elements --
Jensen's inequality, :math:`(\sum_a N_{sa} u_a)^2 \le \sum_a N_{sa} u_a^2`, asks master :math:`m` for :math:`N_{sm}
M_s`, just what the fold of the mass gives it, and the argument above holds for the condensed system. The hanging nodes
of a HEX20 or QUAD8 mesh are tied with the serendipity functions of the coarse face, which are negative at some masters
(:math:`-1/8` for a node at a quarter of a coarse edge, :math:`-1/4` at the corners for one at the centre of a coarse
face); Jensen's inequality fails there, and that the elements' estimates hold at their masters is not shown (below).

What the bound gives away is the Gershgorin step: the row sum is the exact frequency for springs between equal masses
and above it otherwise, and a direction oblique to the axes spreads the spring over the components of a node.

**From the tangent, or from the springs.** By default, a constraint is bounded from the tangent it gives at the state
(:meth:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.addBoundOfAbsoluteStiffnessTimes`): in every row,
the larger of the row sums of :math:`|\boldsymbol{K}^\mathrm{c}|`, which the particles' argument needs, and of
:math:`\tfrac{1}{2}(|\boldsymbol{K}^\mathrm{c}| + |\boldsymbol{K}^\mathrm{c}|^T)`, which the elements' argument needs
for an unsymmetric tangent; for a symmetric tangent, the two are equal. A constraint whose tangent is costly, or that
has none -- one evaluated without a tangent in an explicit analysis, such as the contacts with a deformable master --,
gives its stiffness as springs instead: a spring :math:`p` with the vector :math:`\boldsymbol{a}_p` with which it acts
and the stiffness :math:`k_p` of its law -- the normal spring of a closed point, a support's spring along the axis it
holds. The row sums are then, with the weights :math:`\boldsymbol{w}` of the columns, :math:`b_i \mathrel{+}= \sum_p
|k_p|\, |a_{p,i}|\, (|\boldsymbol{a}_p| \cdot \boldsymbol{w})` (:mod:`edelweissfe.constraints.base.penaltysprings`),
one formula for every such constraint, and the constraint takes the springs for its bound from the same code it takes
them for its force, so that a change of the force cannot leave the bound behind. What of its tangent is not a spring, it
adds by the absolute row sums of what its force computes: ``nodeToDeformableSurfacePenalty`` the geometric stiffness of
finite sliding, the normal force times the second derivative of the gap, and the coupling of the tangential to the
normal force of slipping, each by its own absolute value (the unsymmetric coupling, as the default does, with the mean
of its rows and columns where that is larger): at least the default bound of the tangent, above it where the parts
cancel.
Where springs share a degree of freedom, the bound of the springs is at least the row sums of the springs' tangent,
and above them where the springs cancel in the tangent: at the reference point of a rigid body every spring adds its
absolute value, while the moments of points on either side of it cancel in the tangent -- safe, and blunt where a light
free rigid body governs the critical time step.

**At which state.** The central difference method integrates in each increment the net force evaluated at the end of
the increment before, :math:`\boldsymbol{v}_{n+1/2} = \boldsymbol{v}_{n-1/2} + \tfrac{1}{2}(\Delta t_n + \Delta
t_{n+1})\, \boldsymbol{M}^{-1} \boldsymbol{f}_n`. The stiffness that limits :math:`\Delta t_{n+1}` is the one
:math:`\boldsymbol{f}_n` was evaluated with: which points of a contact were closed, and how deep, and which points a
contact search had paired. So ``NED`` bounds the constraints right after every evaluation of the net force, with the
same state: at the start of a step, and at the end of every increment. The bound limits :math:`\Delta t_{n+1}`, and
:math:`\boldsymbol{f}_n` is integrated over the average with :math:`\Delta t_n`, which was taken with
:math:`\boldsymbol{f}_{n-1}`. Whatever stiffness is new in :math:`\boldsymbol{f}_n` is therefore half an increment
late: a point that closed in increment :math:`n`, a point a contact search paired at its start. The first increment
that integrates its force does so over the average of its own time increment and the one taken without it (see "What
the estimate does not see" for what that means, and why it is accepted).

After a refinement, the net force of the new mesh starts at zero: the first increment on it integrates no force, and
the one after integrates the first force on the new mesh over the average with the increment of the first. That
increment is set at the refinement; with the constraints as last bounded, on the old mesh with its larger masses, it
would be half an increment late in the same way. So ``NED`` bounds the constraints also right after a refinement, at
the state on the new mesh, as at the start of a step, and both increments are taken with the masses of the new mesh.

**Over the next increment.** Lowered only, a time increment that met a stiff state once keeps its margin for the rest of
the step, and stiffness that is new in a force is half an increment late within that margin (below). With
``follow-critical-time-step``, the time increment is raised as soon as the critical time step allows it -- when a
contact has opened, for one --, and a point that closes would meet the full raised increment. So the constraints are
then bounded, right after the bound at the state, over the states the next increment can reach as well
(:class:`~edelweissfe.solvers.base.criticaltimestep.NextIncrement`), and the critical time step is the smaller of the
two: :math:`\Delta t_{n+1}` is then within the critical time step of both forces it is averaged in,
:math:`\boldsymbol{f}_n` and :math:`\boldsymbol{f}_{n+1}`, and nothing is half an increment late, as far as the
bound over the states holds. The leapfrog takes the next increment, of length :math:`s`, as

.. math::

   \Delta \boldsymbol{u}(s) = s\, \dot{\boldsymbol{u}}
   + \tfrac{1}{2} s (\Delta t_\mathrm{last} + s)\, \ddot{\boldsymbol{u}}
   = \alpha\, \Delta\boldsymbol{u}_v + \beta\, \Delta\boldsymbol{u}_a ,
   \qquad \alpha, \beta \in [0, 1] ,

with the velocity :math:`\dot{\boldsymbol{u}}` of the last increment, its length, and the acceleration
:math:`\ddot{\boldsymbol{u}}` at its end; :math:`\Delta\boldsymbol{u}_v` and :math:`\Delta\boldsymbol{u}_a` are the
two parts at :math:`\Delta t_\mathrm{max}`, the largest time increment the critical time step with the constraints at
the state allows -- ``courant-number`` times it --, at most ``maxInc``: the bound over the increment can only lower it,
so the increment then taken is within the states bounded. Every state the increment can reach lies in the parallelogram
spanned by the two parts. With the pairing and the normals held, as within an increment, the gap of a contact point is
affine in the displacements, and its smallest value within the increment is at a corner of the parallelogram,

.. math::

   g + \min(0, \Delta g_v) + \min(0, \Delta g_a) ,

with the changes :math:`\Delta g_v, \Delta g_a` of the gap by the two parts. Every contact of EdelweissFE bounds its
springs: it gives them this smallest gap (:func:`~edelweissfe.constraints.base.penaltysprings.smallestGapsWithin`),
from the same code as its force, and sums over its springs: a point that could close within the next increment has its
spring in the estimate before it closes, and a law whose stiffness grows with the depth is stiffest there. Another
penalty constraint is bounded by default from its tangent: it is evaluated in the four corners and takes the largest
absolute value of each entry of its block
(:meth:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.addBoundOfAbsoluteStiffnessTimes`). That is a
bound where each spring that can switch acts on degrees of freedom of its own in the constraint's block: each spring is
closed deepest at a corner of its own, and the solver adds the row sums of the block to the rows of the model only
afterwards, where the springs that meet at a node are summed. Where springs that close at different corners share a
degree of freedom within the block, the entry misses their sum -- the reference point of a rigid body, on which every
spring of a contact with a rigid body acts, is the example --; a constraint that needs the bound over the next
increment there gives its springs.

Taking the velocity alone would not do: near the critical time step of the open state, the acceleration can turn a
receding point around within one increment. The prediction is exact for the leapfrog without damping; damping only
slows a point down. After a refinement, whose net force starts at zero
(:meth:`~edelweissfe.solvers.nonlinearexplicitdynamic.NED.onNewNumbering`), the first increment is bounded by the
velocity part alone -- the acceleration then holds the damping only --; the forces enter from the next increment on.

The pairing that the next increment evaluates its force with must be the one bounded. A periodic contact search
therefore runs before the time increment of the increment it is due for is set, after the force the increment
integrates was evaluated (:meth:`~edelweissfe.solvers.nonlinearexplicitdynamic.NED.prepareIncrement`), and, followed,
the constraints are bounded over the next increment once more, on the new pairing; the bound at the state, of the
pairing that force was evaluated with, is kept, and the smaller critical time step of the two holds. A search run
inside the increment, after the motion and before the force, would pair the points where the force is evaluated, but
after the time increment was set: the new pairing would again be half an increment late.

Raising and lowering the increment is not free: each change of the increment changes the energy the central difference
holds in a mode by a fraction of the order of :math:`(\omega \Delta t)^2`, small for the motion that carries the
energy, which lies far below the highest frequencies of a mesh, but not for a mode near the critical time step that
carries much of it; the energy balance remains the check.

What the estimate does not see
------------------------------

The parts' estimates cover the stiffness of the parts themselves, and the penalty constraints add theirs where they act
(above), within a part and between the parts. Not seen are:

* **Stiffness that is new in a net force**: a point that closed in the increment that evaluated the force, a point a
  contact search paired at its start. It enters the estimate right after the force, and so the time increment of the
  next increment, but that increment integrates the force over the average of its own time increment and the one before,
  which was taken without the new stiffness ("At which state"): for one increment, the average, half-way between the
  two, may lie above the critical time step of the force it integrates. What this means: in that one increment, the
  oscillation of the new stiffness is integrated with too large a time increment, and grows once, by a factor of the
  order of :math:`\Delta t_n / \Delta t_{n+1}`, the ratio of the time increments before and after the new stiffness.
  Lowered only, the time increment is never raised again within the step, so every later increment is within the limit
  of that stiffness, and the growth does not compound: this is not an instability. Why it is accepted: avoiding it
  needs the stiffness of a force before the force is evaluated, a bound over the states the next increment can reach,
  which costs up to four evaluations of the tangent of a constraint bounded from it, or three of the gaps of one
  that bounds its springs, per increment; lowered only, the energy balance of
  ``NED`` (the kinetic energy may not exceed the energy at the start of the step plus the external work) remains the
  check. A stiffness that lowers the time increment by more than the margin of the ``courant-number`` in one increment
  -- a penalty law whose stiffness grows with the penetration -- exceeds the limit in that increment. With
  ``follow-critical-time-step``, the time increment is raised again as soon as a contact has opened, and the
  constraints are bounded over the next increment as well ("Over the next increment"): the stiffness of the next force
  is then in the time increment before that force is evaluated, as far as the bound over the states holds (next item).
* **With follow-critical-time-step, a constraint bounded from its tangent whose springs that close at different corners
  of the next increment share a degree of freedom within its block**: over the next increment, it is seen only as far
  as one corner closes its springs together ("Over the next increment"); beyond that, it is half an increment late as
  above. No contact of EdelweissFE is of that kind: each bounds its springs.
* **The skew part of an unsymmetric tangent** (a frictional contact while it slips): it does no work in
  :math:`\boldsymbol{x}^T\boldsymbol{K}\boldsymbol{x}` and is outside the argument above. Where it makes an eigenvalue
  of :math:`\boldsymbol{M}^{-1}\boldsymbol{K}` complex, the central difference method grows at every time increment,
  as the motion of the model itself does (flutter): that is a property of the model, which no time increment cures.
* **The hanging nodes of HEX20 and QUAD8 meshes.** Their multi-point coefficients are negative at some masters, where
  the fold of the slave masses gives a master less than the elements at its slaves need; that the elements' estimates
  still bound the condensed system there is assumed, not shown, with or without penalty constraints.
* **A multi-point constraint whose coefficients do not sum to one** (a linearized rigid body): the argument above
  assumes coefficients that sum to one.
* **The geometric stiffness of a rigid body whose normals rotate with it**, in a contact with a discrete rigid body,
  which bounds its springs: against the spring, of the order of the penetration over the lever arm. A constraint
  bounded from its tangent has in its bound what its tangent holds.
* **A constraint that couples particles and finite elements at once**: taken with the larger of the two arguments,
  which is not proven (see "The particles").
* **The rate of a field integrated by forward Euler at the degrees of freedom of finite elements** (a first-order
  nonlocal field, with a damping and no inertia): Marmot's elements do not bound it. A penalty on such a field adds
  its rows to a rate of zero there, so the rate of the constraint is in the estimate, the elements' own is not ("A
  penalty on a field integrated by forward Euler").
* **A constraint that bounds nothing**: one that gives neither a tangent nor its springs, and says so; its stiffness
  stays outside the estimate.
* **The tangent of a rate-dependent material.** The stiffness the particles are estimated with is that of a zero
  increment over a unit time; for a material with a viscosity, e.g. Duvaut-Lions, it is relaxed over that time, softer
  than the response within an explicit increment, and the estimate may be too large.

How to check: halve ``courant-number`` and compare the results, and watch the energy balance of ``NED``: kinetic energy
that appears from nowhere is the sign of a time increment above the true limit.

When an estimate is taken anew
------------------------------

The true critical time step changes as the analysis runs: elements are refined, particles move and deform, materials
stiffen and soften. Estimating in every increment would always be right, but an estimate of all particles costs a
noticeable part of an increment. So each part comes with a *policy*, decided by what its estimate depends on.

**The finite elements: once per mesh, and at the start of every step**
(:class:`~edelweissfe.solvers.base.criticaltimestep.CriticalTimeStepOfTheElements`). Their estimate depends on the
mesh, on the lumped mass, and on the wave speed of the material at the state of the estimate. An estimate of all
elements costs a full element pass, so the policy *assumes* that within a step neither the geometry nor the wave speed
of an element changes enough to use up the margin the courant number leaves. A softening material only raises the
true limit; the assumption fails where elements are compressed far at finite strain, which shrinks their geometry, or
where their material stiffens with the deformation: a hyperelastic solid in compression, a compacting material. There,
take a lower ``courant-number``, or shorter steps, since every step estimates anew. The elements are estimated anew
after a refinement, and at the start of every step, since a material property may have changed with the step
(``changeMaterialProperty``). A step resumed from a checkpoint continues with the estimate the checkpoint holds: a new one,
at the deformation the step is resumed at, would give other time increments than the uninterrupted run takes.

**The particles: when the margin may be used up**
(:class:`~edelweissfe.solvers.base.criticaltimestep.CriticalTimeStepOfEntitiesWithOwnInertia`). Their estimate depends
on their state: on their lumped masses, which change as they move over the nodes of the kernel functions, and on their
stiffness, which changes with the material and with the deformation of the particles. After an estimate :math:`v`,
``NED`` keeps in every increment the critical time step at worst, :math:`L`: a lower bound of the particles' critical
time step now, :math:`n` increments later,

.. math::

   L = v \, \min\left(1, \sqrt{\alpha}, \beta\right) (1 - \delta)^n ,

and takes a new estimate when :math:`\text{courant-number} \times L` falls below the time increment in use.

* :math:`\alpha = \min_i M_i / M_i^0 \le 1` is the smallest ratio of a lumped mass now to the same mass at the
  estimate (1 if none fell), :math:`\beta \le 1` the same for the damping of a forward-Euler field. This factor is
  **exact**. The estimate scales the stiffness with :math:`\boldsymbol{M}^{-1/2}` on both sides; if every mass is at
  least :math:`\alpha` times what it was, every scaled row sum, and with them the bound of
  :math:`\omega_\mathrm{max}^2`, is at most :math:`1/\alpha` times larger (the largest eigenvalue of a nonnegative
  matrix grows with its entries), so the estimate is at least :math:`\sqrt{\alpha}` times what it was. The damping
  enters linearly instead: the forward Euler limit :math:`2/\lambda_\mathrm{max}(\boldsymbol{C}^{-1}\boldsymbol{K})`
  is linear in :math:`\boldsymbol{C}`, while the central differences' :math:`2/\omega_\mathrm{max}` goes with the
  square root of :math:`\boldsymbol{M}`. The masses cost nothing to watch: ``NED`` assembles them in every
  increment anyway. A node that gets a mass for the first time (a particle reaches a kernel function's node, whose mass
  grows from zero) is a new row whose scaling has no bound: then the particles are estimated anew at once.
  This holds for a critical time step that the stiffness sets. Particles with a damping in their internal force are
  estimated in every increment, whatever their margin is.
* :math:`\delta`, the option ``critical-time-step-decrease-per-increment``, is the largest relative fall per increment
  the stiffness may cause. This factor is an **assumption**. No theorem bounds it: the tangent of a material can change
  abruptly from one increment to the next. What makes it reasonable is what an increment is: a fraction of the time a
  wave needs to cross a particle, so in one increment the configuration moves by a fraction of a particle, and the
  stiffness, which follows the configuration, changes by a fraction of itself. Its default was measured: in the
  impact of a steel projectile on a concrete slab of gradient-enhanced particles, the fall of the
  particles' estimate not explained by their masses stayed below half the default in every single increment, and far
  below it over several increments. There, the fall came from particles at the rim of the crater that are stretched
  far: the nonlocal field of a gradient-enhanced particle is balanced with gradients in the reference configuration,
  which grow with the stretch, while its micro-inertia does not -- a smooth change from increment to increment, which
  only an estimate sees, not the masses. A larger :math:`\delta` is more cautious and estimates more often; 1 estimates
  in every increment.

What the policy does in practice follows from the margin. Where the particles set the time increment, the increment in
use *is* courant-number times their last estimate, the margin is used up after one increment, and they are estimated in
every increment -- as they must be, since their estimate is what limits the analysis. Where another part sets it, the
estimate of the particles is above the increment in use by some factor :math:`m`, and it is taken anew only every
:math:`\ln m / -\ln(1-\delta)` increments, unless their masses fall faster than expected.

Where penalty constraints couple the particles, the same critical time step at worst is kept for the particles' rows
with the constraints added: with :math:`f = \min(1, \sqrt{\alpha}, \beta)(1 - \delta)^n`, the particles' squared
frequencies may have grown by :math:`1/f^2`, the rates of their first-order fields by :math:`1/f`, and the
constraints' rows, those of now, are scaled alike -- by :math:`f^2` where a degree of freedom has an inertia, by
:math:`f` where it has a damping alone --, so that the critical time step with them is :math:`f` times the one of the
estimate with the scaled rows. The particles are estimated anew also
when ``courant-number`` times that one falls below the time increment in use -- the margin a contact at the particles'
nodes leaves is smaller than their own.

**The penalty constraints: after every evaluation of the net force**
(:class:`~edelweissfe.solvers.base.criticaltimestep.CriticalTimeStepWithThePenaltyConstraints`). Their stiffness follows
the state of the contact -- which points are closed, and how deep, for a law whose stiffness grows with the
penetration --, and changes from increment to increment; their row sums cost about as much as their force. So they are
formed right after the net force, at the state it was evaluated at (see "At which state"): at the start of a step,
after every increment, and after a refinement, at the state on the new mesh; with ``follow-critical-time-step``, each
time also over the next increment, and once more after a contact search, on the new pairing (see "Over the next
increment"). They are added to the parts' last estimates; only this addition is renewed, and the parts keep their own
policies.

The code
--------

.. automodule:: edelweissfe.solvers.base.criticaltimestep
   :members:
