**=================================================================================================
** MATERIALS -- implicit
**=================================================================================================
** Concrete: Marmot's GCDP, a gradient-enhanced damaged-plasticity model. The gradient enhancement
** is what makes the softening response mesh-objective; lDamage (idx 14) is its internal length.
**
** 24 properties: idx 19 is the Duvaut-Lions viscosity, idx 20-22 the decreasing interactions (R = 1:
** none) and the increase of the softening parameter, idx 23 the density. An implicit static solve
** builds no mass matrix, so the steel densities are omitted here and the explicit variant declares
** its own (see materials_explicit.inc).
**
** The Duvaut-Lions viscosity is a relaxation time and acts as mild numerical regularisation at an
** implicit increment of ~5e-3. It is set to ZERO in the explicit variant -- see there for why.
*material, name=gcdp, id=gcdp
****1****,  ****2****,  ****3****,  ****4****,  ****5****,  ****6****,  ****7****,  ****8****,
**E         nu          fcy         fcu         fbu         ftu         Df          Ah
30000.0,    0.2,        9.3,        28,         33,         2.2,        0.85,       0.08,
**Bh    Ch    Dh         Hp    As  epsF     lDamage  m      maxDmg
0.003,  2.0,  0.000001,  0.0,  1,  0.0130,  2,       1.00,  0.99,
**drvdvMthd  dTThrshHold  viscosity  R     eta   a_f   density
0,           1e-12,       1e-6,      1.0,  0.0,  0.0,  3e-9,

** STEEL: perfectly plastic von Mises, fy = 1080 MPa (high-strength anchor rod), as in the production
** pry-out, identical to materials_explicit.inc (there with a density). The GCDP nonlocal viscosity /
** micro-inertia and the bulk viscosity of the explicit variant are rate terms and have no meaning
** for a static solve, so they are absent here.
*material, name=VonMises, id=steelAnchor
**E       nu   fy      HLin deltaYield delta
200000.0, 0.3, 1080.0, 0.0, 0.0,       0.0

*material, name=VonMises, id=steelPlate
200000.0, 0.3, 1080.0, 0.0, 0.0,       0.0

*material, name=VonMises, id=steelFastener
200000.0, 0.3, 1080.0, 0.0, 0.0,       0.0

** Mortar/grout as an equivalent linear-elastic solid. The source Abaqus model used COH3D8 cohesive
** elements whose stack direction is circumferential, so their bulk stiffness carries essentially
** nothing in the radial/axial load path -- that is carried by the two ties either side.
*material, name=LinearElastic, id=mortar
5000.0, 0.2
