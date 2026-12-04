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
"""The residual and tangent convention, checked entity by entity.

Every element, load and constraint adds a residual contribution ``P`` and its tangent ``K = dP/dU``: an element its
internal forces, a load the negative of the external load, a constraint the negative of the force it exerts on its
nodes. The solvers then form ``R = f_ext - f_int`` as the negative of the summed contributions.

- **Constraints**: ``K`` is compared with central differences of ``P``, at a state where every switch (contact, stick
  or slip) stays on one side under the perturbation. This catches a wrong ``K``, and a ``P`` whose sign alone is wrong,
  but not a ``P`` and a ``K`` negated together. So every constraint is also checked for the direction of the forces it
  exerts: a penalty pulls its nodes back towards what it prescribes, a contact pushes the bodies apart, and a Lagrange
  multiplier acts on the nodes as ``lambda^T dg/du``, with the constraint equation ``g`` the constraint documents. The
  two integrated surface contact constraints are checked the same way in their own modules,
  ``test_surfacetodeformablesurfacepenalty.py`` and ``test_surfacetodiscreterigidbodypenalty.py``.
- **Element loads**: a dead load has no tangent, so the finite-difference check cannot see its sign. Its residual
  contribution is compared with the external load integrated independently instead. A load that follows the
  deformation (a pressure on an updated-Lagrangian element) has a tangent, and gets the finite-difference check too.
"""

from pathlib import Path

import numpy as np
import pytest

from edelweissfe.config.phenomena import getFieldSize
from edelweissfe.elements.pointmass import PointMass
from edelweissfe.helpers.inputfilehelpers import fillFEModelFromInputFile
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.numerics.doflocations import DofLocations
from edelweissfe.numerics.dofnumbering import DofNumbering
from edelweissfe.numerics.systemmatrixassembly import (
    DirectCSRSystemMatrixAssembly,
    VIJSystemMatrixAssembly,
)
from edelweissfe.numerics.systemmatrixcontributor import countEntriesOfBlock
from edelweissfe.points.node import Node
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.inputfileparser import parseInputFile
from edelweissfe.utils.residualtangentcheck import (
    centralDifferences,
    finiteDifferenceTangent,
    localVector,
    residualContributionAndTangent,
)

_MATERIAL = """
*material, name=LinearElastic, id=linearelastic, provider=edelweiss
100.0, 0.3
"""

#: Two by two plane-strain quads on the unit square.
_PLANE_BLOCK = (
    _MATERIAL
    + """
*modelGenerator, generator=planeRectQuad, name=gen
x0=0, y0=0, l=1.0, h=1.0, nX=2, nY=2, elType=CPE4, elProvider=edelweiss

*section, name=section1, thickness=1.0, material=linearelastic, type=plane
gen_all
"""
)

#: One hexahedron on the unit cube.
_SOLID_BLOCK = (
    _MATERIAL
    + """
*modelGenerator, generator=boxGen, name=gen
x0=0, y0=0, z0=0, lX=1.0, lY=1.0, lZ=1.0, nX=1, nY=1, nZ=1, elType=C3D8, elProvider=edelweiss

*section, name=section1, material=linearelastic, type=solid
gen_all
"""
)

#: A plane block above a wider one, with a gap of 0.05; the upper block's slave nodes project into the interior of
#: the lower block's master facets.
_TWO_PLANE_BLOCKS = (
    _MATERIAL
    + """
*modelGenerator, generator=planeRectQuad, name=lower
x0=0, y0=0, l=2.0, h=1.0, nX=2, nY=1, elType=CPE4, elProvider=edelweiss

*modelGenerator, generator=planeRectQuad, name=upper
x0=0.7, y0=1.05, l=0.6, h=1.0, nX=1, nY=1, elType=CPE4, elProvider=edelweiss

*modelGenerator, generator=surfaceElementGenerator, name=slaveFacets
surface=upper_bottom
name=slaveSurf

*modelGenerator, generator=surfaceElementGenerator, name=masterFacets
surface=lower_top
name=masterSurf

*section, name=section1, thickness=1.0, material=linearelastic, type=plane
lower_all
upper_all
"""
)

#: The 3D counterpart: the upper block's bottom corners lie off both diagonals of the lower block's top face, so each
#: projects into the interior of one master triangle.
_TWO_SOLID_BLOCKS = (
    _MATERIAL
    + """
*modelGenerator, generator=boxGen, name=lower
x0=0, y0=0, z0=0, lX=1.0, lY=1.0, lZ=1.0, nX=1, nY=1, nZ=1, elType=C3D8, elProvider=edelweiss

*modelGenerator, generator=boxGen, name=upper
x0=0.3, y0=1.05, z0=0.15, lX=0.4, lY=0.5, lZ=0.45, nX=1, nY=1, nZ=1, elType=C3D8, elProvider=edelweiss

*modelGenerator, generator=surfaceElementGenerator, name=slaveFacets
surface=upper_bottom
name=slaveSurf

*modelGenerator, generator=surfaceElementGenerator, name=masterFacets
surface=lower_top
name=masterSurf

*section, name=section1, material=linearelastic, type=solid
lower_all
upper_all
"""
)


def _writeBoxStl(path: Path, lower: tuple, upper: tuple):
    """A closed box, as an ASCII STL with outward-oriented triangles."""

    # corner i takes the upper bound in x, y, z where bit 0, 1, 2 of i is set
    bounds = (lower, upper)
    corners = [np.array([bounds[(i >> axis) & 1][axis] for axis in range(3)], dtype=float) for i in range(8)]
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    center = 0.5 * (np.array(lower) + np.array(upper))

    lines = ["solid box"]
    for quad in quads:
        for a, b, c in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
            pa, pb, pc = corners[a], corners[b], corners[c]
            normal = np.cross(pb - pa, pc - pa)
            if normal @ ((pa + pb + pc) / 3.0 - center) < 0.0:
                pb, pc, normal = pc, pb, -normal
            lines += [" facet normal {:} {:} {:}".format(*normal / np.linalg.norm(normal)), "  outer loop"]
            lines += ["   vertex {:} {:} {:}".format(*p) for p in (pa, pb, pc)] + ["  endloop", " endfacet"]
    path.write_text("\n".join(lines + ["endsolid box"]) + "\n")


def _buildModel(tmp_path: Path, deck: str, domainSize: int, axisymmetric: bool = False) -> FEModel:
    """The model of ``deck``, set up as the driver does before the first step, without solving anything."""

    inpPath = tmp_path / "model.inp"
    inpPath.write_text(deck)
    inputfile = parseInputFile(str(inpPath))

    journal = Journal(verbose=False)
    model = FEModel(domainSize, axisymmetric=axisymmetric)
    model = fillFEModelFromInputFile(model, inputfile, journal)
    model.prepareYourself(journal)
    model.advanceToTime(0.0)

    model._linkFieldVariableObjects(model.nodeSets["all"])

    return model


def _noise(node: Node, field: str, scale: float) -> np.ndarray:
    """A reproducible perturbation of the values of ``field`` at ``node``, different for every node."""

    size = getFieldSize(field, len(node.coordinates))
    return scale * np.random.default_rng(node.label).standard_normal(size)


def _localIndices(constraint, isWanted) -> np.ndarray:
    """The local indices of the components of the (node, field) pairs for which ``isWanted(node, field)`` holds."""

    indices, offset = [], 0
    for node, fields in zip(constraint.nodes, constraint.fields):
        for field in fields:
            size = getFieldSize(field, len(node.coordinates))
            if isWanted(node, field):
                indices += range(offset, offset + size)
            offset += size
    return np.array(indices, dtype=int)


def _forcesOnNodes(constraint, P, isWanted) -> np.ndarray:
    """The forces a constraint exerts on the displacements of the nodes for which ``isWanted(node)`` holds, the
    negative of its residual contribution there: one row per node in the constraint's layout."""

    rows = _localIndices(constraint, lambda node, field: field == "displacement" and isWanted(node))
    domainSize = len(next(iter(constraint.nodes)).coordinates)
    return -P[rows].reshape((-1, domainSize))


def _assertTangentIsTheDerivative(constraint, U, dU, timeStep=None, excluded=None, h=1e-7):
    """Assert ``K == dP/dU``, with the given (row, column) blocks excluded."""

    P, K = residualContributionAndTangent(constraint, U, dU, timeStep)
    dP_dU = finiteDifferenceTangent(constraint, U, dU, timeStep, h)

    if excluded is not None:
        K[np.ix_(excluded, excluded)] = 0.0
        dP_dU[np.ix_(excluded, excluded)] = 0.0

    scale = np.abs(K).max()
    assert scale > 0.0, "the check is vacuous: the tangent is zero"
    np.testing.assert_allclose(K, dP_dU, rtol=0.0, atol=1e-6 * scale)
    return P


# --- constraints

#: A spring on the vertical displacement of the plate's top edge.
_DIRECTIONAL_SPRING = """
*constraint, type=directionalSpringPenalty, name=theConstraint
nSet=gen_top
field=displacement
component=1
penalty=10.0
"""


def test_directional_spring_penalty(tmp_path):
    model = _buildModel(tmp_path, _PLANE_BLOCK + _DIRECTIONAL_SPRING, 2)
    constraint = model.constraints["theConstraint"]
    U = localVector(constraint, lambda node, field: _noise(node, field, 1e-2))

    P = _assertTangentIsTheDerivative(constraint, U, U)

    # the spring pulls the nodes back: its residual contribution has the sign of the displacement, like a spring element
    np.testing.assert_allclose(P[1::2], 10.0 * U[1::2], rtol=1e-14)


def test_equal_value_penalty(tmp_path):
    model = _buildModel(
        tmp_path,
        _PLANE_BLOCK
        + """
*constraint, type=equalValuePenalty, name=theConstraint
nSet=gen_top
field=displacement
component=1
penalty=10.0
""",
        2,
    )
    constraint = model.constraints["theConstraint"]
    U = localVector(constraint, lambda node, field: _noise(node, field, 1e-2))

    P = _assertTangentIsTheDerivative(constraint, U, U)

    # springs pull every node towards the mean of the constrained component, and leave the other one alone
    values = U[1::2]
    np.testing.assert_allclose(P[1::2], 10.0 * (values - values.mean()), rtol=1e-13)
    np.testing.assert_array_equal(P[0::2], 0.0)


def test_equal_value_lagrangian(tmp_path):
    model = _buildModel(
        tmp_path,
        _PLANE_BLOCK
        + """
*constraint, type=equalValueLagrangian, name=theConstraint
nSet=gen_top
field=displacement
component=1
""",
        2,
    )
    constraint = model.constraints["theConstraint"]
    U = localVector(constraint, lambda node, field: _noise(node, field, 1e-2), scalarValues=[0.3, -0.7])

    P = _assertTangentIsTheDerivative(constraint, U, U)

    # g_s = u_s - u_master with the master the first node: the rows of the multipliers hold g, and each multiplier
    # adds itself to its slave and its negative to the master
    values, multipliers = U[1:6:2], U[6:]
    np.testing.assert_allclose(P[6:], values[1:] - values[0], rtol=1e-14)
    np.testing.assert_allclose(P[3:6:2], multipliers, rtol=1e-14)
    np.testing.assert_allclose(P[1], -multipliers.sum(), rtol=1e-14)


@pytest.mark.parametrize("contactType", ["linear", "quadratic"])
def test_node_to_rigid_surface_penalty(tmp_path, contactType):
    model = _buildModel(
        tmp_path,
        _PLANE_BLOCK
        + f"""
*constraint, type=nodeToRigidSurfacePenalty, name=theConstraint
nSet=gen_top
field=displacement
component=1
penalty=1e3
value=0.0
direction=1.0
type={contactType}
""",
        2,
    )
    constraint = model.constraints["theConstraint"]

    # every top node has moved past the boundary at y = 0 by far more than the perturbation
    U = localVector(constraint, lambda node, field: np.array([0.0, 0.02]) + _noise(node, field, 1e-3))

    P = _assertTangentIsTheDerivative(constraint, U, U)

    # the boundary pushes the nodes back (-y), so their residual contribution points in +y
    assert np.all(P[1::2] > 0.0)


def test_penalty_indirect_control(tmp_path):
    model = _buildModel(
        tmp_path,
        _PLANE_BLOCK
        + """
*constraint, type=penaltyIndirectControl, name=theConstraint
field=displacement
cVector='0, 1, 0, 0, 0, -1'
constrainedNSet=gen_left
loadNSet=gen_rightTop
loadVector='0, -1'
length=-1
penaltyStiffness=1e3
""",
        2,
    )
    constraint = model.constraints["theConstraint"]
    U = localVector(constraint, lambda node, field: _noise(node, field, 1e-2))
    timeStep = TimeStep(1, 0.1, 0.5, 0.1, 0.5, 0.5)

    P = _assertTangentIsTheDerivative(constraint, U, U, timeStep)

    # the controlled load on the load node, the first one: the load vector, scaled by k (L - c u), by how far the
    # constrained value c u of the three nodes after it lags behind its target L = length * t
    lag = -1.0 * timeStep.stepProgress - np.array([0.0, 1.0, 0.0, 0.0, 0.0, -1.0]) @ U[2:]
    np.testing.assert_allclose(-P[:2], 1e3 * lag * np.array([0.0, -1.0]), rtol=1e-13)
    np.testing.assert_array_equal(P[2:], 0.0)


@pytest.mark.parametrize("domainSize", [2, 3])
def test_linearized_rigid_body(tmp_path, domainSize):
    model = _buildModel(
        tmp_path,
        (_PLANE_BLOCK if domainSize == 2 else _SOLID_BLOCK)
        + """
*constraint, type=linearizedRigidBody, name=theConstraint
nSet=gen_right
referencePoint={:}
""".format(
            "gen_rightTop" if domainSize == 2 else "gen_topRightFront"
        ),
        domainSize,
    )
    constraint = model.constraints["theConstraint"]
    U = localVector(
        constraint,
        lambda node, field: _noise(node, field, 1e-2),
        scalarValues=np.linspace(-1.0, 1.0, constraint.nConstraints),
    )

    P = _assertTangentIsTheDerivative(constraint, U, U)

    # g = u_s - u_RP - phi x (x_s - x_RP), with the slaves first and the reference point after them: each multiplier
    # adds itself to its slave, and the reference point takes the negative of their sum
    nConstraints = constraint.nConstraints
    multipliers = U[-nConstraints:]
    np.testing.assert_allclose(P[:nConstraints], multipliers, rtol=1e-14)
    np.testing.assert_allclose(
        P[nConstraints : nConstraints + domainSize], -multipliers.reshape((-1, domainSize)).sum(axis=0), rtol=1e-13
    )

    # the rows of the multipliers hold g itself, computed here from the nodes' coordinates
    slaves, referencePoint = constraint.nodes[:-1], constraint.nodes[-1]
    uSlaves = U[:nConstraints].reshape((-1, domainSize))
    uReferencePoint = U[nConstraints : nConstraints + domainSize]
    rotation = U[nConstraints + domainSize : -nConstraints]
    for s, slave in enumerate(slaves):
        distance = slave.coordinates - referencePoint.coordinates
        rotated = (
            rotation[0] * np.array([-distance[1], distance[0]]) if domainSize == 2 else np.cross(rotation, distance)
        )
        np.testing.assert_allclose(
            P[-nConstraints:][s * domainSize : (s + 1) * domainSize],
            uSlaves[s] - uReferencePoint - rotated,
            rtol=1e-12,
            atol=1e-15,
        )


def test_rigid_body(tmp_path):
    model = _buildModel(
        tmp_path,
        _SOLID_BLOCK
        + """
*constraint, type=rigidBody, name=theConstraint
nSet=gen_right
referencePoint=gen_bottomLeftBack
""",
        3,
    )
    constraint = model.constraints["theConstraint"]
    rotation = np.array([0.1, -0.2, 0.15])
    U = localVector(
        constraint,
        lambda node, field: _noise(node, field, 1e-2) if field == "displacement" else rotation,
        scalarValues=np.linspace(-1.0, 1.0, constraint.nConstraints),
    )

    P = _assertTangentIsTheDerivative(constraint, U, U)

    # g_s = -d0 - (u_s - u_RP) + T d0, with the slaves first and the reference point after them: each slave takes the
    # negative of its multiplier, and the reference point their sum
    nSlaves = len(constraint.slaveNodes)
    multipliers = U[-constraint.nConstraints :].reshape((nSlaves, 3))
    np.testing.assert_allclose(P[: 3 * nSlaves].reshape((nSlaves, 3)), -multipliers, rtol=1e-14)
    np.testing.assert_allclose(P[3 * nSlaves : 3 * nSlaves + 3], multipliers.sum(axis=0), rtol=1e-13)


def _surfaceToDiscreteRigidBodyCase(tmp_path, upperCornerOfTheSupport: tuple):
    """The contact of the nodes of the cube's bottom face (``contactPoints=nodes``) against a box below the unit cube
    whose top face is at y = 0 and whose upper corner is ``upperCornerOfTheSupport``, the model, and a state in which
    the located nodes penetrate the box's top face. The nodes are searched in the model's configuration, so a node
    farther than the search distance from the box is not located."""

    _writeBoxStl(tmp_path / "support.stl", (-1.0, -1.0, -1.0), upperCornerOfTheSupport)
    model = _buildModel(
        tmp_path,
        _SOLID_BLOCK
        + f"""
*modelGenerator, generator=surfaceElementGenerator, name=slaveFacets
surface=gen_bottom
name=slaveSurf

*modelGenerator, generator=discreteRigidBodyGenerator, name=support, executeAfterManualGeneration=True
filename={tmp_path / 'support.stl'}
rpCoordinate='0.5, -0.5, 0.5'
mass=1.0
inertia="1.0, 1.0, 1.0"

*constraint, type=surfaceToDiscreteRigidBodyPenalty, name=theConstraint
slaveSurface=slaveSurf_facets
contactPoints=nodes
rigidBody=support
penalty=4e3
searchDistance=0.5
""",
        3,
    )
    constraint = model.constraints["theConstraint"]
    constraint.updateConnectivity(model)
    rpNode = constraint.rpNode

    def nodalValue(node, field):
        if node is rpNode:
            return np.array([1e-3, 2e-3, -1e-3]) if field == "displacement" else np.array([0.01, -0.02, 0.015])
        # the slave nodes penetrate the support's top face by far more than the perturbation
        return np.array([0.0, -0.05, 0.0]) + _noise(node, field, 1e-3)

    return model, constraint, localVector(constraint, nodalValue)


def test_surface_to_discrete_rigid_body_penalty_at_nodes(tmp_path):
    """The rotation-rotation block of the reference point is excluded: the constraint omits it (it needs the second
    derivative of the exponential map), as documented in its class docstring."""

    model, constraint, U = _surfaceToDiscreteRigidBodyCase(tmp_path, (2.0, 0.0, 2.0))
    rpNode = constraint.rpNode
    rpRotation = _localIndices(constraint, lambda node, field: node is rpNode and field == "rotation")

    P = _assertTangentIsTheDerivative(constraint, U, U, excluded=rpRotation)
    assert len(constraint.nodes) == 5, "the four nodes of the face and the reference point"
    assert constraint.totalNormalForce < 0.0, "the contact must be active"

    # the support pushes every slave node up, out of its top face, and is pushed down
    assert np.all(_forcesOnNodes(constraint, P, lambda node: node is not rpNode)[:, 1] > 0.0)
    assert _forcesOnNodes(constraint, P, lambda node: node is rpNode)[0, 1] < 0.0


def test_one_located_node_against_a_discrete_rigid_body_is_assembled_alike_on_both_paths(tmp_path):
    """A support under one corner of the face only: one node is located, and the block lists exactly nDof**2 = 81
    entries (36 + 9 + 18 + 18), in an order that is not column-major: both assemblies place every value at its own
    entry, so the assembled matrices agree."""

    model, constraint, U = _surfaceToDiscreteRigidBodyCase(tmp_path, (0.1, 0.0, 0.1))
    assert len(constraint.nodes) == 2, "one node and the reference point"
    assert countEntriesOfBlock(constraint) == constraint.nDof**2

    locations = DofLocations(
        DofNumbering(model.nodeFields.values(), model.scalarVariables.values()), constraints=[constraint]
    )
    assembled = []
    for assemblyType in (VIJSystemMatrixAssembly, DirectCSRSystemMatrixAssembly):
        K = assemblyType(locations, 1)
        K.beginAssembly()
        constraint.computeKernels(U, U, np.zeros(constraint.nDof), K[constraint], None)
        assembled.append(K.assembledMatrix().toarray())

    assert np.abs(assembled[0]).max() > 0.0, "the contact must be active"
    np.testing.assert_array_equal(assembled[1], assembled[0])


#: The corners of a hexahedron whose bottom face (face 1, nodes 1 to 4) is tilted, z = 0.3 x + 0.1 y - 0.2 x y: its
#: outward normals are oblique and differ from facet to facet.
_TILTED_HEXAHEDRON_CORNERS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.3],
        [1.0, 1.0, 0.2],
        [0.0, 1.0, 0.1],
        [0.0, 0.0, 1.5],
        [1.0, 0.0, 1.5],
        [1.0, 1.0, 1.5],
        [0.0, 1.0, 1.5],
    ]
)

#: The corners of the edges of a hexahedron, in the order of the midside nodes 9 to 20 of a C3D20(R).
_HEXAHEDRON_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def _tiltedHexahedron(elType: str) -> str:
    """One hexahedron of ``elType`` (C3D8, or C3D20R with its midside nodes at the middle of its edges) with the
    tilted bottom face of :data:`_TILTED_HEXAHEDRON_CORNERS`, and the surface ``bottom`` on that face."""

    coordinates = list(_TILTED_HEXAHEDRON_CORNERS)
    if elType == "C3D20R":
        coordinates += [
            0.5 * (_TILTED_HEXAHEDRON_CORNERS[i] + _TILTED_HEXAHEDRON_CORNERS[j]) for i, j in _HEXAHEDRON_EDGES
        ]
    nodeLines = "\n".join(
        f"{label}, {x:.17g}, {y:.17g}, {z:.17g}" for label, (x, y, z) in enumerate(coordinates, start=1)
    )
    connectivity = ", ".join(str(label) for label in range(1, len(coordinates) + 1))
    return (
        _MATERIAL
        + f"""
*node
{nodeLines}

*element, type={elType}, provider=edelweiss, elset=block
1, {connectivity}

*section, name=section1, material=linearelastic, type=solid
block

*surface, type=element, name=bottom
block, 1
"""
    )


#: The element types and facet triangulations the bedding of a 3D face is checked with.
_BEDDED_HEXAHEDRA = [("C3D8", "corner"), ("C3D20R", "corner"), ("C3D20R", "midside")]

#: The element types and facet triangulations the bedding of a 2D edge is checked with; CAX4 (Marmot) in an
#: axisymmetric model.
_BEDDED_QUADRILATERALS = [("CPE4", "corner"), ("CPE8R", "corner"), ("CPE8R", "midside"), ("CAX4", "corner")]


def _beddedQuadrilaterals(elType: str, length: float, nX: int, thickness: float) -> tuple[str, bool]:
    """A plane block ``gen`` of ``elType`` on [0, length] x [0, 1] with the section thickness ``thickness``, and whether
    its model is axisymmetric: CAX4 is Marmot's axisymmetric element (the test is skipped without Marmot), the others
    are elements of the edelweiss provider."""

    axisymmetric = elType.startswith("CAX")
    if axisymmetric:
        pytest.importorskip("edelweissfe.elements.marmotelement.element")
    material, provider = (_MARMOT_MATERIAL, "marmot") if axisymmetric else (_MATERIAL, "edelweiss")
    deck = (
        material
        + f"""
*modelGenerator, generator=planeRectQuad, name=gen
x0=0, y0=0, l={length}, h=1.0, nX={nX}, nY=1, elType={elType}, elProvider={provider}

*section, name=section1, thickness={thickness}, material=linearelastic, type=plane
gen_all
"""
    )
    return deck, axisymmetric


@pytest.mark.parametrize("elType, triangulation", _BEDDED_HEXAHEDRA)
def test_elastic_bedding_at_quadrature_points_of_a_tilted_face(tmp_path, elType, triangulation):
    """Normal and tangential springs at the quadrature points of a tilted, warped face, in tension and compression,
    interpolated with the 4- or 8-node parent face; pressed uniformly into the bedding, the face is pushed back by the
    bedding moduli times its area."""

    model = _buildModel(
        tmp_path,
        _tiltedHexahedron(elType)
        + f"""
*constraint, type=elasticBedding, name=theConstraint
surface=bottom, normalModulus=50.0, tangentialModulus=20.0, triangulation={triangulation}
""",
        3,
    )
    constraint = model.constraints["theConstraint"]
    U = localVector(constraint, lambda node, field: _noise(node, field, 1e-2))
    _assertTangentIsTheDerivative(constraint, U, U)

    # a uniform motion: the bedding pushes back with k_n along the normal and k_t along the tangents of each facet
    normals = constraint.slave.referenceNormals()
    motion = np.array([0.01, -0.02, -0.03])
    P = residualContributionAndTangent(constraint, localVector(constraint, lambda node, field: motion), None)[0]
    normalMotions = (normals @ motion)[:, None] * normals
    expected = constraint.slave.areas @ (50.0 * normalMotions + 20.0 * (motion - normalMotions))
    np.testing.assert_allclose(_forcesOnNodes(constraint, P, lambda node: True).sum(axis=0), -expected, rtol=1e-12)


@pytest.mark.parametrize("elType", ["C3D8", "C3D20R"])
@pytest.mark.parametrize("driven", [True, False])
def test_bolt_preload_of_a_tilted_hexahedron(tmp_path, elType, driven):
    """The preload of a shaft with an oblique axis, driven towards a target of its mean axial stress and held: the
    eigenstress of the shortening of the increment is self-equilibrated, and the row of the shortening holds the force
    of the shaft minus the target times its cross section plus the stabilization (driven), or the shortening of the
    increment (held)."""

    model = _buildModel(
        tmp_path,
        _tiltedHexahedron(elType)
        + """
*constraint, type=boltPreload, name=theConstraint
elSet=block, normal='0.2, -0.3, 1.0'
""",
        3,
    )
    constraint = model.constraints["theConstraint"]
    if driven:
        constraint.drive(lambda stepProgress: 7.0 + 3.0 * stepProgress, "preload")
    U = localVector(constraint, lambda node, field: _noise(node, field, 1e-2), scalarValues=[0.02])
    dU = 0.5 * U
    timeStep = TimeStep(1, 0.5, 0.5, 0.5, 0.5, 0.5)

    P = _assertTangentIsTheDerivative(constraint, U, dU, timeStep)

    forces = _forcesOnNodes(constraint, P, lambda node: True)
    positions = np.array([node.coordinates for node in constraint.nodes])
    scale = np.abs(forces).max()
    assert scale > 0.0
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12 * scale)
    np.testing.assert_allclose(np.cross(positions, forces).sum(axis=0), 0.0, atol=1e-12 * scale)

    # evaluated once more at U: the finite differences left the state of a perturbed evaluation
    P, K = residualContributionAndTangent(constraint, U, dU, timeStep)
    if driven:
        np.testing.assert_allclose(
            P[-1], constraint.area * (constraint.meanAxialStress - 8.5) + constraint.stabilizationForce, rtol=1e-12
        )
        assert constraint.stabilizationForce != 0.0
    else:
        np.testing.assert_allclose(P[-1], K[-1, -1] * dU[-1], rtol=1e-12)


@pytest.mark.parametrize("elType, triangulation", _BEDDED_QUADRILATERALS)
def test_tensionless_elastic_bedding_at_nodes(tmp_path, elType, triangulation):
    """A tensionless bedding at the nodes of the bottom of a plane or axisymmetric block, its left part pressed into
    the bedding and its right part lifted off: the pressed nodes are pushed back, along the normal and the tangent, and
    the lifted ones are free; so is the node on the axis of an axisymmetric model, which stands for no area."""

    deck, axisymmetric = _beddedQuadrilaterals(elType, length=1.0, nX=4, thickness=1.0)
    model = _buildModel(
        tmp_path,
        deck
        + f"""
*constraint, type=elasticBedding, name=theConstraint
surface=gen_bottom, normalModulus=50.0, tangentialModulus=20.0, tension=False, contactPoints=nodes, triangulation={triangulation}
""",
        2,
        axisymmetric,
    )
    constraint = model.constraints["theConstraint"]

    # pressed in up to x = 0.5, lifted off from x = 0.75, by far more than the perturbation
    def nodalValue(node, field):
        return np.array([0.01, -0.05 + 0.09 * node.coordinates[0]]) + _noise(node, field, 1e-3)

    U = localVector(constraint, nodalValue)
    P = _assertTangentIsTheDerivative(constraint, U, U)

    forces = _forcesOnNodes(constraint, P, lambda node: True)
    x = np.array([node.coordinates[0] for node in constraint.nodes])
    pressed = (x <= 0.5) & (constraint.slave.areas > 0.0)
    assert pressed.sum() >= 2
    assert np.all(forces[pressed, 1] > 0.0) and np.all(forces[pressed, 0] < 0.0), "the pressed nodes are pushed back"
    np.testing.assert_array_equal(forces[~pressed], 0.0)
    if axisymmetric:
        assert np.count_nonzero(constraint.slave.areas == 0.0) == 1, "the node on the axis stands for no area"


def _isOfTheUpperBlock(node: Node) -> bool:
    """Whether a node of ``_TWO_PLANE_BLOCKS`` or ``_TWO_SOLID_BLOCKS`` belongs to the upper block."""

    return node.coordinates[1] > 1.02


def _nodeToDeformableSurfaceCase(tmp_path, deck: str, domainSize: int, options: str, tangential: float):
    """The node-to-deformable-surface constraint between the two blocks of ``deck``, and a state in which the upper
    block has moved down by 0.1 -- penetrating the lower one by 0.05 -- and sideways by ``tangential``."""

    model = _buildModel(
        tmp_path,
        deck
        + f"""
*constraint, name=theConstraint, type=nodeToDeformableSurfacePenalty
slaveSurface=slaveSurf_facets, masterSurface=masterSurf_facets, penalty=1e3, searchDistance=2.0, {options}
""",
        domainSize,
    )
    constraint = model.constraints["theConstraint"]
    constraint.updateConnectivity(model)

    def nodalValue(node, field):
        motion = np.zeros(domainSize)
        if _isOfTheUpperBlock(node):
            motion[0] = tangential
            motion[1] = -0.1
        return motion + _noise(node, field, 1e-4)

    U = localVector(constraint, nodalValue)
    return constraint, U


def _slaveAndMasterForces(constraint, P) -> tuple[np.ndarray, np.ndarray]:
    """The forces of a node-to-deformable-surface contact of :func:`_nodeToDeformableSurfaceCase` on the slave nodes
    (the upper block's), one row each, and their sum on the master nodes (the lower block's)."""

    return (
        _forcesOnNodes(constraint, P, _isOfTheUpperBlock),
        _forcesOnNodes(constraint, P, lambda node: not _isOfTheUpperBlock(node)).sum(axis=0),
    )


@pytest.mark.parametrize(
    "options, tangential",
    [
        ("type=linear, sliding=small", 0.0),
        ("type=quadratic, sliding=small", 0.0),
        # stick: the tangential trial force stays well below the friction limit mu * N
        ("type=linear, sliding=small, mu=0.3, tangentPenalty=1e3", 1e-3),
        # slip: the tangential trial force exceeds the friction limit by far
        ("type=linear, sliding=small, mu=0.3, tangentPenalty=1e3", 5e-2),
        ("type=quadratic, sliding=finite", 0.0),
    ],
    ids=["small-linear", "small-quadratic", "friction-stick", "friction-slip", "finite-quadratic"],
)
def test_node_to_deformable_surface_penalty_2d(tmp_path, options, tangential):
    constraint, U = _nodeToDeformableSurfaceCase(tmp_path, _TWO_PLANE_BLOCKS, 2, options, tangential)

    P = _assertTangentIsTheDerivative(constraint, U, U)
    assert np.all(constraint._normalForceCurrent < 0.0), "every slave node must be in contact"

    # the contact pushes the blocks apart: every slave node up, the master nodes down; and friction opposes the slide
    slaveForces, masterForce = _slaveAndMasterForces(constraint, P)
    assert np.all(slaveForces[:, 1] > 0.0) and masterForce[1] < 0.0
    if tangential:
        assert slaveForces[:, 0].sum() < 0.0


def test_node_to_deformable_surface_penalty_3d_finite_sliding(tmp_path):
    constraint, U = _nodeToDeformableSurfaceCase(tmp_path, _TWO_SOLID_BLOCKS, 3, "type=quadratic, sliding=finite", 0.0)

    P = _assertTangentIsTheDerivative(constraint, U, U)
    assert np.all(constraint._normalForceCurrent < 0.0), "every slave node must be in contact"

    # the contact pushes the blocks apart: every slave node up, the master nodes down
    slaveForces, masterForce = _slaveAndMasterForces(constraint, P)
    assert np.all(slaveForces[:, 1] > 0.0) and masterForce[1] < 0.0


# --- the check itself: it refuses input that does not fit the constraint with an exception, which ``python -O`` keeps


def test_the_check_refuses_values_that_do_not_fill_the_layout_of_the_constraint(tmp_path):
    model = _buildModel(tmp_path, _PLANE_BLOCK + _DIRECTIONAL_SPRING, 2)
    constraint = model.constraints["theConstraint"]

    with pytest.raises(ValueError, match="degrees of freedom"):
        localVector(constraint, lambda node, field: _noise(node, field, 1e-2), scalarValues=[1.0])


def test_the_check_refuses_an_entry_of_the_block_outside_the_constraint(tmp_path, monkeypatch):
    model = _buildModel(tmp_path, _PLANE_BLOCK + _DIRECTIONAL_SPRING, 2)
    constraint = model.constraints["theConstraint"]
    U = localVector(constraint, lambda node, field: _noise(node, field, 1e-2))

    localRows, localColumns = constraint.localEntriesOfBlock()
    localColumns = localColumns.copy()
    localColumns[-1] = constraint.nDof
    monkeypatch.setattr(constraint, "localEntriesOfBlock", lambda: (localRows, localColumns))

    with pytest.raises(ValueError, match="outside"):
        residualContributionAndTangent(constraint, U, U)


# --- element loads


def test_python_element_body_force_is_the_negative_external_load(tmp_path):
    """On a rectangular bilinear quad, a constant body force ``b`` puts ``b * area * thickness / 4`` on each node."""

    model = _buildModel(
        tmp_path,
        _MATERIAL
        + """
*modelGenerator, generator=planeRectQuad, name=gen
x0=0, y0=0, l=2.0, h=1.0, nX=1, nY=1, elType=CPE4, elProvider=edelweiss

*section, name=section1, thickness=3.0, material=linearelastic, type=plane
gen_all
""",
        2,
    )
    (element,) = model.elements.values()
    load = np.array([0.3, -0.7])

    P = np.zeros(element.nDof)
    K = np.zeros(element.nDof**2)
    element.computeBodyForce(P, K, load, np.zeros(element.nDof), 0.0, 1.0)

    externalLoadPerNode = load * 2.0 * 1.0 * 3.0 / 4.0
    np.testing.assert_allclose(P.reshape((-1, 2)), np.tile(-externalLoadPerNode, (4, 1)), rtol=1e-14)
    np.testing.assert_array_equal(K, 0.0)


def test_point_mass_body_force_is_the_negative_external_load():
    """A point mass reads the body force as an acceleration: the external load is mass times it."""

    model = FEModel(3)
    pointMass = PointMass(1, [Node(1, np.zeros(3))], model, mass=2.5, inertia=[1.0, 1.0, 1.0])
    gravity = np.array([0.0, -9.81, 0.0])

    P = np.zeros(pointMass.nDof)
    pointMass.computeBodyForce(P, np.zeros(pointMass.nDof**2), gravity, np.zeros(pointMass.nDof), 0.0, 1.0)

    np.testing.assert_array_equal(P[:3], -2.5 * gravity)
    np.testing.assert_array_equal(P[3:], 0.0)


#: Marmot's linear elastic material, for the Marmot element loads.
_MARMOT_MATERIAL = """
*material, name=LinearElastic, id=linearelastic
100.0, 0.3
"""


def test_marmot_element_body_force_is_the_negative_external_load(tmp_path):
    """On a brick, a constant body force ``b`` puts ``b * volume / 8`` on each node of a trilinear hexahedron."""

    pytest.importorskip("edelweissfe.elements.marmotelement.element")
    model = _buildModel(
        tmp_path,
        _MARMOT_MATERIAL
        + """
*modelGenerator, generator=boxGen, name=gen
x0=0, y0=0, z0=0, lX=2.0, lY=1.0, lZ=0.5, nX=1, nY=1, nZ=1, elType=C3D8

*section, name=section1, material=linearelastic, type=solid
gen_all
""",
        3,
    )
    (element,) = model.elements.values()
    load = np.array([0.3, -0.7, 0.2])

    P = np.zeros(element.nDof)
    K = np.zeros(element.nDof**2)
    element.computeBodyForce(P, K, load, np.zeros(element.nDof), 0.0, 1.0)

    externalLoadPerNode = load * 2.0 * 1.0 * 0.5 / 8.0
    np.testing.assert_allclose(P.reshape((-1, 3)), np.tile(-externalLoadPerNode, (8, 1)), rtol=1e-13)
    np.testing.assert_array_equal(K, 0.0)


@pytest.mark.parametrize("loadType, load", [("pressure", [0.4]), ("surface traction", [0.3, -0.7])])
def test_marmot_element_distributed_load_is_the_negative_external_load(tmp_path, loadType, load):
    """A constant pressure ``p`` on the top face of a rectangle acts against the outward normal, a traction ``t`` acts
    as given; each puts half of its resultant on each of the two face nodes."""

    pytest.importorskip("edelweissfe.elements.marmotelement.element")
    model = _buildModel(
        tmp_path,
        _MARMOT_MATERIAL
        + """
*modelGenerator, generator=planeRectQuad, name=gen
x0=0, y0=0, l=2.0, h=1.0, nX=1, nY=1, elType=CPE4

*section, name=section1, thickness=3.0, material=linearelastic, type=plane
gen_all
""",
        2,
    )
    ((faceID, (element,)),) = model.surfaces["gen_top"].items()
    load = np.array(load)

    P = np.zeros(element.nDof)
    K = np.zeros(element.nDof**2)
    element.computeDistributedLoad(loadType, P, K, faceID, load, np.zeros(element.nDof), 0.0, 1.0)

    faceLength, thickness = 2.0, 3.0
    resultant = -load[0] * np.array([0.0, 1.0]) if loadType == "pressure" else load
    externalLoad = np.zeros((4, 2))
    for i, node in enumerate(element.nodes):
        if node.coordinates[1] == 1.0:
            externalLoad[i] = 0.5 * resultant * faceLength * thickness

    np.testing.assert_allclose(P.reshape((-1, 2)), -externalLoad, rtol=1e-13, atol=1e-15)


def test_marmot_follower_pressure_tangent_is_the_derivative_of_its_residual_contribution():
    """A pressure on the current surface of an updated-Lagrangian element follows the deformation, so its residual
    contribution has a tangent, which Marmot computes together with the load; checked by central differences on every
    face of a brick in a deformed state."""

    elementModule = pytest.importorskip("edelweissfe.elements.marmotelement.element")
    try:
        element = elementModule.MarmotElementWrapper("C3D8UL", 1)
    except NotImplementedError:
        pytest.skip("this Marmot build has no C3D8UL")

    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    element.setNodes([Node(i, np.array(x, dtype=float)) for i, x in enumerate(corners)])
    element.setMaterial("COMPRESSIBLEHYPERELASTICITY", np.array([0, 6, 1500.0, 3500.0, 1, 3]))
    element.initializeElement()
    nDof = element.nDof
    U = 0.05 * np.random.default_rng(0).standard_normal(nDof)

    def pressureContributionAndTangent(faceID, U):
        P = np.zeros(nDof)
        K = np.zeros(nDof * nDof)
        element.computeDistributedLoad("pressure", P, K, faceID, np.array([2.0]), U, 0.0, 1.0)
        return P, K.reshape((nDof, nDof), order="F")

    for faceID in range(1, 7):
        _, K = pressureContributionAndTangent(faceID, U)
        dP_dU = centralDifferences(lambda U: pressureContributionAndTangent(faceID, U)[0], U)

        scale = np.abs(K).max()
        assert scale > 0.0
        np.testing.assert_allclose(K, dP_dU, rtol=0.0, atol=1e-6 * scale, err_msg=f"face {faceID}")
