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
#  Paul Hofer Paul.Hofer@uibk.ac.at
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
"""Unit tests for :mod:`edelweissfe.constraints.elasticbedding`. Its tangent is checked against finite differences in
``test_residual_tangent_convention.py``."""

import numpy as np
import pytest
from test_residual_tangent_convention import (
    _BEDDED_QUADRILATERALS,
    _MATERIAL,
    _beddedQuadrilaterals,
    _buildModel,
    _tiltedHexahedron,
)

from edelweissfe.constraints.base.contactpoints import ContactPoints
from edelweissfe.constraints.elasticbedding import Constraint as ElasticBedding
from edelweissfe.generators.surfaceelementgenerator import buildContactFacets
from edelweissfe.journal.journal import Journal
from edelweissfe.surfaces.entitybasedsurface import EntityBasedSurface
from edelweissfe.utils.facetcontactgeometry import facetNormalAndMeasure
from edelweissfe.utils.residualtangentcheck import (
    localVector,
    residualContributionAndTangent,
)

#: Four by one plane-strain quads on [0, 2] x [0, 1], two thick: the bottom is 2 long and stands for the area 4.
_PLANE_BLOCK = (
    _MATERIAL
    + """
*modelGenerator, generator=planeRectQuad, name=gen
x0=0, y0=0, l=2.0, h=1.0, nX=4, nY=1, elType=CPE4, elProvider=edelweiss

*section, name=section1, thickness=2.0, material=linearelastic, type=plane
gen_all
"""
)

#: One hexahedron on the unit cube.
_CUBE = (
    _MATERIAL
    + """
*modelGenerator, generator=boxGen, name=gen
x0=0, y0=0, z0=0, lX=1.0, lY=1.0, lZ=1.0, nX=1, nY=1, nZ=1, elType=C3D8, elProvider=edelweiss

*section, name=section1, material=linearelastic, type=solid
gen_all
"""
)


def _bedding(tmp_path, deck: str, domainSize: int, options: str, axisymmetric: bool = False) -> ElasticBedding:
    """The elastic bedding ``bed`` with ``options`` in the model of ``deck``."""

    model = _buildModel(
        tmp_path, deck + f"\n*constraint, type=elasticBedding, name=bed\n{options}\n", domainSize, axisymmetric
    )
    return model.constraints["bed"]


def _uniformMotion(constraint, motion: np.ndarray) -> np.ndarray:
    """The local solution of a constraint whose nodes all move by ``motion``."""

    return localVector(constraint, lambda node, field: motion)


@pytest.mark.parametrize("contactPoints", ["quadraturePoints", "nodes"])
def test_the_normals_of_a_tilted_face_are_its_outward_facet_normals(tmp_path, contactPoints):
    constraint = _bedding(
        tmp_path, _tiltedHexahedron("C3D8"), 3, f"surface=bottom, normalModulus=1.0, contactPoints={contactPoints}"
    )
    normals = constraint.slave.referenceNormals()

    facetNormals = [
        facetNormalAndMeasure(np.array([n.coordinates for n in f.nodes]))[0] for f in constraint.slave.facets
    ]
    assert not np.allclose(facetNormals[0], facetNormals[1]), "the face is warped"
    for normal in facetNormals:
        assert normal[2] < -0.9, "outward: down, out of the hexahedron"
    if contactPoints == "quadraturePoints":
        np.testing.assert_allclose(normals, np.repeat(facetNormals, 3, axis=0), rtol=1e-14)
    else:
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, rtol=1e-14)
        assert np.all(normals[:, 2] < -0.9)


def test_a_kind_of_contact_points_without_normals_says_so():
    with pytest.raises(NotImplementedError, match="knows no normals"):
        ContactPoints.referenceNormals(object())


def test_nodes_on_a_crease_are_refused_and_quadrature_points_are_not(tmp_path):
    """Where two bedded faces meet at an edge, a node would need a normal per face: it is refused. The quadrature points
    each take the normal of their own facet, also under a fixed normal that points out of both faces."""

    deck = _CUBE + "\n*surface, type=element, name=corner\ngen_all, 1\ngen_all, 3\n"
    for normal in ("surface", "'-1, -1, 0'"):
        with pytest.raises(ValueError, match="Constraint 'bed': node .* of 'bed_facets' lies on a crease"):
            _bedding(tmp_path, deck, 3, f"surface=corner, normalModulus=1.0, contactPoints=nodes, normal={normal}")

    normals = _bedding(tmp_path, deck, 3, "surface=corner, normalModulus=1.0").slave.referenceNormals()
    assert {tuple(normal) for normal in normals.round(12)} == {(0.0, -1.0, 0.0), (-1.0, 0.0, 0.0)}

    constraint = _bedding(tmp_path, deck, 3, "surface=corner, normalModulus=1.0, normal='-1, -1, 0'")
    assert constraint.nPoints == 2 * 2 * 3


def test_a_fixed_normal_must_point_out_of_the_surface(tmp_path):
    """Into the body (a bedding above the bottom) or along a face of the surface (the side of the corner)."""

    with pytest.raises(ValueError, match="Constraint 'bed': the fixed normal .* at 5 of its 5 points"):
        _bedding(tmp_path, _PLANE_BLOCK, 2, "surface=gen_bottom, normalModulus=1.0, contactPoints=nodes, normal='1, 1'")

    deck = _CUBE + "\n*surface, type=element, name=corner\ngen_all, 1\ngen_all, 3\n"
    with pytest.raises(ValueError, match="Constraint 'bed': the fixed normal .* at 6 of its 12 points"):
        _bedding(tmp_path, deck, 3, "surface=corner, normalModulus=1.0, normal='0, -1, 0'")


def test_a_node_between_facets_that_face_opposite_ways_is_refused(tmp_path):
    deck = (
        _PLANE_BLOCK
        + """
*elSet, elSet=first
1
*elSet, elSet=second
2
*surface, type=element, name=bothSidesOfAnEdge
first, 2
second, 4
"""
    )
    with pytest.raises(ValueError, match="Constraint 'bed': node .* lies on a crease"):
        _bedding(tmp_path, deck, 2, "surface=bothSidesOfAnEdge, normalModulus=1.0, contactPoints=nodes")


@pytest.mark.parametrize("contactPoints", ["quadraturePoints", "nodes"])
@pytest.mark.parametrize("elType, triangulation", _BEDDED_QUADRILATERALS)
def test_a_uniform_motion_gives_the_tractions_of_the_moduli_on_the_area(tmp_path, elType, triangulation, contactPoints):
    """The springs stand for the area of the surface of the body: pressed in by 0.02 and moved sideways by 0.01, the
    bottom of [0, 2] x [0, 1] carries the pressure k_n 0.02 and the shear traction k_t 0.01 everywhere, over the area
    2 x 2 of a plane section two thick, or the disk of radius 2 of an axisymmetric model, pi 2^2. A point on the axis
    stands for no area and reports no traction."""

    deck, axisymmetric = _beddedQuadrilaterals(elType, length=2.0, nX=4, thickness=2.0)
    constraint = _bedding(
        tmp_path,
        deck,
        2,
        f"surface=gen_bottom, normalModulus=50.0, tangentialModulus=20.0, contactPoints={contactPoints}, "
        f"triangulation={triangulation}",
        axisymmetric,
    )
    P = residualContributionAndTangent(constraint, _uniformMotion(constraint, np.array([0.01, -0.02])), None)[0]

    area = np.pi * 2.0**2 if axisymmetric else 2.0 * 2.0
    np.testing.assert_allclose(constraint.slave.areas.sum(), area, rtol=1e-12)
    onTheAxis = constraint.slave.areas == 0.0
    assert np.count_nonzero(onTheAxis) == (1 if axisymmetric and contactPoints == "nodes" else 0)

    traction = np.array([-20.0 * 0.01, 50.0 * 0.02])
    np.testing.assert_allclose(constraint.getNormalPressures()[~onTheAxis], 50.0 * 0.02, rtol=1e-12)
    np.testing.assert_allclose(
        constraint.getTractions()[~onTheAxis], np.tile(traction, (np.count_nonzero(~onTheAxis), 1))
    )
    np.testing.assert_array_equal(constraint.getTractions()[onTheAxis], 0.0)
    np.testing.assert_allclose(constraint.totalNormalForce, -50.0 * 0.02 * area, rtol=1e-12)
    np.testing.assert_allclose(-P.reshape((-1, 2)).sum(axis=0), traction * area, rtol=1e-12)


@pytest.mark.parametrize("tension", [True, False])
def test_a_surface_lifted_off_a_tensionless_bedding_is_free(tmp_path, tension):
    constraint = _bedding(
        tmp_path,
        _PLANE_BLOCK,
        2,
        f"surface=gen_bottom, normalModulus=50.0, tangentialModulus=20.0, tension={tension}",
    )
    P, K = residualContributionAndTangent(constraint, _uniformMotion(constraint, np.array([0.01, 0.02])), None)

    if tension:
        np.testing.assert_allclose(constraint.getNormalPressures(), -50.0 * 0.02, rtol=1e-12)
        assert np.abs(K).max() > 0.0
    else:
        np.testing.assert_array_equal(P, 0.0)
        np.testing.assert_array_equal(K, 0.0)
        np.testing.assert_array_equal(constraint.getTractions(), 0.0)


def test_a_tensionless_bedding_at_rest_holds_the_body(tmp_path):
    """At rest every point touches the bedding: its springs act from the start, so that a body supported by the
    bedding alone has a regular tangent in the first iteration."""

    constraint = _bedding(tmp_path, _PLANE_BLOCK, 2, "surface=gen_bottom, normalModulus=50.0, tension=False")
    K = residualContributionAndTangent(constraint, np.zeros(constraint.nDof), None)[1]
    assert np.all(np.diag(K).reshape((-1, 2))[:, 1] >= 0.0)
    assert np.abs(K).max() > 0.0


def test_a_fixed_normal_replaces_the_normal_of_the_surface(tmp_path):
    U = None
    residuals = []
    for normal in ("surface", "'0, -3'", "'1, -1'"):
        constraint = _bedding(
            tmp_path,
            _PLANE_BLOCK,
            2,
            f"surface=gen_bottom, normalModulus=50.0, tangentialModulus=20.0, normal={normal}",
        )
        U = _uniformMotion(constraint, np.array([0.01, -0.02])) if U is None else U
        residuals.append(residualContributionAndTangent(constraint, U, None)[0])

    np.testing.assert_allclose(residuals[1], residuals[0], rtol=1e-14)
    normal = np.array([1.0, -1.0]) / np.sqrt(2.0)
    tangent = np.array([normal[1], -normal[0]])
    motion = np.array([0.01, -0.02])
    expected = 4.0 * (50.0 * (normal @ motion) * normal + 20.0 * (tangent @ motion) * tangent)
    np.testing.assert_allclose(residuals[2].reshape((-1, 2)).sum(axis=0), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "options, message",
    [
        ("surface=gen_bottom, normalModulus=0.0", "normalModulus must be positive"),
        ("surface=gen_bottom, normalModulus=nan", "normalModulus must be positive"),
        ("surface=gen_bottom, normalModulus=1.0, tangentialModulus=-1.0", "tangentialModulus must not be negative"),
        ("surface=nowhere, normalModulus=1.0", "surface 'nowhere' is not defined"),
        ("surface=gen_bottom, normalModulus=1.0, nQuadraturePoints=4", "no 4-point rule"),
        ("surface=gen_bottom, normalModulus=1.0, contactPoints=vertices", "contactPoints 'vertices'"),
        ("surface=gen_bottom, normalModulus=1.0, triangulation=edges", "triangulation 'edges'"),
        ("surface=gen_bottom, normalModulus=1.0, normal=up", "normal 'up' is neither"),
        ("surface=gen_bottom, normalModulus=1.0, normal='0, 0, 1'", "with 2 components"),
        ("surface=gen_bottom, normalModulus=1.0, normal='0, 0'", "nonzero direction"),
        ("surface=gen_bottom, normalModulus=1.0, normal='nan, 1'", "finite"),
    ],
)
def test_invalid_options_are_refused_at_setup_with_the_name_of_the_constraint(tmp_path, options, message):
    with pytest.raises(ValueError, match=f"Constraint 'bed': .*{message}"):
        _bedding(tmp_path, _PLANE_BLOCK, 2, options)


def test_the_sets_of_the_facets_must_not_exist(tmp_path):
    deck = (
        _PLANE_BLOCK + "\n*modelGenerator, generator=surfaceElementGenerator, name=facets\nsurface=gen_top\nname=bed\n"
    )
    with pytest.raises(ValueError, match="Constraint 'bed': the set 'bed_facets' .* exists already"):
        _bedding(tmp_path, deck, 2, "surface=gen_bottom, normalModulus=1.0")


def test_a_surface_without_faces_is_refused(tmp_path):
    model = _buildModel(tmp_path, _PLANE_BLOCK, 2)
    model.surfaces["empty"] = EntityBasedSurface("empty", {})
    with pytest.raises(ValueError, match="Constraint 'bed': its surface has no faces"):
        ElasticBedding.fromConstraintDefinition(
            "bed", {"surface": "empty", "normalModulus": "1.0"}, model, Journal(verbose=False)
        )


class _ChangeOfTheSurface:
    """A change of the mesh that touches the surface ``touched`` and nothing else."""

    def __init__(self, touched: str):
        self.touched = touched

    def touchesSurface(self, name: str) -> bool:
        return name == self.touched


def test_a_change_of_its_surface_regenerates_the_points(tmp_path):
    model = _buildModel(
        tmp_path,
        _PLANE_BLOCK + "\n*constraint, type=elasticBedding, name=bed\nsurface=gen_bottom, normalModulus=50.0\n",
        2,
    )
    constraint = model.constraints["bed"]
    assert not constraint.refresh(model, _ChangeOfTheSurface("gen_top"))

    # a refinement replaces the faces of the surface; the facet modifier retiles them, the constraint takes them
    oldSlave = constraint.slave
    with model.topology.changes():
        model.surfaces["gen_bottom"].replaceData({1: [model.elements[1], model.elements[2]]})
        buildContactFacets(model, "gen_bottom", "bed", "corner", "facetConsistent", Journal(verbose=False))
    assert constraint.refresh(model, _ChangeOfTheSurface("gen_bottom"))
    assert constraint.slave is not oldSlave
    assert constraint.nPoints == 2 * 3
    assert constraint.nDof == constraint.nPoints * 2 * 2


def test_the_explicit_evaluation_and_the_bound_of_the_stiffness(tmp_path):
    """The forces without the tangent are those with it; isotropic springs at nodes bound the rows of a node by the
    stiffness of its spring times the weight of the row."""

    constraint = _bedding(
        tmp_path,
        _PLANE_BLOCK,
        2,
        "surface=gen_bottom, normalModulus=50.0, tangentialModulus=50.0, contactPoints=nodes",
    )
    U = _uniformMotion(constraint, np.array([0.01, -0.02]))
    P = residualContributionAndTangent(constraint, U, None)[0]
    PExplicit = np.zeros(constraint.nDof)
    constraint.prepareExplicitEvaluation()
    constraint.computeKernelsExplicit(U, U, PExplicit, None)
    np.testing.assert_allclose(PExplicit, P, rtol=1e-14)

    weights = np.linspace(1.0, 2.0, constraint.nDof)
    bound = np.zeros(constraint.nDof)
    constraint.addBoundOfAbsoluteStiffnessTimes(U, U, weights, bound, None)
    np.testing.assert_allclose(bound, 50.0 * np.repeat(constraint.slave.areas, 2) * weights, rtol=1e-12)
