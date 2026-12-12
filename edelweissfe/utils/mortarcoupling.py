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
#  Manuel Hradsky manuel.hradsky@uibk.ac.at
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

"""
The mortar coupling of a non-mortar (slave) and a mortar (master) contact surface: the matrices D and
M (called C in the constraint), the gap matrices from which the weighted gap is formed, and the nodal
scaling factor.

Every step follows a published formulation; where two sources are composed, or a source is applied
beyond the case it treats, the step says so.

Three dimensions -- Popp, Gitterle, Gee & Wall 2010, Section 4 and Appendix A:

* an auxiliary plane per slave (sub-)segment through its centre ``x0``, with the interpolated nodal
  normal there as its normal ``n0`` (Algorithm 1; cf. the linearisations, Eqs. A15 and A18);
* the projection of slave and master (sub-)segments into it along ``n0`` (cf. Eq. A17), clipping
  by Sutherland & Hodgman, a fan triangulation of the overlap from its first vertex (this
  implementation's choice; Popp et al. triangulate around the polygon's centre), a 7-point rule
  per cell (Dunavant 1985; recommended by Farah, Popp & Wall 2015, and used by Puso & Laursen 2004,
  Section 3.1, for most of their examples);
* quadratic facets split into linear sub-segments for the clipping, Popp et al. 2010, Section 4.2,
  and Puso, Laursen & Solberg 2008, Fig. 3;
* the Gauss point mapped back along ``n0``, Eq. A12, by the inverse of the isoparametric map of
  the whole projected facet, and attributed to the facet that contains it. For linear facets this
  is Eq. A12 itself. For quadratic ones it replaces the affine sub-segment map of Popp et al.
  2010, Eq. 42, and Puso et al. 2008, Eqs. 31-32, which keeps a point with the facet whose
  sub-segment produced it even where an edge curved in the surface puts it in the neighbour; the
  attribution is this implementation's step (see :func:`_locate`);
* D, M and the weighted gap on the cells, Eqs. 39-41, with the interpolated normal at the
  Gauss point, Eq. A11.

Two dimensions -- Popp, Gee & Wall 2009, Section 4 and Appendix A:

* segment end points from projecting slave nodes onto the master element along the nodal normal,
  Eq. 44, and master nodes onto the slave element along the interpolated normal field, Eq. 45;
  of quadratic elements only the end nodes, as there;
* the Gauss points mapped linearly onto both sides, Eq. 46, with the segment Jacobian of
  Eq. 48;
* the nodal form of the weighted gap, Eq. 50.

Both dimensions:

* dual shape functions from the biorthogonality on the part of the slave element that is actually
  integrated, Popp, Seitz, Gee & Wall 2013, Section 4.1, Eqs. 21-28 -- in 2D the treatment of
  Cichosz & Bischoff 2011, Eq. 41;
* for quadratic slave elements the basis transformation of Popp, Wohlmuth, Gee & Wall 2012,
  Section 4.4.1, Eq. 4.5, with alpha = 1/3, the value Farah 2018, Section 6.2.3.2, uses for the
  analogous transformation of tet10 elements; composing it with the
  partially-integrated biorthogonality of Popp et al. 2013, which treats first-order elements, is
  this implementation's step;
* the nodal scaling factor of Popp et al. 2013, Section 4.2, Eqs. 36-38, with which the rows of
  a multiplier formulation are scaled; for quadratic elements it integrates the transformed shape
  functions and normalises with their own reference integrals -- again this implementation's
  extension of a first-order definition.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from edelweissfe.elements.contactelement.element import (
    lineGaussPoints,
    lineGaussWeights,
    triangleGaussPoints,
    triangleGaussWeights,
)
from edelweissfe.numerics.parallelizationutilities import (
    getNumberOfWorkerThreads,
    mapChunksInParallel,
)
from edelweissfe.utils.facetcontactgeometry import AXISYMMETRIC
from edelweissfe.utils.mortargeometry import (
    buildBoundingVolumeHierarchy,
    extent,
    getSubCells,
    isConvexPolygon,
    isInsideReferenceElement,
    mapPlaneToNatural,
    queryBoundingVolumeHierarchy,
    sutherlandHodgmanClip,
    tangentBasis,
    toPlaneCoordinates,
    triangulatePolygon,
)

#: Factor of the facet size by which a broadphase box is widened (see :func:`_searchBox`). Chosen here.
SEARCH_MARGIN_FACTOR = 0.15


def _searchBox(coords: np.ndarray, motion: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The broadphase box of a facet: its bounding box, widened by 15 % of its largest extent and by
    ``motion``, the distance a node may still travel before the geometry is built again. A search
    radius, not a tolerance of the formulation; a facet stays a candidate a little before it touches.
    Both are chosen here, relative to the facet and to the motion, so that the search does not depend
    on the length unit."""
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    margin = SEARCH_MARGIN_FACTOR * np.max(hi - lo) + motion
    return lo - margin, hi + margin


def _contract(subscripts: str, *operands):
    """``np.einsum`` with a contraction order chosen for speed (pairwise, through BLAS) where more than
    two operands meet; the result is the same sum up to rounding."""
    return np.einsum(subscripts, *operands, optimize=len(operands) > 2)


#: Inverse condition number below which the covered-area biorthogonality system of a slave element
#: is treated as singular and the reference-element coefficients are used instead. Not from a source:
#: Popp et al. 2013 need no such guard for first-order elements, whose shape functions are strictly
#: positive (their p. 71); the transformed quadratic ones are not.
CONDITION_LIMIT = 1e12


@dataclass
class MortarCoupling:
    """The coupling of one configuration.

    Attributes
    ----------
    D, M
        ``(nSlave, nSlave)`` and ``(nSlave, nMaster)`` mortar matrices, Popp et al. 2010,
        Eqs. 39-40; D in the full, for quadratic elements non-diagonal form of Popp et al. 2012,
        Eqs. 4.11-4.12.
    Dn, Mn
        Per spatial component, the gap matrices: the weighted gap of slave node ``j`` is
        ``g_j = sum_l Mn[j,l] . x_l - sum_k Dn[j,k] . x_k``, so that ``Dn[j,k] = int Phi_j N_k n``
        with the interpolated normal at the Gauss point in 3D (Popp et al. 2010, Eq. 41) and
        ``Dn[j,k] = D[j,k] n_j`` with the nodal normal in 2D (Popp et al. 2009, Eq. 50).
    kappa
        ``(nSlave,)`` the nodal scaling factor of Popp et al. 2013, Eq. 36: one where every
        adjacent slave element is integrated entirely, the integrated fraction otherwise.
    projectionFailures, firstProjectionFailure
        Gauss points whose back-mapping did not converge, and where the first one was.
    nonConvex, slivers
        Element numbers of non-convex sub-segments and of slave elements whose integrated part
        is a sliver (weighted with the standard basis, see :func:`_assembleSlaveElement`).
    reattributedGaussPoints, droppedGaussPoints
        3D Gauss points that lie in another facet than the one whose sub-segment produced them, and
        those that lie in no facet at all (see :func:`_locate`).
    outOfReachGaussPoints
        3D Gauss points dropped because their points on the two surfaces lie farther apart than the reach
        of the search (see :func:`_segment3D`).
    segments
        The integration segments, one :class:`MortarSegment` per clip polygon (3D) or per facet pair
        (2D); None unless :func:`computeMortarCoupling` was asked to record them.
    integrationCells, gaussPoints
        The triangles each clip polygon is integrated on (3D, :class:`MortarIntegrationCell`) and the
        Gauss points of the coupling (:class:`MortarGaussPoint`); None unless
        :func:`computeMortarCoupling` was asked to record the integration.
    """

    D: csr_matrix
    M: csr_matrix
    Dn: list
    Mn: list
    kappa: np.ndarray
    projectionFailures: int = 0
    firstProjectionFailure: tuple | None = None
    nonConvex: list = field(default_factory=list)
    slivers: list = field(default_factory=list)
    reattributedGaussPoints: int = 0
    droppedGaussPoints: int = 0
    outOfReachGaussPoints: int = 0
    segments: list | None = None
    integrationCells: list | None = None
    gaussPoints: list | None = None


@dataclass
class MortarSegment:
    """One integration segment, for visualisation: in 3D a clip polygon of a slave and a master
    (sub-)segment in the auxiliary plane, in 2D the overlap of a slave and a master element.

    Attributes
    ----------
    slave, master
        The element numbers of the slave and the master facet.
    xi
        ``(nVertices, dim - 1)`` the natural coordinates of the vertices on the slave facet; in 3D
        the clip polygon's vertices mapped back along ``n0`` (Popp et al. 2010, Eq. A12), in 2D points
        along ``[a1, b1]``.
    x
        ``(nVertices, dim)`` the vertices on the slave surface, ``x(xi)``.
    size
        The area of the clip polygon in the auxiliary plane (3D), or the length of the segment on the
        slave element (2D).
    """

    slave: int
    master: int
    xi: np.ndarray
    x: np.ndarray
    size: float


@dataclass
class MortarIntegrationCell:
    """One triangle of the fan triangulation of a clip polygon (3D), for visualisation.

    Attributes
    ----------
    segment
        The index of its clip polygon in :attr:`MortarCoupling.segments`.
    slave, master
        The element numbers of the slave and the master facet of the clip polygon.
    xi, x
        ``(3, 2)`` and ``(3, 3)`` its vertices on the slave facet, as for :class:`MortarSegment`.
    area
        Its area in the auxiliary plane.
    """

    segment: int
    slave: int
    master: int
    xi: np.ndarray
    x: np.ndarray
    area: float


@dataclass
class MortarGaussPoint:
    """One Gauss point of the coupling, for visualisation.

    Attributes
    ----------
    segment, cell
        The index of the segment (clip polygon in 3D, facet pair in 2D) that produced it, and in 3D of
        its triangle in :attr:`MortarCoupling.integrationCells` (-1 in 2D).
    slave, master
        The element numbers of the slave and the master facet the point is attributed to; in 3D they
        differ from those of its segment where :func:`_locate` attributed it to a neighbour.
    xi
        Its natural coordinates on the slave facet.
    x
        The point on the slave surface.
    weight
        Its integration weight, the area (3D) or length (2D) it stands for, without the thickness of a
        plane element.
    gap
        The normal gap there, ``n . (x_master - x_slave)`` with the interpolated normal: positive open.
    normal
        That normal.
    """

    segment: int
    cell: int
    slave: int
    master: int
    xi: np.ndarray
    x: np.ndarray
    weight: float
    gap: float
    normal: np.ndarray


def _subCellElement(nNodes: int, elementClass):
    """A linear contact element to evaluate a sub-segment with: a line, triangle or quadrilateral."""
    elType = {2: "CONLINE2", 3: "CONTRI3", 4: "CONQUAD4"}[nNodes]
    return elementClass(elType, 0)


def _subCellCentre(nNodes: int) -> np.ndarray:
    return {2: np.array([0.0]), 3: np.array([1.0 / 3.0, 1.0 / 3.0]), 4: np.array([0.0, 0.0])}[nNodes]


def _referenceIntegrals(el, nonNegative: bool = False) -> np.ndarray:
    """``alpha_{e,j} = int_ref N~_j dxi`` of the (transformed) shape functions over the reference
    element: the normalisation of the nodal scaling factor, Popp et al. 2013, Eq. 36, where it is
    written ``int_e N_j / J_e de`` -- 1 for quad4 and 1/6 for tri3 (their p. 73). ``nonNegative`` as for
    :meth:`~edelweissfe.elements.contactelement.element.ContactElement.getBasisTransformation`."""
    T = el.getBasisTransformation(nonNegative)
    points, weights = el.getQuadraturePoints()
    return sum(w * (T @ el.getShapeFunctions(xi)) for xi, w in zip(points, weights))


class _Records:
    """The Gauss point records of one slave element, collected column by column."""

    def __init__(self):
        self.N_s, self.master, self.N_m, self.dG, self.normal, self.Je = [], [], [], [], [], []

    def __len__(self):
        return len(self.dG)


def computeMortarCoupling(
    nonMortarFacets: list,
    mortarFacets: list,
    coordinates: dict,
    slaveIndex: dict,
    masterIndex: dict,
    normals: np.ndarray,
    dim: int,
    elementClass,
    searchMargin: float = 0.0,
    thickness: dict | None = None,
    recordSegments: bool = False,
    recordIntegration: bool = False,
    testFunctions: str = "dual",
) -> MortarCoupling:
    """Segment the two surfaces against each other and integrate the coupling.

    Parameters
    ----------
    nonMortarFacets, mortarFacets
        The contact elements of the two surfaces.
    coordinates
        Node -> current coordinates.
    slaveIndex, masterIndex
        Node -> row / column index of D and M.
    normals
        ``(nSlave, dim)`` the nodal normals, Popp et al. 2010, Eq. 37.
    dim
        2 or 3.
    elementClass
        The contact element class, to evaluate linear sub-segments with.
    searchMargin
        A length by which every broadphase box is widened in addition to its own size, for the motion
        until the next segmentation.
    thickness
        Non-mortar element -> the section of the solid it lies on, in 2D (``AXISYMMETRIC`` in an axisymmetric
        model, else the thickness of :func:`~edelweissfe.utils.facetcontactgeometry.surfaceThicknesses`): the integrals of D, M and the
        gap matrices over the element are taken over its area, as the solid elements integrate over
        theirs -- its length times the out-of-plane thickness of a plane solid, or its ring area
        ``int 2 pi R ds`` on an axisymmetric one (``AXISYMMETRIC``, ``R = x_1`` of the reference
        coordinates). The nodal scaling factor kappa is a ratio of integrals over the same element and
        takes the lengths; so does the dual basis for a constant thickness, while on an axisymmetric
        element it is made biorthogonal with respect to ``2 pi R ds``, so that D stays diagonal.
        Elements not in it, and every element when it is None, have thickness one.
    recordSegments
        Whether to keep the integration segments as :attr:`MortarCoupling.segments`, for output;
        they take no part in the coupling.
    recordIntegration
        Whether to keep, in addition, the integration triangles and the Gauss points
        (:attr:`MortarCoupling.integrationCells`, :attr:`MortarCoupling.gaussPoints`); implies
        ``recordSegments``.
    testFunctions
        The functions the rows of D, M and of the gap matrices are weighted with: ``"dual"``, the dual basis
        (D diagonal; for the Lagrange multipliers, which it lets condense), or ``"standard"``, the
        (transformed) displacement basis of the slave element, ``N~ = T_e N`` (see
        :func:`_assembleSlaveElement`).
    """
    nSlave, nMaster = len(slaveIndex), len(masterIndex)
    result = MortarCoupling(
        None,
        None,
        [],
        [],
        np.zeros(nSlave),
        segments=[] if recordSegments or recordIntegration else None,
        integrationCells=[] if recordIntegration else None,
        gaussPoints=[] if recordIntegration else None,
    )

    # Broad phase: a bounding volume hierarchy over the mortar facets (Ericson 2005).
    facetsWithBounds = []
    for mEl in mortarFacets:
        mCoords = np.array([coordinates[n] for n in mEl.nodes])
        facetsWithBounds.append((mEl, mCoords.mean(axis=0), *_searchBox(mCoords, searchMargin)))
    bvh = buildBoundingVolumeHierarchy(facetsWithBounds)

    # Adjacent slave elements per slave node, the n_j^e of Popp et al. 2013, Eq. 36.
    adjacent = np.zeros(nSlave)
    for sEl in nonMortarFacets:
        for nd in sEl.nodes:
            adjacent[slaveIndex[nd]] += 1.0
    kappaSum = np.zeros(nSlave)

    blocks = {"D": ([], [], []), "M": ([], [], []), "Dn": [([], [], []) for _ in range(dim)]}
    blocks["Mn"] = [([], [], []) for _ in range(dim)]

    owners = _Owners(nonMortarFacets, coordinates, slaveIndex, normals, dim)

    def candidatesOf(sEl):
        candidates = []
        queryBoundingVolumeHierarchy(
            bvh, *_searchBox(np.array([coordinates[nd] for nd in sEl.nodes]), searchMargin), candidates
        )
        return candidates

    if dim == 3 and result.segments is None and getNumberOfWorkerThreads() > 1 and len(nonMortarFacets) > 1:
        # The slave elements are segmented independently, chunk by chunk on the thread pool. Every chunk
        # collects its Gauss point records and counters on its own (_ChunkSink); they are merged in the order of
        # the chunks, so every record list and every counter is the one of the serial loop, bitwise. The
        # contexts are created beforehand, so that the workers only read the shared owners.
        for sEl in nonMortarFacets:
            owners.context(sEl)

        def segmentChunk(chunk):
            sink = _ChunkSink()
            for sEl in chunk:
                candidates = candidatesOf(sEl)
                if candidates:
                    _segment3D(
                        owners.context(sEl),
                        candidates,
                        owners,
                        coordinates,
                        elementClass,
                        sink,
                        sink.records,
                        searchMargin,
                    )
            return sink

        for sink in mapChunksInParallel(nonMortarFacets, segmentChunk):
            sink.mergeInto(owners, result)
    else:
        for sEl in nonMortarFacets:
            candidates = candidatesOf(sEl)
            if not candidates:
                continue
            if dim == 3:
                _segment3D(
                    owners.context(sEl), candidates, owners, coordinates, elementClass, result, None, searchMargin
                )
            else:
                _segment2D(owners.context(sEl), candidates, coordinates, owners.records(sEl), result)

    # A Gauss point may belong to another slave element than the one that produced it, so the
    # elements are assembled once the whole surface is segmented.
    for sEl in nonMortarFacets:
        records = owners.recordsIfAny(sEl)
        if records is None or not len(records):
            continue
        t = 1.0 if thickness is None else thickness.get(sEl, 1.0)
        _assembleSlaveElement(owners.context(sEl), records, masterIndex, blocks, kappaSum, result, t, testFunctions)

    def toCsr(triple, shape):
        rows, cols, vals = triple
        if not vals:
            return csr_matrix(shape)
        return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=shape).tocsr()

    # The gap matrices are assembled from the same blocks as D and M, so all share one pattern.
    result.D = toCsr(blocks["D"], (nSlave, nSlave))
    result.M = toCsr(blocks["M"], (nSlave, nMaster))
    result.Dn = [toCsr(b, (nSlave, nSlave)) for b in blocks["Dn"]]
    result.Mn = [toCsr(b, (nSlave, nMaster)) for b in blocks["Mn"]]
    covered = adjacent > 0
    result.kappa[covered] = kappaSum[covered] / adjacent[covered]
    return result


class _Owners:
    """Per slave element its context and its Gauss point records, created on first use, and the slave
    elements sharing a node with it -- where a Gauss point is looked for that its own element does not
    contain (see :func:`_locate`)."""

    def __init__(self, nonMortarFacets, coordinates, slaveIndex, normals, dim):
        self.arguments = (coordinates, slaveIndex, normals, dim)
        self._contexts, self._records = {}, {}
        byNode = {}
        for f in nonMortarFacets:
            for nd in f.nodes:
                byNode.setdefault(nd, []).append(f)
        self.neighbours = {
            f.elNumber: list({g.elNumber: g for nd in f.nodes for g in byNode[nd] if g is not f}.values())
            for f in nonMortarFacets
        }

    def context(self, el):
        if el.elNumber not in self._contexts:
            self._contexts[el.elNumber] = _SlaveContext(el, *self.arguments)
        return self._contexts[el.elNumber]

    def records(self, el):
        return self._records.setdefault(el.elNumber, _Records())

    def recordsIfAny(self, el):
        return self._records.get(el.elNumber)


class _ChunkSink:
    """What the segmentation of a chunk of slave elements produces, collected apart from the other chunks:
    the Gauss point records per slave element they are attributed to, and the counters of
    :class:`MortarCoupling`. Stands in for the result in :func:`_segment3D`; it records no segments."""

    segments = None
    integrationCells = None
    gaussPoints = None

    def __init__(self):
        self.nonConvex = []
        self.projectionFailures = 0
        self.firstProjectionFailure = None
        self.reattributedGaussPoints = 0
        self.droppedGaussPoints = 0
        self.outOfReachGaussPoints = 0
        self._records = {}

    def records(self, el):
        if el.elNumber not in self._records:
            self._records[el.elNumber] = (el, _Records())
        return self._records[el.elNumber][1]

    def mergeInto(self, owners, result):
        """Append the records and counters to those of the chunks before, as the serial loop would have."""
        for el, local in self._records.values():
            records = owners.records(el)
            for name in ("N_s", "master", "N_m", "dG", "normal", "Je"):
                getattr(records, name).extend(getattr(local, name))
        result.nonConvex.extend(self.nonConvex)
        result.projectionFailures += self.projectionFailures
        result.firstProjectionFailure = result.firstProjectionFailure or self.firstProjectionFailure
        result.reattributedGaussPoints += self.reattributedGaussPoints
        result.droppedGaussPoints += self.droppedGaussPoints
        result.outOfReachGaussPoints += self.outOfReachGaussPoints


class _SlaveContext:
    """What every Gauss point of one slave element needs: its nodes, coordinates and normals."""

    def __init__(self, sEl, coordinates, slaveIndex, normals, dim):
        self.el = sEl
        self.dim = dim
        self.coords = np.array([coordinates[nd] for nd in sEl.nodes])
        self.slaveRows = np.array([slaveIndex[nd] for nd in sEl.nodes])
        self.normals = normals[self.slaveRows]


class _AuxiliaryPlane:
    """The auxiliary plane of one slave sub-segment, ``x0``, ``n0`` and the tangent basis, with the
    plane coordinates of further facets computed on demand: a Gauss point that the facet whose
    sub-segment produced it does not contain is looked up in its neighbours (see :func:`_locate`)."""

    def __init__(self, x0, n0, t1, t2, coordinates):
        self.x0, self.n0, self.t1, self.t2 = x0, n0, t1, t2
        self.coordinates = coordinates
        self.cache = {}

    def of(self, el):
        if el.elNumber not in self.cache:
            coords = np.array([self.coordinates[nd] for nd in el.nodes])
            self.cache[el.elNumber] = toPlaneCoordinates(coords, self.x0, self.t1, self.t2)
        return self.cache[el.elNumber]


def _locate(el, q, x, alternatives, plane):
    """The facet that contains the plane point ``x`` and its natural coordinate there.

    The point is first mapped back by the inverse of the facet's own isoparametric map in the plane
    -- for a linear facet the inverse of Popp et al. 2010, Eq. A12; for a quadratic one the map of
    the whole projected facet rather than the affine sub-segment map of their Eq. 42. Where a
    quadratic facet has an edge that is curved in the surface, the straight sub-segments clip the
    region between chord and edge to the wrong facet; mapped back into that facet, the point lands
    outside its reference domain and its shape functions are extrapolated. Such a point is then
    attributed to the facet among ``alternatives`` that contains it. This attribution is this
    implementation's step, not from a source; Popp et al. 2010, Section 4.2, name the
    approximation it removes, and :class:`TestCurvedEdgeAttribution` measures it.

    Returns ``(facet, natural coordinate, converged)``; ``(None, None, True)`` if the point provably
    lies in no facet, which happens only beyond the curved boundary of a surface. A back-mapping that
    does not converge proves nothing: such a point stays with ``el`` and is reported.
    """
    xi, ok = mapPlaneToNatural(el, q, x)
    if ok and isInsideReferenceElement(el, xi):
        return el, xi, True
    for other in alternatives:
        if other is el:
            continue
        xiOther, okOther = mapPlaneToNatural(other, plane.of(other), x)
        if okOther and isInsideReferenceElement(other, xiOther):
            return other, xiOther, True
    if not ok:
        return el, xi, False
    return None, None, True


def _segment3D(context, candidates, owners, coordinates, elementClass, result, recordsOf=None, searchMargin=0.0):
    """The 3D segmentation of one slave element, Popp et al. 2010, Section 4.1 and Algorithm 1, on the
    linear sub-segments of Section 4.2, with every Gauss point attributed to the slave and master
    facets that contain it (see :func:`_locate`). The Gauss point records go to ``recordsOf(el)``,
    by default those of ``owners``.

    A Gauss point whose points on the two facets lie farther apart than the reach of the search is dropped:
    the sum of the margins by which the broad phase widens the boxes of the two facets (see
    :func:`_searchBox`), 0.15 of the size of each plus the motion ``searchMargin`` of each. The clipping runs
    in the auxiliary plane, where the distance along ``n0`` is lost; a mortar facet that the plane meets at a
    grazing angle -- across an edge of the non-mortar surface, a side face against a face of the other body
    -- projects onto a sliver, and its points lie far from the slave facet along ``n0``. Coupled, they would
    give the nodes of that facet a weight from the sliver and a gap that is no distance between the surfaces.
    A pair of facets this far apart is also what the broad phase leaves out, so that the coupling does not
    depend on whether the search happened to return the facet."""
    recordsOf = owners.records if recordsOf is None else recordsOf
    sEl = context.el
    neighbours = owners.neighbours[sEl.elNumber]
    slaveMargin = SEARCH_MARGIN_FACTOR * float(np.max(np.ptp(context.coords, axis=0))) + searchMargin
    for sSub in getSubCells(sEl):
        subEl = _subCellElement(len(sSub), elementClass)
        N0 = subEl.getShapeFunctions(_subCellCentre(len(sSub)))
        # Auxiliary plane: centre x0 and interpolated nodal normal n0 there (Popp et al. 2010, Algorithm 1).
        x0 = N0 @ context.coords[sSub]
        n0raw = N0 @ context.normals[sSub]
        if np.linalg.norm(n0raw) < 1e-14:
            continue
        n0 = n0raw / np.linalg.norm(n0raw)
        t1, t2 = tangentBasis(n0)
        plane = _AuxiliaryPlane(x0, n0, t1, t2, coordinates)
        qSFull = plane.of(sEl)
        qS = qSFull[sSub]
        # Integration cells below this (twice the) area, relative to the sub-cell, carry no weight.
        size = extent(qS)
        minimumArea = 1e-14 * (size * size)
        if not isConvexPolygon(qS):
            result.nonConvex.append(("non-mortar", sEl.elNumber))

        for mEl in candidates:
            qMFull = plane.of(mEl)
            mCoords = np.array([coordinates[nd] for nd in mEl.nodes])
            reach = slaveMargin + SEARCH_MARGIN_FACTOR * float(np.max(np.ptp(mCoords, axis=0))) + searchMargin
            for mSub in getSubCells(mEl):
                qM = qMFull[mSub]
                if not isConvexPolygon(qM):
                    result.nonConvex.append(("mortar", mEl.elNumber))
                polygon = sutherlandHodgmanClip(qM, qS)
                if len(polygon) < 3:
                    continue
                segment = None
                if result.segments is not None:
                    segment = _recordSegment3D(context, qSFull, plane, mEl, polygon, minimumArea, result.segments)

                for tri in triangulatePolygon(polygon):
                    v0, v1, v2 = tri
                    area = abs((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (v1[1] - v0[1]))
                    if area < minimumArea:
                        continue
                    cell = None
                    if result.integrationCells is not None and segment is not None:
                        cell = len(result.integrationCells)
                        xi, x = zip(*(_onSlave(context, qSFull, plane, v) for v in (v0, v1, v2)))
                        result.integrationCells.append(
                            MortarIntegrationCell(
                                segment, sEl.elNumber, mEl.elNumber, np.array(xi), np.array(x), 0.5 * area
                            )
                        )
                    # The points of the cell, grouped by the pair of facets they are attributed to.
                    groups = {}
                    for g, (L1, L2) in enumerate(triangleGaussPoints):
                        xGp = (1.0 - L1 - L2) * v0 + L1 * v1 + L2 * v2
                        # Back onto both surfaces along n0, Eq. A12.
                        ownS, xiS, okS = _locate(sEl, qSFull, xGp, neighbours, plane)
                        ownM, xiM, okM = _locate(mEl, qMFull, xGp, candidates, plane)
                        if ownS is None or ownM is None:
                            result.droppedGaussPoints += 1
                            continue
                        xOnSlave = ownS.getShapeFunctions(xiS) @ np.array([coordinates[nd] for nd in ownS.nodes])
                        xOnMaster = ownM.getShapeFunctions(xiM) @ np.array([coordinates[nd] for nd in ownM.nodes])
                        if np.linalg.norm(xOnMaster - xOnSlave) > reach:
                            result.outOfReachGaussPoints += 1
                            continue
                        if ownS is not sEl or ownM is not mEl:
                            result.reattributedGaussPoints += 1
                        for ok, side, el in ((okS, "slave", ownS), (okM, "master", ownM)):
                            if not ok:
                                result.projectionFailures += 1
                                result.firstProjectionFailure = result.firstProjectionFailure or (
                                    side,
                                    el.elNumber,
                                    el.elType,
                                )
                        key = (ownS.elNumber, ownM.elNumber)
                        groups.setdefault(key, (ownS, ownM, []))[2].append((g, xiS, xiM))
                        if cell is not None:
                            owner = owners.context(ownS)
                            NS = ownS.getShapeFunctions(xiS)
                            xM = ownM.getShapeFunctions(xiM) @ np.array([coordinates[nd] for nd in ownM.nodes])
                            result.gaussPoints.append(
                                _gaussPoint(
                                    segment,
                                    cell,
                                    ownS,
                                    ownM,
                                    xiS,
                                    NS @ owner.coords,
                                    xM,
                                    NS @ owner.normals,
                                    area * triangleGaussWeights[g],
                                )
                            )

                    for ownS, ownM, points in groups.values():
                        owner = owners.context(ownS)
                        records = recordsOf(ownS)
                        weights = triangleGaussWeights[[p[0] for p in points]]
                        N_s = np.array([ownS.getShapeFunctions(p[1]) for p in points])
                        dNdxiS = np.array([ownS.getShapeFunctionDerivatives(p[1]) for p in points])
                        normalRaw = N_s @ owner.normals
                        records.N_s.extend(N_s)
                        records.master.extend([ownM] * len(points))
                        records.N_m.extend(ownM.getShapeFunctions(p[2]) for p in points)
                        records.dG.extend(area * weights)
                        records.normal.extend(normalRaw / np.linalg.norm(normalRaw, axis=1)[:, None])
                        # The element Jacobian |x,xi x x,eta| (cf. ContactElement.getJacobianAndAreaWeight).
                        tangents = np.einsum("gak,ki->gai", dNdxiS, owner.coords)
                        records.Je.extend(np.linalg.norm(np.cross(tangents[:, 0], tangents[:, 1]), axis=1))


def _polygonArea(polygon) -> float:
    """The area of a plane polygon (shoelace formula)."""
    p = np.asarray(polygon)
    return 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))


def _onSlave(context, qSFull, plane, vertex):
    """A point of the auxiliary plane mapped back onto the slave facet along ``n0``, as the Gauss points
    are (Popp et al. 2010, Eq. A12): its natural coordinates and position. A point whose back-mapping
    does not converge stays in the auxiliary plane."""
    xi, ok = mapPlaneToNatural(context.el, qSFull, vertex)
    if ok:
        return xi, context.el.getShapeFunctions(xi) @ context.coords
    return xi, plane.x0 + vertex[0] * plane.t1 + vertex[1] * plane.t2


def _gaussPoint(segment, cell, sEl, mEl, xi, xS, xM, normalRaw, weight) -> "MortarGaussPoint":
    normal = normalRaw / np.linalg.norm(normalRaw)
    return MortarGaussPoint(
        segment, cell, sEl.elNumber, mEl.elNumber, np.asarray(xi), xS, float(weight), float(normal @ (xM - xS)), normal
    )


def _recordSegment3D(context, qSFull, plane, mEl, polygon, minimumArea, segments) -> int | None:
    """Keep the clip polygon of a slave and a master (sub-)segment, its vertices mapped back onto the
    slave facet (see :func:`_onSlave`); its index in ``segments``, or None if it is too small to be
    integrated."""
    size = _polygonArea(polygon)
    if 2.0 * size < minimumArea:
        return None
    xi, x = zip(*(_onSlave(context, qSFull, plane, vertex) for vertex in polygon))
    segments.append(MortarSegment(context.el.elNumber, mEl.elNumber, np.array(xi), np.array(x), size))
    return len(segments) - 1


def _recordSegment2D(context, mEl, a1, b1, segments, nPoints=5):
    """Keep the overlap ``[a1, b1]`` of a slave and a master element, as ``nPoints`` points on the
    slave element (enough to follow a quadratic one), with its length."""
    sEl = context.el
    xi = np.linspace(a1, b1, nPoints if len(sEl.nodes) > 2 else 2)[:, None]
    x = np.array([sEl.getShapeFunctions(p) @ context.coords for p in xi])
    length = sum(
        w * sEl.getJacobianAndAreaWeight(np.array([0.5 * (1.0 - gp) * a1 + 0.5 * (1.0 + gp) * b1]), context.coords)
        for gp, w in zip(lineGaussPoints[:, 0], lineGaussWeights)
    )
    segments.append(MortarSegment(sEl.elNumber, mEl.elNumber, xi, x, float(0.5 * (b1 - a1) * length)))


def _projectAlongNormal2D(el, coords, point, direction, xi0=0.0, iterations=20, tol=1e-12):
    """Natural coordinate ``xi`` of a line element where ``x(xi) - point`` is parallel to ``direction``:
    Popp et al. 2009, Eq. 44, solved by the local Newton iteration they name. The flag is True on
    convergence, None where the line is parallel to ``direction`` and so has no solution, and False
    where the iteration did not converge."""
    xi = xi0
    for _ in range(iterations):
        local = np.array([xi])
        r = el.getShapeFunctions(local) @ coords - point
        t = el.getShapeFunctionDerivatives(local)[0] @ coords
        f = r[0] * direction[1] - r[1] * direction[0]
        df = t[0] * direction[1] - t[1] * direction[0]
        if df == 0.0:
            return xi, None
        step = f / df
        xi -= step
        if abs(step) < tol:
            return xi, True
    return xi, False


def _projectOntoSlave2D(el, coords, nodalNormals, point, xi0=0.0, iterations=20, tol=1e-12):
    """Natural coordinate ``xi`` of the slave element where ``x(xi) - point`` is parallel to the
    interpolated normal ``n(xi) = sum_j N_j n_j``: Popp et al. 2009, Eq. 45. The flag as in
    :func:`_projectAlongNormal2D`."""
    xi = xi0
    for _ in range(iterations):
        local = np.array([xi])
        N = el.getShapeFunctions(local)
        dN = el.getShapeFunctionDerivatives(local)[0]
        r = N @ coords - point
        n = N @ nodalNormals
        t, dn = dN @ coords, dN @ nodalNormals
        f = r[0] * n[1] - r[1] * n[0]
        df = (t[0] * n[1] - t[1] * n[0]) + (r[0] * dn[1] - r[1] * dn[0])
        if df == 0.0:
            return xi, None
        step = f / df
        xi -= step
        if abs(step) < tol:
            return xi, True
    return xi, False


def _segment2D(context, candidates, coordinates, records, result):
    """The 2D segmentation of one slave element along the continuous normal field, Popp et al. 2009,
    Section 4, Eqs. 44-48."""
    sEl = context.el
    sEnds = [0, 1]  # end nodes; of a quadratic element only these are projected (Popp et al. 2009)
    for mEl in candidates:
        mCoords = np.array([coordinates[nd] for nd in mEl.nodes])
        # Slave end nodes onto the master element along their nodal normals, Eq. 44.
        onMaster = [_projectAlongNormal2D(mEl, mCoords, context.coords[k], context.normals[k]) for k in sEnds]
        # Master end nodes onto the slave element along the interpolated normal field, Eq. 45.
        onSlave = [_projectOntoSlave2D(sEl, context.coords, context.normals, mCoords[node]) for node in (0, 1)]
        flags = [ok for _, ok in onMaster + onSlave]
        if any(ok is None for ok in flags):
            # A projection without solution (an element parallel to the projection direction, such as
            # the side of a block next to the interface) cannot bound a segment; no overlap there.
            continue
        if not all(flags):
            # A projection that did not converge: the pair is skipped, and counted as in 3D, so that
            # the constraint's warning reports it.
            result.projectionFailures += 1
            if result.firstProjectionFailure is None:
                result.firstProjectionFailure = ("slave", sEl.elNumber, sEl.elType)
            continue
        # The segment on the slave element: the overlap of [-1, 1] with the projected master element.
        # Each end is either a slave node (xi1 = -1 or 1, its master coordinate from Eq. 44) or a
        # projected master node (its slave coordinate from Eq. 45, the master coordinate -1 or 1).
        # Which of the two bounds an end is decided by one comparison, that of the projected master
        # node against the slave end, rather than by testing each candidate against [-1, 1] on its own
        # side: where a slave and a master node coincide, both projections land on +-1 only up to
        # round-off, and two separate exact tests could reject both and lose the segment.
        (lo1, lo2), (hi1, hi2) = sorted(((onSlave[0][0], -1.0), (onSlave[1][0], 1.0)))
        a1, a2 = (lo1, lo2) if lo1 > -1.0 else (-1.0, min(max(onMaster[0][0], -1.0), 1.0))
        b1, b2 = (hi1, hi2) if hi1 < 1.0 else (1.0, min(max(onMaster[1][0], -1.0), 1.0))
        if b1 - a1 < 1e-12:
            continue
        if result.segments is not None:
            _recordSegment2D(context, mEl, a1, b1, result.segments)

        for gp, w in zip(lineGaussPoints[:, 0], lineGaussWeights):
            # Eq. 46: both sides linear in the segment coordinate.
            xi1 = 0.5 * (1.0 - gp) * a1 + 0.5 * (1.0 + gp) * b1
            xi2 = 0.5 * (1.0 - gp) * a2 + 0.5 * (1.0 + gp) * b2
            Je = sEl.getJacobianAndAreaWeight(np.array([xi1]), context.coords)
            if result.gaussPoints is not None:
                NS = sEl.getShapeFunctions(np.array([xi1]))
                result.gaussPoints.append(
                    _gaussPoint(
                        len(result.segments) - 1,
                        -1,
                        sEl,
                        mEl,
                        [xi1],
                        NS @ context.coords,
                        mEl.getShapeFunctions(np.array([xi2])) @ mCoords,
                        NS @ context.normals,
                        w * Je * 0.5 * (b1 - a1),
                    )
                )
            records.N_s.append(sEl.getShapeFunctions(np.array([xi1])))
            records.master.append(mEl)
            records.N_m.append(mEl.getShapeFunctions(np.array([xi2])))
            # Eq. 48: J_seg = J(xi1) (b1 - a1)/2.
            records.dG.append(w * Je * 0.5 * (b1 - a1))
            records.normal.append(None)
            records.Je.append(Je)


def _assembleSlaveElement(context, records, masterIndex, blocks, kappaSum, result, thickness=1.0, testFunctions="dual"):
    """D, M, the gap matrices and the scaling contributions of one slave element from its Gauss point
    records; the integrals of D, M and the gap matrices are taken over the element's area, its
    ``thickness`` or, ``AXISYMMETRIC``, ``2 pi R`` times the length element (see
    :func:`computeMortarCoupling`).

    The rows are weighted with the test functions ``Psi``: the dual basis ``Phi`` (``testFunctions="dual"``),
    or the transformed displacement basis ``N~ = T_e N`` (``"standard"``), then taken pointwise non-negative (see
    :meth:`~edelweissfe.elements.contactelement.element.ContactElement.getBasisTransformation`).

    The dual basis is biorthogonal to ``N~`` on the integrated part of the element (Cichosz & Bischoff 2011;
    Popp, Seitz, Gee & Wall 2013, Eqs. 21-25), so that its nodal weight ``int Phi_j = int N~_j`` over that part is
    not negative. It decouples the nodal contact conditions: for a gap interpolated by ``N~``, ``g_j = int Phi_j g``
    is the nodal value times the weight. Where the system of the integrated part is singular (a sliver of the
    element, condition number above :data:`CONDITION_LIMIT`), no biorthogonal basis of that part exists; the dual
    basis of the whole element, which is not biorthogonal on the sliver, gave weights down to -0.45 of the
    largest in the anchor-channel example. Such an element takes the standard basis ``N~`` for its rows instead,
    a Petrov-Galerkin mix of the two in the sense of Popp et al. 2013 confined to the slivers.

    The weighted gap of the dual basis can still be negative where the pointwise gap ``g`` is nowhere negative:
    ``Phi_j`` is negative on part of the element, and under partial coverage the biorthogonality extrapolates a
    gap that varies within the element from the covered part to the node (Pinto Carvalho, Couto Carneiro,
    Andrade Pires & Popp 2023). ``N~`` is non-negative, so its weighted gap is not negative where the pointwise
    gap is not; it is the weighting of the mortar penalty methods of Puso & Laursen 2004 (Eq. 21 there, with the
    nodal area ``int N_j``) and Fischer & Wriggers 2005, for quadratic facets with the transformed basis. Its rows couple the conditions of
    neighbouring nodes, so that the active set can cycle where the boundary of the contact zone moves. D is then
    not diagonal; the nodal weight is its row sum ``int Psi_j``, as for the dual basis."""
    sEl = context.el
    dim = context.dim
    rows = context.slaveRows
    # the standard basis weights with N~ itself and takes its pointwise non-negative variant
    nonNegative = testFunctions == "standard"
    T = sEl.getBasisTransformation(nonNegative)
    N_s = np.array(records.N_s)
    dG = np.array(records.dG)
    N_t = N_s @ T.T

    # The area element: a constant thickness, or the ring of an axisymmetric solid, 2 pi R with R = x_1
    # of the reference coordinates as the axisymmetric Marmot elements take it.
    radii = None
    if thickness == AXISYMMETRIC:
        radii = np.array([nd.coordinates[0] for nd in sEl.nodes])
        dGt = dG * (2.0 * np.pi * (N_s @ radii))
        # The dual basis is biorthogonal with respect to the ring element, so that D stays diagonal.
        dGdual = dGt
    else:
        dGt = thickness * dG
        # A constant thickness cancels from the dual basis, which takes the lengths.
        dGdual = dG

    if testFunctions == "standard":
        Psi = N_t
    elif testFunctions == "dual":
        # Biorthogonality on the integrated part of the element, Popp et al. 2013, Eqs. 21-25.
        M_t = _contract("ra,rb,r->ab", N_t, N_t, dGdual)
        D_t = N_t.T @ dGdual
        regular = bool(np.all(np.isfinite(M_t))) and np.linalg.cond(M_t) < CONDITION_LIMIT
        if regular:
            Psi = N_s @ (D_t[:, None] * (np.linalg.inv(M_t) @ T)).T
        else:
            # a sliver: no biorthogonal basis of the integrated part; the standard basis for its rows
            result.slivers.append(sEl.elNumber)
            Psi = N_t
    else:
        raise ValueError(f"Unknown mortar test functions '{testFunctions}'; valid are 'dual' and 'standard'.")
    # The coupling integrals over the element's area; the scaling factor below is a ratio over the
    # element and takes the lengths.
    masters = {}
    for r, mEl in enumerate(records.master):
        masters.setdefault(mEl.elNumber, (mEl, []))[1].append(r)

    def addBlock(target, rowIdx, colIdx, values):
        rr, cc = np.meshgrid(rowIdx, colIdx, indexing="ij")
        target[0].append(rr.ravel())
        target[1].append(cc.ravel())
        target[2].append(values.ravel())

    DBlock = _contract("ra,rb,r->ab", Psi, N_s, dGt)
    addBlock(blocks["D"], rows, rows, DBlock)
    for mEl, idx in masters.values():
        cols = np.array([masterIndex[nd] for nd in mEl.nodes])
        N_m = np.array([records.N_m[r] for r in idx])
        MBlock = _contract("ra,rb,r->ab", Psi[idx], N_m, dGt[idx])
        addBlock(blocks["M"], rows, cols, MBlock)
        if dim == 2:
            # The nodal form of the weighted gap, Popp et al. 2009, Eq. 50: M[j,l] n_j.
            for c in range(2):
                addBlock(blocks["Mn"][c], rows, cols, MBlock * context.normals[:, c][:, None])
    if dim == 2:
        for c in range(2):
            addBlock(blocks["Dn"][c], rows, rows, DBlock * context.normals[:, c][:, None])
    if dim == 3:
        # Weighted gap at the Gauss points, Popp et al. 2010, Eq. 41, with the interpolated normal
        # of Eq. A11: g_j = sum int Psi_j n . (x2 - x1).
        normal = np.array(records.normal)
        Dn = _contract("ra,rb,rc,r->abc", Psi, N_s, normal, dGt)
        for c in range(3):
            addBlock(blocks["Dn"][c], rows, rows, Dn[:, :, c])
        for mEl, idx in masters.values():
            cols = np.array([masterIndex[nd] for nd in mEl.nodes])
            N_m = np.array([records.N_m[r] for r in idx])
            Mn = _contract("ra,rb,rc,r->abc", Psi[idx], N_m, normal[idx], dGt[idx])
            for c in range(3):
                addBlock(blocks["Mn"][c], rows, cols, Mn[:, :, c])

    # Nodal scaling, Popp et al. 2013, Eq. 37: (1/alpha) sum w N~_j J_c/J_e over the cells.
    alpha = _referenceIntegrals(sEl, nonNegative)
    Je = np.array(records.Je)
    kappaElement = (N_t.T @ (dG / Je)) / alpha
    kappaSum[rows] += kappaElement
