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
# Created on Thu Apr 27 08:35:06 2017

# @author: matthias

import numpy as np

cimport cython
cimport libcpp.cast
cimport numpy as np

from edelweissfe.numerics.systemmatrixcontributor import denseBlockLocalEntries
from edelweissfe.utils.bufferlength cimport requireLength
from edelweissfe.utils.exceptions import CutbackRequest, ModuleNotBuilt

# Point Marmot's warning channel at stdout once, on import: MarmotJournal otherwise writes into a null
# streambuf, discarding every warning.
MarmotJournal.setMSGOutputDirection(cout)


cimport edelweissfe.elements.marmotelement.element

mapLoadTypes={
        "pressure" : DistributedLoadTypes.Pressure,
        "surface torsion" : DistributedLoadTypes.SurfaceTorsion,
        "surface traction" : DistributedLoadTypes.SurfaceTraction,
        "heat flux" : DistributedLoadTypes.HeatFlux,
        "heat film" : DistributedLoadTypes.HeatFilm,
        "heat radiation" : DistributedLoadTypes.HeatRadiation,
     }

# the number of load values of the transport loads: [q], [h, T_inf], [c, T_inf, T_0]
requiredLoadSizes={
        "heat flux" : 1,
        "heat film" : 2,
        "heat radiation" : 3,
     }

mapStateTypes={
        "geostatic stress" : StateTypes.GeostaticStress,
        "initialize material": StateTypes.MarmotMaterialInitialization
     }

# the number of values Marmot reads for an initial condition: [sigmaY(y1), y1, sigmaY(y2), y2, kx, kz];
# "initialize material" reads none
requiredInitialConditionSizes={
        "geostatic stress" : 6,
     }


#: Number of nodes of the Ensight shapes, see MarmotElementWrapper.visualizationNodes.
_ENSIGHT_SHAPE_NODE_COUNTS = {"point": 1, "bar2": 2, "bar3": 3, "tria3": 3, "tria6": 6, "quad4": 4, "quad8": 8,
                              "tetra4": 4, "tetra10": 10, "hexa8": 8, "hexa20": 20}


@cython.final  # no subclassing -> cpdef with nogil possible
cdef class MarmotElementWrapper:
    # cdef classes cannot subclass. Hence we do not subclass from the BaseElement,
    # but still we follow the interface for compatiblity.

    def __init__(self, elementType, elNumber):
        """This element serves as a wrapper for MarmotElements.

        For the documentation of MarmotElements, please refer to `Marmot
        <https://github.com/MAteRialMOdelingToolbox/Marmot/>`_.

        Parameters
        ----------
        elementType
            The Marmot element which should be represented, e.g., CPE4.
        elNumber
            The number of the element."""

        self._elNumber = elNumber
        self._elType = elementType

        self._nNodes = self.marmotElement.getNNodes()
        self._nSpatialDimensions = self.marmotElement.getNSpatialDimensions()
        self._nDof = self.marmotElement.getNDofPerElement()

        cdef vector[vector[string]] fields = self.marmotElement.getNodeFields()
        self._fields = [[s.decode("utf-8") for s in n] for n in fields]

        cdef vector[int] permutationPattern = self.marmotElement.getDofIndicesPermutationPattern()
        self._dofIndicesPermutation = np.asarray(permutationPattern)

        self._ensightType = self.marmotElement.getElementShape().decode("utf-8")

        self._hasMaterial = False

    def __cinit__(self, elementType, elNumber):
        """This C-level method is responsible for actually creating the MarmotElement.

        Parameters
        ----------
        elementType
            The Marmot element which should be represented, e.g., CPE4.
        elNumber
            The number of the element."""

        # __cinit__ runs before __init__, so self._elNumber is still 0 here: pass the argument.
        self._elNumber = elNumber
        try:
            self.marmotElement = MarmotElementFactory.createElement(elementType.upper().encode("utf-8"), elNumber)
        except ValueError:
            raise ModuleNotBuilt("Marmot element {:} is not built in this environment.".format(elementType))

        # a real dynamic_cast: the capability is a further base class, at another address than the Element
        self.energyGradientProvider = libcpp.cast.dynamic_cast[MarmotEnergyGradientProviderPtr](self.marmotElement)

    @property
    def elNumber(self):
        return self._elNumber

    @property
    def hasKernels(self):
        """True: a Marmot element carries a material and a state; see BaseElement.hasKernels."""
        return True

    @property
    def nSpatialDimensions(self):
        return self._nSpatialDimensions

    @property
    def elType(self):
        return self._elType

    @property
    def nodes(self):
        return self._nodes

    @property
    def nNodes(self):
        return self._nNodes

    @property
    def nDof(self):
        return self._nDof

    @property
    def fields(self):
        return self._fields

    @property
    def dofIndicesPermutation(self):
        return self._dofIndicesPermutation

    @property
    def scalarVariables(self):
        return ()

    @property
    def connectivityChangesWithMotion(self):
        return False

    @property
    def ensightType(self):
        return self._ensightType

    @property
    def visualizationNodes(self):
        # elements coupling several geometries (e.g., a bond element: the nodes of a bar, followed by the nodes of
        # its host element) are visualized by the leading nodes of their Ensight shape only
        nShapeNodes = _ENSIGHT_SHAPE_NODE_COUNTS.get(self._ensightType, self._nNodes)
        return self._nodes[:nShapeNodes] if nShapeNodes < self._nNodes else self._nodes

    @property
    def hasMaterial(self):
        return self._hasMaterial

    def setNodes (self, nodes):
        """Assign the nodes coordinates to the underyling MarmotElement"""

        requireLength("setNodes", "nodes", len(nodes), self._nNodes)
        self._nodes = nodes
        self.nodeCoordinates = np.concatenate([node.coordinates for node in nodes])
        requireLength(
            "setNodes", "node coordinates", self.nodeCoordinates.shape[0], self._nNodes * self._nSpatialDimensions
        )
        self.marmotElement.assignNodeCoordinates(&self.nodeCoordinates[0])

    def setProperties(self, elementProperties):
        """Assign a set of properties to the underyling MarmotElement"""

        self._elementProperties = elementProperties

        self.marmotElement.assignProperty(
                ElementProperties(
                        &self._elementProperties[0],
                        self._elementProperties.shape[0]))

    def assignProperty(self, str propertyName, properties):
        """Assign a single property of the element by name."""

        cdef double[::1] _properties = np.ascontiguousarray(
                np.atleast_1d(np.asarray(properties, dtype=np.float64)))

        # The count travels with the pointer, so a too-short list from the input file is an error,
        # not an out-of-bounds read.
        self.marmotElement.assignProperty(
                propertyName.encode("UTF-8"),
                &_properties[0],
                _properties.shape[0])

    def getPropertyNames(self):
        """Get the names of all the valid properties of the element."""

        cdef vector[string] names = self.marmotElement.getPropertyNames()
        return [name.decode("utf-8") for name in names]

    @property
    def propertyNames(self):
        """Get the names of all the valid properties of the element."""
        return self.getPropertyNames()

    def initializeElement(self, ):
        """Let the underlying MarmotElement initialize itself"""
        self.marmotElement.initializeYourself()

    def setMaterial(self, materialName, materialProperties):
        """Assign a material and material properties to the underlying MarmotElement.
        Furthermore, create two sets of state vars:

            - the actual set,
            - and a temporary set for backup in nonlinear iteration schemes.
        """
        self._materialName = materialName.upper()
        self._materialProperties = materialProperties
        try:
            self.marmotElement.assignProperty(
                    MarmotMaterialSection(
                            self._materialName.encode("UTF-8"),
                            &self._materialProperties[0],
                            self._materialProperties.shape[0]))
        except ValueError:
            raise ModuleNotBuilt("Marmot material {:} is not built in this environment.".format(self._materialName))

        self.nStateVars = self.marmotElement.getNumberOfRequiredStateVars()

        self._stateVars = np.zeros(self.nStateVars)
        self._stateVarsTemp = np.zeros(self.nStateVars)

        self.marmotElement.assignStateVars(&self._stateVarsTemp[0], self.nStateVars)

        self._hasMaterial = True

    def materialProperty(self, int index) -> float:
        """The current value of one entry of the property vector of the material, as this element holds it.

        Parameters
        ----------
        index
            The index of the property in the material's property vector.

        Returns
        -------
        float
            The value of the property.
        """

        return self._materialProperties[index]

    def updateMaterialProperty(self, int index, double value):
        """Change one entry of the property vector of the material, keeping the state.

        The underlying MarmotElement creates its materials anew from the modified property vector,
        which they keep a pointer to, and is handed the very same state variable arrays again. The
        state is neither reset nor re-initialized, and the arrays stay the same objects, so
        persistent result views remain valid.

        Parameters
        ----------
        index
            The index of the property in the material's property vector.
        value
            The new value of the property.
        """

        if not self._hasMaterial:
            raise Exception("Element {:} has no material assigned!".format(self._elNumber))

        # A copy, owned by this element: the Marmot materials point into it, and the remaining
        # properties may be specific to this element (e.g., materialParameterFromField).
        if not 0 <= index < self._materialProperties.shape[0]:
            raise IndexError(
                "Element {:}: material property index {:} is out of range for {:} properties.".format(
                    self._elNumber, index, self._materialProperties.shape[0]))

        cdef double[::1] materialProperties = np.array(self._materialProperties, dtype=np.float64, copy=True)
        materialProperties[index] = value

        self.marmotElement.assignProperty(
                MarmotMaterialSection(
                        self._materialName.encode("UTF-8"),
                        &materialProperties[0],
                        materialProperties.shape[0]))

        # Only now the previous array may be released, which the replaced materials pointed into.
        self._materialProperties = materialProperties

        if self.marmotElement.getNumberOfRequiredStateVars() != self.nStateVars:
            raise ValueError(
                "Element {:}: changing a material property must not change the number of state "
                "variables.".format(self._elNumber))

        self.marmotElement.assignStateVars(&self._stateVarsTemp[0], self.nStateVars)

    cpdef void _initializeStateVarsTemp(self, ) noexcept nogil:
        self._stateVarsTemp[:] = self._stateVars

    def setInitialCondition(self,
                            stateType,
                            const double[::1] values):
        """Assign initial conditions to the underlying Marmot element.

        Parameters
        ----------
        stateType
            The initial condition, one of ``mapStateTypes``.
        values
            Its values, as many as ``requiredInitialConditionSizes`` names; any for ``"initialize material"``,
            which reads none.
        """

        if not self._hasMaterial:
            raise Exception("Element {:} has no material assigned!".format(self._elNumber))
        if stateType not in mapStateTypes:
            raise ValueError(
                "Element {:}: unknown initial condition '{:}'; valid ones are: {:}".format(
                    self._elNumber, stateType, ", ".join(mapStateTypes)))
        if stateType in requiredInitialConditionSizes:
            requireLength("setInitialCondition", "values", values.shape[0], requiredInitialConditionSizes[stateType])

        cdef const double* valuesPointer = NULL
        if values.shape[0] > 0:
            valuesPointer = &values[0]
        self._initializeStateVarsTemp()
        self.marmotElement.setInitialConditions(mapStateTypes[stateType], valuesPointer)
        self.acceptLastState()

    cpdef void computeKernels(self,
                              double[::1] Ke,
                              double[::1] Pe,
                              const double[::1] U,
                              const double[::1] dU,
                              double time,
                              double dTime) except *:
        """Evaluate residual and stiffness for given time, field, and field increment.

        Parameters
        ----------
        Ke
            The stiffness, ``nDof * nDof`` entries, written.
        Pe
            The residual, ``nDof`` entries, written.
        U
            The current solution, ``nDof`` entries.
        dU
            The solution increment, ``nDof`` entries.
        time
            The total time at the end of the increment.
        dTime
            The time increment.

        Raises
        ------
        ValueError
            If a buffer does not have the required length.
        """

        if not self._hasMaterial:
            raise Exception("Element {:} has no material assigned!".format(self._elNumber))

        requireLength("computeKernels", "Ke", Ke.shape[0], self._nDof * self._nDof)
        requireLength("computeKernels", "Pe", Pe.shape[0], self._nDof)
        requireLength("computeKernels", "U", U.shape[0], self._nDof)
        requireLength("computeKernels", "dU", dU.shape[0], self._nDof)

        try:
            with nogil:
                self._initializeStateVarsTemp()

                self.marmotElement.computeKernels(&U[0],
                                                  &dU[0],
                                                  &Pe[0],
                                                  &Ke[0],
                                                  time,
                                                  dTime)
        except (RuntimeError, ValueError) as e:
            raise CutbackRequest(str(e), 0.5)

    cpdef void computeKernelsExplicit(self,
                                      double[::1] Pe,
                                      const double[::1] U,
                                      const double[::1] dU,
                                      double time,
                                      double dTime) except *:
        """Evaluate the residual for given time, field, and field increment, without a stiffness.

        Parameters
        ----------
        Pe
            The residual, ``nDof`` entries, written.
        U
            The current solution, ``nDof`` entries.
        dU
            The solution increment, ``nDof`` entries.
        time
            The total time at the end of the increment.
        dTime
            The time increment.

        Raises
        ------
        ValueError
            If a buffer does not have the required length.
        """

        if not self._hasMaterial:
            raise Exception("Element {:} has no material assigned!".format(self._elNumber))

        requireLength("computeKernelsExplicit", "Pe", Pe.shape[0], self._nDof)
        requireLength("computeKernelsExplicit", "U", U.shape[0], self._nDof)
        requireLength("computeKernelsExplicit", "dU", dU.shape[0], self._nDof)

        try:
            with nogil:
                self._initializeStateVarsTemp()

                self.marmotElement.computeKernelsExplicit(&U[0],
                                                          &dU[0],
                                                          &Pe[0],
                                                          time,
                                                          dTime)
        except (RuntimeError, ValueError) as e:
            raise CutbackRequest(str(e), 0.5)

    def computeDistributedLoad(self,
                               str loadType,
                               double[::1] P,
                               double[::1] K,
                               int faceID,
                               const double[::1] load,
                               const double[::1] U,
                               double time,
                               double dTime):
        """Add the residual contribution of a surface load, the negative of the external load, and its tangent.

        Marmot adds the external load itself, so it integrates into a buffer of its own, which is then
        subtracted: only this load's contribution changes sign, whatever ``P`` holds already.

        Parameters
        ----------
        loadType
            The type of the load, a key of ``mapLoadTypes``.
        P
            The residual, ``nDof`` entries, augmented.
        K
            The stiffness, ``nDof * nDof`` entries, augmented.
        faceID
            The face of the element the load acts on.
        load
            The load: one entry for a pressure, ``nSpatialDimensions`` entries for a surface traction, and for the
            transport loads one (``heat flux``), two (``heat film``) or three (``heat radiation``) entries.
        U
            The current solution, ``nDof`` entries.
        time
            The total time at the end of the increment.
        dTime
            The time increment.

        Raises
        ------
        ValueError
            If a buffer does not have the required length.
        """

        requireLength("computeDistributedLoad", "P", P.shape[0], self._nDof)
        requireLength("computeDistributedLoad", "K", K.shape[0], self._nDof * self._nDof)
        requireLength("computeDistributedLoad", "U", U.shape[0], self._nDof)
        # A surface torsion is not checked: no Marmot element defines how many values it reads.
        if loadType == "pressure":
            requireLength("computeDistributedLoad", "load", load.shape[0], 1)
        elif loadType == "surface traction":
            requireLength("computeDistributedLoad", "load", load.shape[0], self._nSpatialDimensions)
        elif loadType in requiredLoadSizes:
            # Marmot reads a fixed number of values for the transport loads from an unchecked pointer
            requireLength("computeDistributedLoad", "load", load.shape[0], requiredLoadSizes[loadType])

        cdef double[::1] externalLoad = np.zeros(self._nDof)
        cdef Py_ssize_t i

        self.marmotElement.computeDistributedLoad(mapLoadTypes[loadType],
                                                  &externalLoad[0],
                                                  &K[0],
                                                  faceID,
                                                  &load[0],
                                                  &U[0],
                                                  time,
                                                  dTime)

        for i in range(P.shape[0]):
            P[i] -= externalLoad[i]

    def computeBodyForce(self,
                         double[::1] P,
                         double[::1] K,
                         const double[::1] load,
                         const double[::1] U,
                         double time,
                         double dTime):
        """Add the residual contribution of a body force, the negative of the external load, and its tangent.

        Marmot adds the external load itself, so it integrates into a buffer of its own, which is then
        subtracted: only this load's contribution changes sign, whatever ``P`` holds already.

        Parameters
        ----------
        P
            The residual, ``nDof`` entries, augmented.
        K
            The stiffness, ``nDof * nDof`` entries, augmented.
        load
            The force per unit volume, ``nSpatialDimensions`` entries, or, for an element without displacements
            (e.g., heat conduction), the volumetric source, one entry per field of a node.
        U
            The current solution, ``nDof`` entries.
        time
            The total time at the end of the increment.
        dTime
            The time increment.

        Raises
        ------
        ValueError
            If a buffer does not have the required length.
        """

        # Marmot reads a force (one value per spatial dimension) or, for elements without displacements, a volumetric
        # source (one value per field of a node) from an unchecked pointer
        cdef int requiredSize = (self._nSpatialDimensions if "displacement" in self._fields[0]
                                 else len(self._fields[0]))

        requireLength("computeBodyForce", "P", P.shape[0], self._nDof)
        requireLength("computeBodyForce", "K", K.shape[0], self._nDof * self._nDof)
        requireLength("computeBodyForce", "load", load.shape[0], requiredSize)
        requireLength("computeBodyForce", "U", U.shape[0], self._nDof)

        cdef double[::1] externalLoad = np.zeros(self._nDof)
        cdef Py_ssize_t i

        self.marmotElement.computeBodyForce(
                                    &externalLoad[0],
                                    &K[0],
                                    &load[0],
                                    &U[0],
                                    time,
                                    dTime)

        for i in range(P.shape[0]):
            P[i] -= externalLoad[i]

    def computeLumpedInertia(self, double[::1] M):
        """Compute the lumped mass matrix of the underlying MarmotElement.

        Parameters
        ----------
        M
            The diagonal of the lumped mass matrix, ``nDof`` entries, written.

        Raises
        ------
        ValueError
            If ``M`` does not have the required length.
        """

        requireLength("computeLumpedInertia", "M", M.shape[0], self._nDof)
        self.marmotElement.computeLumpedInertia(&M[0])

    def computeLumpedDamping(self, double[::1] C):
        """Compute the lumped damping of the underlying MarmotElement.

        Parameters
        ----------
        C
            The diagonal of the lumped damping matrix, ``nDof`` entries, written.

        Raises
        ------
        ValueError
            If ``C`` does not have the required length.
        """

        requireLength("computeLumpedDamping", "C", C.shape[0], self._nDof)
        self.marmotElement.computeLumpedDamping(&C[0])

    def computeConsistentInertia(self, double[::1] M):
        """Compute the consistent (full) mass matrix of the underlying MarmotElement.

        Written into ``M`` in the element's flat ``nDof * nDof`` layout -- the same layout
        ``computeKernels`` writes the stiffness into, so an entity slice of a VIJ system matrix can
        be handed over directly and the assembled mass shares the stiffness' sparsity pattern.

        Parameters
        ----------
        M
            The mass matrix, ``nDof * nDof`` entries, written.

        Raises
        ------
        ValueError
            If ``M`` does not have the required length.
        """

        requireLength("computeConsistentInertia", "M", M.shape[0], self._nDof * self._nDof)
        self.marmotElement.computeConsistentInertia(&M[0])

    def computeCriticalTimeStepForExplicitDynamics(self, double[::1] Q):
        """Compute the critical time step for explicit dynamics of the underlying MarmotElement.

        Parameters
        ----------
        Q
            The current solution, ``nDof`` entries.

        Returns
        -------
        float
            The critical time step.

        Raises
        ------
        ValueError
            If ``Q`` does not have the required length.
        """

        requireLength("computeCriticalTimeStepForExplicitDynamics", "Q", Q.shape[0], self._nDof)
        cdef double criticalTimeStep = 1e36
        self.marmotElement.computeCriticalTimeStepForExplicitDynamics(criticalTimeStep, &Q[0])
        return criticalTimeStep

    def computeInternalEnergy(self):
        """Compute the internal energy of the underlying MarmotElement"""
        cdef double internalEnergy = 0.0
        self.marmotElement.computeInternalEnergy(internalEnergy)
        return internalEnergy

    @property
    def providesEnergyGradients(self):
        """True if the underlying MarmotElement can write the gradients of its elastic energy and dissipation, see
        :meth:`assignEnergyGradientOutput`."""

        return self.energyGradientProvider != NULL

    def assignEnergyGradientOutput(self, double[::1] dElasticEnergy_dQ, double[::1] dDissipation_dQ):
        """Assign the arrays to which every computeKernels call writes the gradients of the element's elastic energy
        and dissipation wrt its dofs (in the element's dof order), for the state of that call.

        Parameters
        ----------
        dElasticEnergy_dQ
            The gradient of the elastic energy, of size nDof; None, together with dDissipation_dQ, stops the output.
        dDissipation_dQ
            The gradient of the dissipation, of size nDof.

        Raises
        ------
        NotImplementedError
            If the element cannot provide the gradients (:attr:`providesEnergyGradients` is False).
        ValueError
            If its section or its material cannot provide them.
        """

        if self.energyGradientProvider == NULL:
            raise NotImplementedError(
                f"Marmot element {self._elType} ({self._elNumber}) provides no energy gradients"
            )

        if dElasticEnergy_dQ is None and dDissipation_dQ is None:
            self.energyGradientProvider.assignEnergyGradientOutput(NULL, NULL)
            self._energyGradientOutput = None
            return

        if dElasticEnergy_dQ is None or dDissipation_dQ is None:
            raise ValueError("assign both energy gradient outputs, or none")
        requireLength("assignEnergyGradientOutput", "dElasticEnergy_dQ", dElasticEnergy_dQ.shape[0], self._nDof)
        requireLength("assignEnergyGradientOutput", "dDissipation_dQ", dDissipation_dQ.shape[0], self._nDof)

        self.energyGradientProvider.assignEnergyGradientOutput(&dElasticEnergy_dQ[0], &dDissipation_dQ[0])
        # the element writes to the arrays: keep them alive
        self._energyGradientOutput = (dElasticEnergy_dQ, dDissipation_dQ)

    def acceptLastState(self, ):
        """Accept the computed state (in nonlinear iteration schemes)."""

        self._stateVars[:] = self._stateVarsTemp

    def getStateVars(self):
        """Return a copy of the converged quadrature-point state-variable buffer."""

        return np.asarray(self._stateVars).copy()

    def setStateVars(self, double[::1] values):
        """Overwrite the converged and trial state-variable buffers in place (so the MarmotElement's
        assigned pointer to the trial buffer stays valid). Used by adaptive refinement to transfer
        history to child elements."""

        requireLength("setStateVars", "values", values.shape[0], self._stateVars.shape[0])
        self._stateVars[:] = values
        self._stateVarsTemp[:] = values

    def resetToLastValidState(self, ):
        """Reset to the last valid state."""

    def getResultArray(self, result, quadraturePoint, getPersistentView=True):
        """Get the array of a result, possibly as a persistent view which is continiously
        updated by the underlying MarmotElement."""

        if not self._hasMaterial:
            raise Exception("Element {:} has no material assigned!".format(self._elNumber))

        cdef string result_ = result.encode("UTF-8")
        return np.array(self.getStateView(result_, quadraturePoint), copy= not getPersistentView)

    cdef double[::1] getStateView(self, string result, int quadraturePoint, ):
        """Directly access the state vars of the underlying MarmotElement"""

        if not self._hasMaterial:
            raise Exception("Element {:} has no material assigned!".format(self._elNumber))

        cdef StateView res = self.marmotElement.getStateView(result, quadraturePoint)

        return <double[:res.stateSize]> (res.stateLocation)

    def getStateVarSlice(self, name):
        """Locate a named state variable within one per-quadrature-point state block.

        Returns the (offset, size) of the named variable relative to the start of a per-quadrature-
        point block, computed from the pointer the MarmotElement hands out for quadrature point 0.
        Used by adaptive refinement to route different state variables to different transfer
        strategies (copy / project / reset)."""

        if not self._hasMaterial:
            raise Exception("Element {:} has no material assigned!".format(self._elNumber))

        cdef string name_ = name.encode("UTF-8")
        cdef StateView res = self.marmotElement.getStateView(name_, 0)
        cdef Py_ssize_t offset = res.stateLocation - &self._stateVarsTemp[0]
        return int(offset), int(res.stateSize)

    def getCoordinatesAtCenter(self):
        """Compute the underlying MarmotElement centroid coordinates."""

        return np.asarray (self.marmotElement.getCoordinatesAtCenter())

    def getCoordinatesAtQuadraturePoints(self):
        """Compute the underlying MarmotElement qp coordinates."""

        return np.asarray (self.marmotElement.getCoordinatesAtQuadraturePoints())

    def getNumberOfQuadraturePoints(self):
        """Compute the underlying MarmotElement qp coordinates."""

        return self.marmotElement.getNumberOfQuadraturePoints()

    def __dealloc__(self):
        del self.marmotElement

    @property
    def couplesAllItsDofs(self) -> bool:
        """``True``: the block is the dense ``nDof x nDof`` matrix, column-major."""
        return True

    def localEntriesOfBlock(self) -> tuple[np.ndarray, np.ndarray]:
        """The entries of the dense block, see
        :func:`~edelweissfe.numerics.systemmatrixcontributor.denseBlockLocalEntries`."""
        return denseBlockLocalEntries(self.nDof)

    def shapeBlock(self, values: np.ndarray) -> np.ndarray:
        """Keep the view flat for Cython 1-D memoryview compatibility."""
        return values
