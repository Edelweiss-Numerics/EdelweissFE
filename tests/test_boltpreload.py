"""The preload of a bolt without a cut (``constraints/boltpreload.py``, ``stepactions/boltpreload.py``).

The bolted joint is a bolt column and a sleeve column side by side (Poisson's ratio zero), fixed at the bottom, whose
top nodes move together along the axis: its exact solution is a uniform strain, the same in both columns. Preloaded to
the stress :math:`\\sigma_p`, the sleeve carries :math:`-\\sigma_p A_b / A_c`; an external force :math:`F` on the top then
adds :math:`F E_b / (E_b A_b + E_c A_c)` to the stress of the bolt, the joint diagram.
"""

from pathlib import Path

import numpy as np
import pytest

from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.helpers.inputfilehelpers import fillFEModelFromInputFile
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.utils.inputfileparser import parseInputFile
from edelweissfe.utils.residualtangentcheck import (
    localVector,
    residualContributionAndTangent,
)

#: Young's moduli of the bolt and the sleeve, the cross section of each column, and the length of the joint.
E_BOLT, E_SLEEVE, AREA, LENGTH = 210000.0, 70000.0, 100.0, 10.0

#: The preload and the external force on the top (13 top nodes times 100).
PRELOAD, FORCE = 300.0, 1300.0

#: The axial stiffness of the bolt column, E V / L^2 (Poisson's ratio zero), and the default factor of the
#: stabilization of the preload relative to it.
AXIAL_STIFFNESS, STABILIZATION = E_BOLT * AREA * LENGTH / LENGTH**2, 1e-2


#: The bolted joint with hexa20 elements of EdelweissFE, also a regression deck.
JOINT = Path(__file__).parents[1] / "testfiles" / "edelweiss-only" / "BoltPreload" / "test.inp"


def _jointDeck(provider: str, amplitude: str = "") -> str:
    """The bolted joint, of hexa20 elements of the provider ``edelweiss`` or ``marmot``, with an amplitude of the
    preload (``, f(t)=...``) if given."""

    deck = JOINT.read_text().replace(f"stress={PRELOAD}", f"stress={PRELOAD}{amplitude}")
    if provider == "marmot":
        deck = deck.replace(", provider=edelweiss", "").replace("elProvider=edelweiss", "elProvider=marmot")
    return deck


def _run(tmp_path, deck: str):
    path = tmp_path / "joint.inp"
    path.write_text(deck)
    model, fieldOutputController = finiteElementSimulation(parseInputFile(str(path)), verbose=False, suppressPlots=True)
    histories = {
        name: np.ravel(fieldOutputController.fieldOutputs[name].getResultHistory())
        for name in ("Sbolt", "Ssleeve", "shortening", "stabilization")
    }
    times = np.ravel(fieldOutputController.fieldOutputs["Sbolt"].getTimeHistory())
    return model, histories, times


@pytest.fixture(params=[("edelweiss", "C3D20R"), ("edelweiss", "C3D20"), ("marmot", "C3D20R")], ids=str)
def providerAndElement(request):
    if request.param[0] == "marmot":
        pytest.importorskip("edelweissfe.elements.marmotelement.element")
    return request.param


def test_a_preloaded_joint_follows_the_joint_diagram(tmp_path, providerAndElement):
    """Reduced and full integration (C3D20: weights of the 3-point Gauss rule), EdelweissFE and Marmot elements."""

    provider, elType = providerAndElement
    model, histories, times = _run(tmp_path, _jointDeck(provider).replace("elType=C3D20R", f"elType={elType}"))
    endOfPreload = np.flatnonzero(np.isclose(times, 1.0))[-1]

    # the stress output of the bolt reads the target: the eigenstress is in the material state
    np.testing.assert_allclose(histories["Sbolt"][endOfPreload], PRELOAD, rtol=1e-12)
    np.testing.assert_allclose(histories["Ssleeve"][endOfPreload], -PRELOAD, rtol=1e-12)
    shortening = LENGTH * (PRELOAD / E_BOLT + PRELOAD / E_SLEEVE)
    np.testing.assert_allclose(histories["shortening"][endOfPreload], shortening, rtol=1e-12)
    np.testing.assert_allclose(model.constraints["preload"].axialForce, (PRELOAD + 9.75) * AREA, rtol=1e-12)

    # loaded, the bolt takes its share of the force, while the shortening is held
    share = FORCE / (E_BOLT * AREA + E_SLEEVE * AREA)
    np.testing.assert_allclose(histories["Sbolt"][-1], PRELOAD + E_BOLT * share, rtol=1e-12)
    np.testing.assert_allclose(histories["Ssleeve"][-1], -PRELOAD + E_SLEEVE * share, rtol=1e-12)
    np.testing.assert_allclose(histories["shortening"][endOfPreload:], shortening, rtol=1e-12)


def _assertStabilizedHalfway(histories, times, stepStart: float, target: float):
    """Halfway through a preload step, the stress lags the target by the stabilization force over the cross section,
    beta = epsilon (E V / L^2) (1 - p) times the shortening of the increment."""

    halfway = np.flatnonzero(np.isclose(times, stepStart + 0.5))[0]
    shorteningIncrement = histories["shortening"][halfway] - histories["shortening"][halfway - 1]
    force = STABILIZATION * AXIAL_STIFFNESS * 0.5 * shorteningIncrement
    assert abs(force) > 1e-3 * target * AREA, "the check is vacuous: the stabilization is negligible"
    np.testing.assert_allclose(histories["stabilization"][halfway], force, rtol=1e-12)
    np.testing.assert_allclose(histories["Sbolt"][halfway], target - force / AREA, rtol=1e-12)


def test_the_target_follows_the_amplitude(tmp_path):
    _, histories, times = _run(tmp_path, _jointDeck("edelweiss", amplitude=", f(t)='t**2'"))

    _assertStabilizedHalfway(histories, times, 0.0, 0.25 * PRELOAD)
    np.testing.assert_allclose(histories["Sbolt"][np.flatnonzero(np.isclose(times, 1.0))[-1]], PRELOAD, rtol=1e-12)


def _model(tmp_path, deck: str, domain: int = 3) -> FEModel:
    path = tmp_path / "model.inp"
    path.write_text(deck)
    model = fillFEModelFromInputFile(FEModel(domain), parseInputFile(str(path)), Journal(verbose=False))
    model.prepareYourself(Journal(verbose=False))
    return model


_CUBE = """
*material, name=LinearElastic, id=steel, provider=edelweiss
210000.0, 0.3
*material, name=VonMises, id=plastic, provider=edelweiss
210000.0, 0.3, 200.0, 1000.0, 0.0, 0.0
*modelGenerator, generator=boxGen, name=box
nX=1
nY=1
nZ=1
elProvider=edelweiss
elType={elType}
*section, name=s, material={material}, type=solid
box_all
"""


@pytest.mark.parametrize("elType", ["C3D8", "C3D20R"])
def test_an_accepted_shortening_is_added_to_the_stress_of_the_shaft(tmp_path, elType):
    """The shortening of an increment, accepted, adds its eigenstress to the converged stress of every quadrature
    point: an oblique axis in a cube held in place, uniformly."""

    model = _model(
        tmp_path,
        _CUBE.format(elType=elType, material="steel")
        + """
*constraint, type=boltPreload, name=bolt
elSet=box_all, normal='1, 2, 2'
""",
    )
    constraint = model.constraints["bolt"]
    U = localVector(constraint, lambda node, field: np.zeros(3), scalarValues=[0.003])
    residualContributionAndTangent(constraint, U, U)
    constraint.acceptLastState()

    # the stress of the eigenstrain, lambda I + 2 mu n x n per unit shortening per length, in Voigt notation
    normal = np.array([1.0, 2.0, 2.0]) / 3.0
    lame, shearModulus = 210000.0 * 0.3 / (1.3 * 0.4), 210000.0 / 2.6
    tensor = 0.003 / constraint.length * (lame * np.eye(3) + 2.0 * shearModulus * np.outer(normal, normal))
    expected = tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    element = next(iter(model.elementSets["box_all"]))
    for point in range(element.getNumberOfQuadraturePoints()):
        np.testing.assert_allclose(element.getResultArray("stress", point), expected, rtol=1e-12)
    np.testing.assert_allclose(constraint.meanAxialStress, normal @ tensor @ normal, rtol=1e-12)

    # nothing is added twice
    constraint.acceptLastState()
    np.testing.assert_allclose(element.getResultArray("stress", 0), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "material, options, message",
    [
        ("steel", "elSet=box_all, normal='0, 0, 0'", "normal '0, 0, 0' is not a finite, nonzero direction with 3"),
        ("steel", "elSet=box_all, normal='0, 1'", "normal '0, 1' is not a finite, nonzero direction"),
        ("steel", "elSet=box_all, normal='a, 1, 0'", "normal 'a, 1, 0' is not a finite, nonzero direction"),
        ("steel", "elSet=box_all, normal='inf, 1, 0'", "normal 'inf, 1, 0' is not a finite, nonzero direction"),
        ("steel", "elSet=box_all, normal='0, 1, 0', stabilization=-0.1", "is not a non-negative factor"),
    ],
)
def test_invalid_input_is_refused_at_setup(tmp_path, material, options, message):
    with pytest.raises(ValueError, match=f"Constraint 'bolt' \\(boltPreload\\).*{message}"):
        _model(
            tmp_path,
            _CUBE.format(elType="C3D8", material=material)
            + f"""
*constraint, type=boltPreload, name=bolt
{options}
""",
        )


def test_a_shaft_of_a_material_that_is_not_linear_is_refused(tmp_path):
    """The probe of the shaft, once the elements have their material, finds that the plastic material does not
    respond linearly."""

    with pytest.raises(ValueError, match="'bolt' \\(boltPreload\\): element 1 of the shaft does not respond linearly"):
        _model(
            tmp_path,
            _CUBE.format(elType="C3D8", material="plastic")
            + "*constraint, type=boltPreload, name=bolt\nelSet=box_all, normal='0, 1, 0'\n",
        )


def test_a_step_action_on_another_constraint_is_refused(tmp_path):
    deck = _jointDeck("edelweiss").replace("constraint=preload, stress", "constraint=top, stress")
    with pytest.raises(ValueError, match="'preload' \\(boltpreload\\): constraint 'top' is not a boltPreload"):
        _run(tmp_path, deck)


def test_a_plane_model_is_refused(tmp_path):
    deck = """
*material, name=LinearElastic, id=steel, provider=edelweiss
210000.0, 0.3
*modelGenerator, generator=planeRectQuad, name=gen
x0=0, y0=0, l=1.0, h=1.0, nX=1, nY=1, elType=CPE4, elProvider=edelweiss
*section, name=s, thickness=1.0, material=steel, type=plane
gen_all
*constraint, type=boltPreload, name=bolt
elSet=gen_all, normal='0, 1, 0'
"""
    with pytest.raises(ValueError, match="Constraint 'bolt' \\(boltPreload\\) needs a 3D model"):
        _model(tmp_path, deck, domain=2)


def test_an_empty_shaft_is_refused(tmp_path):
    from edelweissfe.constraints.boltpreload import BoltPreloadSchema, Constraint
    from edelweissfe.sets.elementset import ElementSet

    model = _model(tmp_path, _CUBE.format(elType="C3D8", material="steel"))
    with pytest.raises(ValueError, match="Constraint 'bolt' \\(boltPreload\\): the element set of the shaft is empty"):
        Constraint("bolt", model, ElementSet("empty", []), configuration=BoltPreloadSchema("empty", "0, 1, 0"))


def test_a_second_preload_starts_from_the_stress_at_the_start_of_its_step(tmp_path):
    deck = _jointDeck("edelweiss").replace(
        ">>nodeforces, name=pull, nSet=box_top, field=displacement, 2=100.0",
        ">>boltpreload, name=preload, constraint=preload, stress=400.0",
    )
    _, histories, times = _run(tmp_path, deck)

    _assertStabilizedHalfway(histories, times, 1.0, 350.0)
    np.testing.assert_allclose(histories["Sbolt"][-1], 400.0, rtol=1e-12)
    np.testing.assert_allclose(histories["stabilization"][-1], 0.0, atol=1e-12)


def test_an_element_of_edelweiss_locates_its_stress_and_strain(tmp_path):
    element = next(iter(_model(tmp_path, _CUBE.format(elType="C3D8", material="steel")).elementSets["box_all"]))

    assert element.getStateVarSlice("stress") == (0, 6)
    assert element.getStateVarSlice("Strain") == (6, 6)
    with pytest.raises(ValueError, match="Element 1 carries no state variable 'dissipation'"):
        element.getStateVarSlice("dissipation")


@pytest.mark.parametrize("provider", ["edelweiss", "marmot"])
def test_the_probe_of_a_stressed_shaft_leaves_its_state_and_finds_the_same_response(tmp_path, provider):
    """The probe measures differences from the stored state: a shaft that carries stress and energy gives the response
    of the stress-free shaft, the energy of the unit eigenstrain included (Marmot), and keeps its state."""

    if provider == "marmot":
        pytest.importorskip("edelweissfe.elements.marmotelement.element")
    deck = _CUBE.format(elType="C3D20R", material="steel")
    if provider == "marmot":
        deck = deck.replace(", provider=edelweiss", "").replace("elProvider=edelweiss", "elProvider=marmot")
    model = _model(tmp_path, deck + "*constraint, type=boltPreload, name=bolt\nelSet=box_all, normal='1, 2, 2'\n")
    constraint = model.constraints["bolt"]
    stressFree = (constraint._h_L.copy(), constraint._c_LL, constraint.volume, constraint._responses[0])
    assert (stressFree[3].energy is not None) == (provider == "marmot")

    element = next(iter(model.elementSets["box_all"]))
    stressed = element.getStateVars().reshape((element.getNumberOfQuadraturePoints(), -1))
    columns = [stressFree[3].stressColumns] + [[column] for column in stressFree[3].energyColumns]
    for column in columns:
        stressed[:, column] = np.random.default_rng(0).uniform(-500.0, 500.0, size=stressed[:, column].shape)
    element.setStateVars(stressed.ravel())
    before = element.getStateVars()

    constraint.initializeConstraint(model)

    np.testing.assert_array_equal(element.getStateVars(), before)
    np.testing.assert_allclose(constraint._h_L, stressFree[0], rtol=1e-10, atol=1e-10 * np.abs(stressFree[0]).max())
    np.testing.assert_allclose(constraint._c_LL, stressFree[1], rtol=1e-10)
    np.testing.assert_allclose(constraint.volume, stressFree[2], rtol=1e-10)
    np.testing.assert_allclose(constraint._responses[0].stress, stressFree[3].stress, rtol=1e-10, atol=1e-6)
    if provider == "marmot":
        np.testing.assert_allclose(constraint._responses[0].energy, stressFree[3].energy, rtol=1e-8)
    # the volume and the cross section of the unit cube, from the elements
    np.testing.assert_allclose(constraint.volume, 1.0, rtol=1e-12)
    np.testing.assert_allclose(constraint.area, 1.0 / constraint.length, rtol=1e-12)


_FRUSTUM = """
*material, name=LinearElastic, id=steel, provider=edelweiss
210000.0, 0.3
*node
1, 0.0, 0.0, 0.0
2, 0.0, 0.0, 2.0
3, 2.0, 0.0, 2.0
4, 2.0, 0.0, 0.0
5, 0.5, 1.0, 0.5
6, 0.5, 1.0, 1.5
7, 1.5, 1.0, 1.5
8, 1.5, 1.0, 0.5
*element, type=C3D8, provider=edelweiss
1, 1, 2, 3, 4, 5, 6, 7, 8
*elSet, elSet=frustum
1
*section, name=s, material=steel, type=solid
frustum
*constraint, type=boltPreload, name=bolt
elSet=frustum, normal='0, 1, 0'
"""


def test_the_elements_integrate_the_volume_of_the_shaft(tmp_path):
    """A frustum of a pyramid, bases 2 x 2 and 1 x 1 at a height of 1: its volume (4 + 1 + 2) / 3, which the 2 x 2 x 2
    Gauss rule of the element integrates exactly."""

    constraint = _model(tmp_path, _FRUSTUM).constraints["bolt"]

    np.testing.assert_allclose(constraint.volume, 7.0 / 3.0, rtol=1e-12)
    np.testing.assert_allclose(constraint.area, 7.0 / 3.0, rtol=1e-12)


def test_an_element_with_other_fields_is_refused(tmp_path):
    """A stand-in for an element with a second field, e.g. the nonlocal damage of a gradient-enhanced element."""

    from edelweissfe.constraints.boltpreload import BoltPreloadSchema, Constraint

    class _GradientEnhancedElement:
        elNumber = 7

        def __init__(self, nodes):
            self.nodes = nodes
            self.fields = [["displacement", "nonlocal damage"]] * len(nodes)

    model = _model(tmp_path, _CUBE.format(elType="C3D8", material="steel"))
    element = _GradientEnhancedElement(list(model.nodes.values())[:8])
    constraint = Constraint("bolt", model, [element], configuration=BoltPreloadSchema("shaft", "0,1,0"))
    with pytest.raises(ValueError, match="element 7 of the shaft has other fields than the displacements"):
        constraint.initializeConstraint(model)


class _PermutedElement:
    """A stand-in that presents a real element with its degrees of freedom in reversed order (``permuted``) or in the
    nodewise order without a permutation; it maps its arguments and results to the element's order."""

    def __init__(self, element, permuted: bool):
        self.element = element
        self.nodes, self.fields, self.nDof, self.elNumber = element.nodes, element.fields, element.nDof, 1
        self.dofIndicesPermutation = np.arange(element.nDof)[::-1] if permuted else None
        self._order = np.arange(element.nDof) if self.dofIndicesPermutation is None else self.dofIndicesPermutation

    def computeKernels(self, K, P, U, dU, time, dTime):
        nodewiseU, nodewiseDU, nodewiseP = np.empty(self.nDof), np.empty(self.nDof), np.zeros(self.nDof)
        nodewiseU[self._order], nodewiseDU[self._order] = U, dU
        self.element.computeKernels(np.zeros(self.nDof**2), nodewiseP, nodewiseU, nodewiseDU, time, dTime)
        P += nodewiseP[self._order]

    def acceptLastState(self):
        self.element.acceptLastState()

    def getStateVars(self):
        return self.element.getStateVars()

    def setStateVars(self, values):
        self.element.setStateVars(values)

    def getStateVarSlice(self, name):
        return self.element.getStateVarSlice(name)

    def getNumberOfQuadraturePoints(self):
        return self.element.getNumberOfQuadraturePoints()


@pytest.mark.parametrize("permuted", [True, False])
def test_the_probe_follows_the_order_of_the_dofs_of_an_element(tmp_path, permuted):
    from edelweissfe.constraints.boltpreload import BoltPreloadSchema, Constraint

    model = _model(tmp_path, _CUBE.format(elType="C3D20R", material="steel"))
    element = next(iter(model.elementSets["box_all"]))
    configuration = BoltPreloadSchema("shaft", "1, 2, 2")
    plain = Constraint("plain", model, [element], configuration=configuration)
    presented = Constraint("presented", model, [_PermutedElement(element, permuted)], configuration=configuration)

    U = localVector(plain, lambda node, field: np.sin(node.coordinates), scalarValues=[0.003])
    for constraint in (plain, presented):
        constraint.initializeConstraint(model)
        constraint.drive(lambda stepProgress: 50.0, "preload")
    P = [residualContributionAndTangent(constraint, U, U, _timeStep())[0] for constraint in (plain, presented)]

    np.testing.assert_allclose(P[1], P[0], rtol=1e-12, atol=1e-12 * np.abs(P[0]).max())
    np.testing.assert_allclose(presented.volume, plain.volume, rtol=1e-12)


def _timeStep():
    from edelweissfe.timesteppers.timestep import TimeStep

    return TimeStep(1, 0.5, 0.5, 0.5, 0.5, 0.5)


@pytest.mark.parametrize("energy", ["elastic strain energy", "total strain energy"])
def test_the_strain_energy_of_the_elements_contains_that_of_the_eigenstrain(tmp_path, energy):
    """Marmot elements carry their strain energy: with the energy of the eigenstrain added, the energy of the joint is
    that of its stresses, sigma^2 V / (2 E) per column, after the preload and loaded (without it, it would be zero after
    the preload: the bolt is shortened by the sleeve while it carries tension)."""

    pytest.importorskip("edelweissfe.elements.marmotelement.element")
    outputs = "".join(
        f">>perElement, name=W{part}, elSet={part}, result={energy}, quadraturePoint=0:8, f(x)='np.sum(x)', "
        "saveHistory=True\n"
        for part in ("bolt", "sleeve")
    )
    deck = _jointDeck("marmot").replace("\n*nSet, nSet=probe", outputs + "\n*nSet, nSet=probe")
    path = tmp_path / "joint.inp"
    path.write_text(deck)
    _, fieldOutputController = finiteElementSimulation(parseInputFile(str(path)), verbose=False, suppressPlots=True)
    outputsOf = fieldOutputController.fieldOutputs
    energies = np.ravel(outputsOf["Wbolt"].getResultHistory()) + np.ravel(outputsOf["Wsleeve"].getResultHistory())
    times = np.ravel(outputsOf["Wbolt"].getTimeHistory())

    def energyOf(boltStress, sleeveStress):
        return 0.5 * AREA * LENGTH * (boltStress**2 / E_BOLT + sleeveStress**2 / E_SLEEVE)

    share = FORCE / (E_BOLT * AREA + E_SLEEVE * AREA)
    endOfPreload = np.flatnonzero(np.isclose(times, 1.0))[-1]
    np.testing.assert_allclose(energies[endOfPreload], energyOf(PRELOAD, -PRELOAD), rtol=1e-10)
    np.testing.assert_allclose(
        energies[-1], energyOf(PRELOAD + E_BOLT * share, -PRELOAD + E_SLEEVE * share), rtol=1e-10
    )


class _TotalStrainElement(_PermutedElement):
    """A stand-in for an element of a linear material that computes its stress from the strain alone, not from the
    stored stress: it forgets the stress it is given."""

    def __init__(self, element):
        super().__init__(element, permuted=False)

    def computeKernels(self, K, P, U, dU, time, dTime):
        state = self.element.getStateVars().reshape((self.element.getNumberOfQuadraturePoints(), -1))
        state[:, 0:6] = 0.0
        self.element.setStateVars(state.ravel())
        super().computeKernels(K, P, U, dU, time, dTime)


def test_a_material_that_does_not_keep_a_stress_it_is_given_is_refused(tmp_path):
    """It responds linearly, but would forget the eigenstress committed to it."""

    from edelweissfe.constraints.boltpreload import BoltPreloadSchema, Constraint

    model = _model(tmp_path, _CUBE.format(elType="C3D8", material="steel"))
    element = next(iter(model.elementSets["box_all"]))
    constraint = Constraint(
        "bolt", model, [_TotalStrainElement(element)], configuration=BoltPreloadSchema("shaft", "0, 1, 0")
    )
    with pytest.raises(ValueError, match="element 1 of the shaft does not keep the stress it is given"):
        constraint.initializeConstraint(model)


def test_a_model_modifier_that_may_change_the_shaft_is_refused(tmp_path):
    """A modifier that claims other elements is accepted, one that claims an element of the shaft is refused."""

    class _Refinement:
        def __init__(self, elementNumbers):
            self.elementNumbers = elementNumbers

        def declaredDomain(self, model):
            return self.elementNumbers

    model = _model(
        tmp_path,
        _CUBE.format(elType="C3D8", material="steel")
        + "*constraint, type=boltPreload, name=bolt\nelSet=box_all, normal='0, 1, 0'\n",
    )
    model.modelModifiers["elsewhere"] = _Refinement({2})
    model.constraints["bolt"].initializeConstraint(model)

    model.modelModifiers["amr"] = _Refinement({1})
    with pytest.raises(ValueError, match="'bolt' \\(boltPreload\\): model modifier 'amr' may change element 1 of the"):
        model.constraints["bolt"].initializeConstraint(model)


def test_two_step_actions_driving_one_constraint_are_refused(tmp_path):
    deck = _jointDeck("edelweiss").replace(
        ">>boltpreload, name=preload, constraint=preload, stress=300.0",
        ">>boltpreload, name=preload, constraint=preload, stress=300.0\n"
        ">>boltpreload, name=again, constraint=preload, stress=200.0",
    )
    with pytest.raises(ValueError, match="'preload' \\(boltPreload\\) is driven by two step actions in one step"):
        _run(tmp_path, deck)


def test_without_stabilization_the_target_is_met_in_every_increment(tmp_path):
    _, histories, times = _run(
        tmp_path, _jointDeck("edelweiss").replace("normal='0, 2, 0'", "normal='0, 2, 0', stabilization=0")
    )

    halfway = np.flatnonzero(np.isclose(times, 0.5))[0]
    np.testing.assert_allclose(histories["Sbolt"][halfway], 0.5 * PRELOAD, rtol=1e-12)
    np.testing.assert_array_equal(histories["stabilization"], 0.0)


def test_a_resumed_run_continues_the_preload(tmp_path):
    """Resumed from a checkpoint within the preload step and from one in the loaded step, the run ends as the run
    without interruption: the shortening is a scalar variable, the eigenstress is in the restored state of the
    elements, and the target starts from the stress the step action checkpointed."""

    import h5py

    deck = _jointDeck("edelweiss")
    _, reference, _ = _run(tmp_path, deck)
    head, preload, pull = deck.split("*step, solver=theSolver")
    writer = (
        f"\n*output, type=restart, name=writer\nwriteInterval=1, baseName={tmp_path / 'ckpt'}, numberOfFilesToKeep=10\n"
    )
    truncated = "*step, solver=theSolver" + pull.replace("maxNumInc=10", "maxNumInc=1")
    _run(tmp_path, head + writer + "*step, solver=theSolver" + preload + truncated)

    def timeOf(checkpoint):
        with h5py.File(checkpoint, "r") as f:
            return float(f.attrs["time"])

    checkpoints = {timeOf(checkpoint): checkpoint for checkpoint in tmp_path.glob("ckpt_*.h5")}
    for time in (0.5, 1.5):
        _, resumed, _ = _run(tmp_path, head + f"\n*restart, readFrom={checkpoints[time]}\n" + deck[len(head) :])
        for name in ("Sbolt", "Ssleeve", "shortening"):
            np.testing.assert_allclose(resumed[name][-1], reference[name][-1], rtol=1e-12)


#: A bolt column alone, fixed at its bottom, whose head (the top nodes) has a clearance to its seat, a rigid plane
#: below it: the shaft shortens freely until the head reaches the seat. Hexa8 elements: under the penalty springs of
#: the seat, one per node, the corner nodes of a hexa20 face, whose share of a uniform pressure is negative, would lift
#: off and on again.
_CLEARANCE, _GAP = (
    """
*material, name=LinearElastic, id=steel, provider=edelweiss
210000.0, 0.0
*modelGenerator, generator=boxGen, name=box
nX=1
nY=2
nZ=1
lX=10
lY=10.0
lZ=10
elProvider=edelweiss
elType=C3D8
*section, name=boltSection, material=steel, type=solid
box_all
*constraint, type=boltPreload, name=preload
elSet=box_all, normal='0, 1, 0'{stabilization}
*constraint, type=nodeToRigidSurfacePenalty, name=seat
nSet=box_top, field=displacement, component=1, penalty=1e7, value=-0.3, direction=-1.0
*job, name=clearance, domain=3d
*solver, solver=NIST, name=theSolver
*fieldOutput
>>perElement, name=Sbolt, elSet=box_all, result=stress, quadraturePoint=0:8, f(x)='np.mean(x[:,:,1])', saveHistory=True
>>perNode, name=head, nSet=box_top, field=displacement, result=U, f(x)='np.mean(x[:,1])', saveHistory=True
>>fromExpression, name=shortening, nSet=probe, expression='model.constraints["preload"].shortening', f(x)='x[0, 0]', saveHistory=True
*nSet, nSet=probe
1
*step, solver=theSolver
maxInc=0.1, minInc=1e-6, maxNumInc=100, maxIter=15, stepLength=1
>>dirichlet, name=fix, nSet=box_bottom, field=displacement, 1=0, 2=0, 3=0
>>boltpreload, name=preload, constraint=preload, stress=300.0
""",
    0.3,
)


def _runClearance(tmp_path, stabilization: str):
    path = tmp_path / "clearance.inp"
    path.write_text(_CLEARANCE.format(stabilization=stabilization))
    _, fieldOutputController = finiteElementSimulation(parseInputFile(str(path)), verbose=False, suppressPlots=True)
    outputs = fieldOutputController.fieldOutputs
    histories = {name: np.ravel(outputs[name].getResultHistory()) for name in ("Sbolt", "head", "shortening")}
    return histories, np.ravel(outputs["Sbolt"].getTimeHistory())


def test_a_bolt_with_a_clearance_is_drawn_in_until_it_bears(tmp_path):
    """Before the head reaches its seat, the mean axial stress does not depend on the shortening, and the equation of
    the preload alone leaves the shortening undetermined: without the stabilization not even the first increment
    converges. With it, the stabilization balances the target, beta (s - s_n) = A sigma_target, so that the free shaft
    is drawn in; once it bears, the target is met at the end of the step."""

    histories, times = _runClearance(tmp_path, "")

    # the first increment, free: the shaft is stress-free, and its head moves down by the shortening
    first = np.flatnonzero(np.isclose(times, 0.1))[0]
    shortening = histories["shortening"][first]
    np.testing.assert_allclose(shortening, 0.1 * PRELOAD * LENGTH / (STABILIZATION * E_BOLT * 0.9), rtol=1e-10)
    assert shortening < _GAP
    np.testing.assert_allclose(histories["head"][first], -shortening, rtol=1e-10)
    np.testing.assert_allclose(histories["Sbolt"][first], 0.0, atol=1e-8 * PRELOAD)

    # it bears, and meets the target
    np.testing.assert_allclose(times[-1], 1.0)
    assert histories["shortening"][-1] > _GAP
    np.testing.assert_allclose(histories["Sbolt"][-1], PRELOAD, rtol=1e-10)

    _, times = _runClearance(tmp_path, ", stabilization=0")
    np.testing.assert_array_equal(times, 0.0)


def test_an_inverted_shaft_is_refused(tmp_path):
    """The frustum with its bottom face numbered clockwise, seen from the top: the element integrates a negative
    volume."""

    inverted = _FRUSTUM.replace(
        "2, 0.0, 0.0, 2.0\n3, 2.0, 0.0, 2.0\n4, 2.0, 0.0, 0.0", "2, 2.0, 0.0, 0.0\n3, 2.0, 0.0, 2.0\n4, 0.0, 0.0, 2.0"
    )
    inverted = inverted.replace(
        "6, 0.5, 1.0, 1.5\n7, 1.5, 1.0, 1.5\n8, 1.5, 1.0, 0.5", "6, 1.5, 1.0, 0.5\n7, 1.5, 1.0, 1.5\n8, 0.5, 1.0, 1.5"
    )
    with pytest.raises(
        ValueError, match="'bolt' \\(boltPreload\\): the elements of the shaft give it the volume -2.33"
    ):
        _model(tmp_path, inverted)


def test_a_shaft_without_stiffness_is_refused(tmp_path):
    with pytest.raises(
        ValueError, match="'bolt' \\(boltPreload\\): element 1 of the shaft has no stiffness along the axis"
    ):
        _model(
            tmp_path,
            _CUBE.format(elType="C3D8", material="steel").replace(
                "210000.0, 0.3\n*material, name=VonMises", "0.0, 0.3\n*material, name=VonMises"
            )
            + "*constraint, type=boltPreload, name=bolt\nelSet=box_all, normal='0, 1, 0'\n",
        )


def test_a_shaft_without_extent_along_its_axis_is_refused(tmp_path):
    """A stand-in for a degenerate shaft, whose nodes lie in a plane normal to the axis."""

    from edelweissfe.constraints.boltpreload import BoltPreloadSchema, Constraint

    class _FlatElement:
        def __init__(self, nodes):
            self.nodes = nodes

    model = _model(tmp_path, _CUBE.format(elType="C3D8", material="steel"))
    bottom = [node for node in model.nodes.values() if node.coordinates[1] == 0.0]
    with pytest.raises(ValueError, match="'bolt' \\(boltPreload\\): the shaft has no extent along its axis"):
        Constraint("bolt", model, [_FlatElement(bottom)], configuration=BoltPreloadSchema("shaft", "0, 1, 0"))
