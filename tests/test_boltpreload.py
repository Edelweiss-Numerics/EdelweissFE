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
*material, name=GCDP, id=plastic
30000.0, 0.2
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
        ("steel", "elSet=box_all, normal='0, 0, 0'", "is not a direction"),
        ("steel", "elSet=box_all, normal='0, 1'", "is not a direction"),
        ("plastic", "elSet=box_all, normal='0, 1, 0'", "is not of a linear elastic material"),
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


def test_a_shaft_outside_every_section_is_refused(tmp_path):
    deck = _CUBE.format(elType="C3D8", material="steel").replace("box_all\n", "")
    with pytest.raises(
        ValueError, match="Constraint 'bolt' \\(boltPreload\\): element 1 of the shaft is in no section"
    ):
        _model(tmp_path, deck + "*constraint, type=boltPreload, name=bolt\nelSet=box_all, normal='0, 1, 0'\n")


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


def test_a_shaft_of_other_elements_than_hexahedra_is_refused(tmp_path):
    """A stand-in tetrahedron, as EdelweissFE has no 3D elements other than hexahedra."""

    from edelweissfe.constraints.boltpreload import BoltPreloadSchema, Constraint

    class _Tetrahedron:
        elNumber, elType, ensightType = 7, "C3D10", "tetra10"

        def __init__(self, nodes):
            self.nodes = nodes

    model = _model(tmp_path, _CUBE.format(elType="C3D8", material="steel"))
    tetrahedron = _Tetrahedron(list(model.nodes.values())[:10])
    with pytest.raises(ValueError, match="element 7 \\(C3D10\\) of the shaft is not a hexahedron"):
        Constraint("bolt", model, [tetrahedron], configuration=BoltPreloadSchema("shaft", "0,1,0"))


@pytest.mark.parametrize("xi", [np.zeros((8, 3)), np.full((6, 3), 1.0 / np.sqrt(3.0))], ids=["offGrid", "notACube"])
def test_quadrature_points_of_another_rule_are_refused(xi):
    from edelweissfe.constraints.boltpreload import gaussWeightsOfHexahedron

    with pytest.raises(ValueError, match="'bolt' \\(boltPreload\\): the .* quadrature points .* tensor-product Gauss"):
        gaussWeightsOfHexahedron(xi, "bolt")
