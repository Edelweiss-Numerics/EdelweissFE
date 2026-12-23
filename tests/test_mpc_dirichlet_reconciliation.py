import numpy as np

from edelweissfe.journal.journal import Journal
from edelweissfe.solvers.base.nonlinearsolverbase import NonlinearSolverBase
from edelweissfe.stepactions.dirichlet import StepAction as Dirichlet


class _DummySolver(NonlinearSolverBase):
    def __init__(self):
        self.journal = Journal()
        self.identification = "DummySolver"
        self.options = {}

    def _constrainedDofsOf(self, dirichlet):
        # one prescribed component per node: the positions of the nodes are those of the degrees of freedom
        return dirichlet.dofIndices, np.arange(len(dirichlet.dofIndices))

    def onNewNumbering(self):
        pass

    def onNewLocations(self):
        pass

    def solveIncrement(self, *args, **kwargs):
        pass

    def beginStep(self, *args, **kwargs):
        pass

    def prepareIncrement(self, *args, **kwargs):
        pass

    def attemptIncrement(self, *args, **kwargs):
        pass

    def acceptIncrement(self, *args, **kwargs):
        pass

    def endStep(self, *args, **kwargs):
        pass


class _DummyDirichlet:
    def __init__(self, name, dof_indices, delta_values, active=True):
        self.name = name
        self.active = active
        self.dofIndices = np.asarray(dof_indices, dtype=np.int64)
        self.delta = np.asarray(delta_values, dtype=np.float64)

    prescribedValues = Dirichlet.prescribedValues

    def reconcileIfSetChanged(self):
        pass


def test_inactive_dirichlet_is_prescribed_with_a_zero_increment():
    # A BC switched off at the end of an earlier step still holds its DOFs: the solver applies it with a zero
    # increment, and checkMPCDirichletConflicts checks it. Skipping it here left its tie conflicts unreconciled, and
    # the next step failed ("Dirichlet-constrained DOF(s) are slave DOFs of a multi-point constraint").
    solver = _DummySolver()
    active_bc = _DummyDirichlet("active_bc", [0, 1], [0.5, 0.5], active=True)
    inactive_bc = _DummyDirichlet("inactive_bc", [2, 3], [1.0, 1.0], active=False)

    step_actions = {"dirichlet": {"bc1": active_bc, "bc2": inactive_bc}}

    prescribed = solver._prescribedDofValues(step_actions)
    assert prescribed == {0: 0.5, 1: 0.5, 2: 0.0, 3: 0.0}


def test_tie_slave_held_by_a_bc_of_an_earlier_step_is_reconciled():
    solver = _DummySolver()
    # symmetry BC of an earlier step (inactive now) holds slave DOF 10 and its master DOF 20
    held = _DummyDirichlet("symm", [10, 20], [0.0, 0.0], active=False)
    step_actions = {"dirichlet": {"symm": held}}

    kept = solver._reconcileMPCDirichletConflicts([(10, [(20, 1.0)]), (11, [(20, 1.0)])], step_actions)
    assert [record[0] for record in kept] == [11]


def test_reconciliation_redundant_and_weight_normalization():
    solver = _DummySolver()
    # BC prescribes slave DOF 10 = 0.0 and master DOF 20 = 0.0, but NOT master DOF 30
    bc = _DummyDirichlet("bc", [10, 20], [0.0, 0.0], active=True)
    step_actions = {"dirichlet": {"bc": bc}}

    # Record 1: slave 10 = 0.5 * master 20 + 0.5 * master 30 (master 30 unprescribed, total weight 1.0)
    # Record 2: slave 11 (unprescribed slave) = master 20
    records = [
        (10, [(20, 0.5), (30, 0.5)]),
        (11, [(20, 1.0)]),
    ]

    kept = solver._reconcileMPCDirichletConflicts(records, step_actions)
    # Slave 10 is prescribed, so its constraint record should be dropped in favour of BC
    # Slave 11 is not prescribed, so kept
    assert len(kept) == 1
    assert kept[0][0] == 11


def test_slaves_yielding_to_dirichlet_are_dropped_quietly():
    solver = _DummySolver()
    messages = []
    solver.journal.message = lambda message, *args, **kwargs: messages.append(message)
    # slave 10 is prescribed, its master 30 is not: an override, unless the slave yields to the boundary condition
    bc = _DummyDirichlet("bc", [10], [0.0], active=True)
    step_actions = {"dirichlet": {"bc": bc}}
    records = [(10, [(20, 0.5), (30, 0.5)]), (11, [(20, 1.0)])]

    kept = solver._reconcileMPCDirichletConflicts(records, step_actions, slaveDofsYieldingToDirichlet={10})

    assert [record[0] for record in kept] == [11]
    assert not any("WARNING" in message for message in messages)
    assert any("yield to Dirichlet" in message for message in messages)

    messages.clear()
    solver._reconcileMPCDirichletConflicts(records, step_actions)
    assert any("WARNING" in message for message in messages)
