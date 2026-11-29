import sys
import os

thisfile = os.path.abspath(__file__)
modulepath = os.path.dirname(os.path.dirname(thisfile))

sys.path.insert(0, modulepath)

import itertools

import numpy as np
import pytest
from scipy.linalg import expm
from pytest_lazyfixture import lazy_fixture as lf

import tensorcircuit as tc

from tensorcircuit.applications.dqas import set_op_pool
from tensorcircuit.applications.graphdata import get_graph
from tensorcircuit.applications import layers
from tensorcircuit.applications.layers import Hlayer, rxlayer, zzlayer
from tensorcircuit.applications.vags import evaluate_vag
from tensorcircuit.templates.ansatz import QAOA_ansatz_for_Ising
from tensorcircuit.circuit import Circuit


def test_vag(tfb):
    set_op_pool([Hlayer, rxlayer, zzlayer])
    params = np.array([0.0, 0.3, 0.5, 0.7, -0.8])
    preset = [0, 2, 1, 2, 1]
    graph = get_graph("10A")
    expene, ene, eneg, p = evaluate_vag(
        params, preset, graph, lbd=0, overlap_threhold=11
    )
    print(expene, eneg, p)
    np.testing.assert_allclose(ene.numpy(), -7.01, rtol=1e-2)
    # finite-difference reference for the energy gradient (eneg)
    eps = 1e-3
    fd_grad = np.zeros_like(params)
    for i in range(len(params)):
        dp = np.zeros_like(params)
        dp[i] = eps
        _, ene_plus, _, _ = evaluate_vag(
            params + dp, preset, graph, lbd=0, overlap_threhold=11
        )
        _, ene_minus, _, _ = evaluate_vag(
            params - dp, preset, graph, lbd=0, overlap_threhold=11
        )
        fd_grad[i] = (ene_plus.numpy() - ene_minus.numpy()) / (2 * eps)
    np.testing.assert_allclose(eneg.numpy(), fd_grad, atol=1e-2)


cases = [
    ("X", True),
    ("X", False),
    ("XY", True),
    ("XY", False),
    ("ZZ", True),
    ("ZZ", False),
]


@pytest.fixture
def example_inputs():
    params = [0.1, 0.2, 0.3, 0.4]
    nlayers = 2
    pauli_terms = [[0, 1, 0], [1, 0, 1]]
    weights = [0.5, -0.5]
    return params, nlayers, pauli_terms, weights


@pytest.mark.parametrize("mixer, full_coupling", cases)
def test_QAOA_ansatz_for_Ising(example_inputs, full_coupling, mixer):
    params, nlayers, pauli_terms, weights = example_inputs
    circuit = QAOA_ansatz_for_Ising(
        params, nlayers, pauli_terms, weights, full_coupling, mixer
    )
    n = len(pauli_terms[0])
    assert isinstance(circuit, Circuit)
    assert circuit._nqubits == n

    if mixer == "X":
        assert circuit.gate_count() == n + nlayers * (len(pauli_terms) + n)
    elif mixer == "XY":
        if full_coupling is False:
            assert circuit.gate_count() == n + nlayers * (len(pauli_terms) + 2 * n)
        else:
            assert circuit.gate_count() == n + nlayers * (
                len(pauli_terms) + sum(range(n + 1))
            )
    else:
        if full_coupling is False:
            assert circuit.gate_count() == n + nlayers * (len(pauli_terms) + n)
        else:
            assert circuit.gate_count() == n + nlayers * (
                len(pauli_terms) + sum(range(n + 1)) / 2
            )


@pytest.mark.parametrize("mixer, full_coupling", [("AB", True), ("XY", 1), ("TC", 5)])
def test_QAOA_ansatz_errors(example_inputs, full_coupling, mixer):
    params, nlayers, pauli_terms, weights = example_inputs
    with pytest.raises(ValueError):
        QAOA_ansatz_for_Ising(
            params, nlayers, pauli_terms, weights, full_coupling, mixer
        )


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb"), lf("tfb"), lf("torchb")])
def test_ising_qaoa_cost_weights(backend):
    gamma, beta = 0.37, -0.21
    circuit = QAOA_ansatz_for_Ising([gamma, beta], 1, [[1, 0], [1, 1]], [0.7, -1.2])
    # H = 0.7 Z0 - 1.2 Z0 Z1 has diagonal [-0.5, 1.9, 0.5, -1.9].
    cost_state = np.exp(-1j * gamma * np.array([-0.5, 1.9, 0.5, -1.9])) / 2
    mixer = np.cos(beta / 2) * np.eye(2) - 1j * np.sin(beta / 2) * np.array(
        [[0, 1], [1, 0]]
    )
    expected = np.kron(mixer, mixer) @ cost_state
    np.testing.assert_allclose(tc.backend.numpy(circuit.state()), expected, atol=1e-6)


def test_double_gate_rotation_convention(npb, highp):
    paulis = {
        "x": np.array([[0, 1], [1, 0]]),
        "y": np.array([[0, -1j], [1j, 0]]),
        "z": np.diag([1, -1]),
    }
    theta = 0.7
    for a, b in itertools.product("xyz", repeat=2):
        c = Circuit(2)
        getattr(layers, a + b + "gate")(c, 0, 1, theta)
        expected = expm(-0.5j * theta * np.kron(paulis[a], paulis[b]))
        np.testing.assert_allclose(
            tc.backend.numpy(c.matrix()), expected, atol=1e-12, err_msg=a + b
        )
