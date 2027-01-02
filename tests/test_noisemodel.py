import pytest
from pytest_lazyfixture import lazy_fixture as lf
import numpy as np

import tensorcircuit as tc
from tensorcircuit.noisemodel import (
    NoiseConf,
    circuit_with_noise,
    sample_expectation_ps_noisfy,
    expectation_noisfy,
)
from tensorcircuit.channels import composedkraus


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_noisemodel(backend):
    # test data structure
    # noise_conf = NoiseConf()
    # noise_conf.add_noise("h1", "t0")
    # noise_conf.add_noise("h1", ["t1", "t2"], [[0], [1]])
    # noise_conf.add_noise("h1", ["t3"], [[0]])
    # noise_conf.add_noise("h1", "t4")
    # noise_conf.add_noise("h1", ["t5"], [[3]])
    # noise_conf.add_noise("h2", ["v1", "v2"], [[0], [1]])
    # noise_conf.add_noise("h2", ["v3"], [[0]])
    # noise_conf.add_noise("h2", "v4")

    c = tc.Circuit(2)
    c.cnot(0, 1)
    c.rx(0, theta=0.4)
    c.rx(1, theta=0.8)
    c.h(0)
    c.h(1)

    dmc = tc.DMCircuit(2)
    dmc.cnot(0, 1)
    dmc.rx(0, theta=0.4)
    dmc.rx(1, theta=0.8)
    dmc.h(0)
    dmc.h(1)

    error1 = tc.channels.generaldepolarizingchannel(0.1, 1)
    error2 = tc.channels.generaldepolarizingchannel(0.01, 2)
    error3 = tc.channels.thermalrelaxationchannel(300, 400, 100, "ByChoi", 0)

    readout_error = []
    readout_error.append([0.9, 0.75])  # readout error of qubit 0
    readout_error.append([0.4, 0.7])  # readout error of qubit 1

    noise_conf = NoiseConf()
    noise_conf.add_noise("rx", error1)
    noise_conf.add_noise("rx", [error3], [[0]])
    noise_conf.add_noise("h", [error3, error1], [[0], [1]])
    noise_conf.add_noise("x", [error3], [[0]])
    noise_conf.add_noise("cnot", [error2], [[0, 1]])
    noise_conf.add_noise("readout", readout_error)

    cnoise = circuit_with_noise(c, noise_conf, [0.1] * 7)
    value = cnoise.expectation_ps(x=[0, 1])

    # value = expectation_ps_noisfy(c, x=[0, 1], noise_conf=noise_conf, nmc=10000)
    # np.testing.assert_allclose(value, 0.09, atol=1e-1)

    # value = expectation_ps_noisfy(dmc, x=[0, 1], noise_conf=noise_conf)
    # np.testing.assert_allclose(value, 0.09, atol=1e-1)

    # with readout_error
    value = sample_expectation_ps_noisfy(dmc, x=[0, 1], noise_conf=noise_conf)
    np.testing.assert_allclose(value, -0.12, atol=1e-2)

    value = sample_expectation_ps_noisfy(c, x=[0, 1], noise_conf=noise_conf, nmc=100000)
    np.testing.assert_allclose(value, -0.12, atol=1e-2)

    # test composed channel and general condition
    newerror = composedkraus(error1, error3)
    noise_conf1 = NoiseConf()
    noise_conf1.add_noise("rx", [newerror, error1], [[0], [1]])
    noise_conf1.add_noise("h", [error3, error1], [[0], [1]])
    noise_conf1.add_noise("x", [error3], [[0]])

    def condition(d):
        return d["name"] == "cnot" and d["index"] == (0, 1)

    noise_conf1.add_noise_by_condition(condition, error2)
    noise_conf1.add_noise("readout", readout_error)

    value = sample_expectation_ps_noisfy(dmc, x=[0, 1], noise_conf=noise_conf1)
    np.testing.assert_allclose(value, -0.12, atol=1e-2)

    # test standardized gate
    newerror = composedkraus(error1, error3)
    noise_conf2 = NoiseConf()
    noise_conf2.add_noise("Rx", [newerror, error1], [[0], [1]])
    noise_conf2.add_noise("H", [error3, error1], [[0], [1]])
    noise_conf2.add_noise("x", [error3], [[0]])
    noise_conf2.add_noise("cx", [error2], [[0, 1]])
    noise_conf2.add_noise("readout", readout_error)

    value = sample_expectation_ps_noisfy(
        c, x=[0, 1], noise_conf=noise_conf2, nmc=100000
    )
    np.testing.assert_allclose(value, -0.12, atol=1e-2)


@pytest.mark.parametrize("backend", [lf("tfb"), lf("jaxb")])
def test_general_noisemodel(backend):
    c = tc.Circuit(2)
    c.cnot(0, 1)
    c.rx(0, theta=0.4)
    c.rx(1, theta=0.8)
    c.h(0)
    c.h(1)

    dmc = tc.DMCircuit(2)
    dmc.cnot(0, 1)
    dmc.rx(0, theta=0.4)
    dmc.rx(1, theta=0.8)
    dmc.h(0)
    dmc.h(1)

    error1 = tc.channels.generaldepolarizingchannel(0.1, 1)
    error2 = tc.channels.generaldepolarizingchannel(0.06, 2)
    error3 = tc.channels.thermalrelaxationchannel(300, 400, 100, "ByChoi", 0)

    readout_error = []
    readout_error.append([0.9, 0.75])
    readout_error.append([0.4, 0.7])

    noise_conf = NoiseConf()
    noise_conf.add_noise("rx", error1)
    noise_conf.add_noise("rx", [error3], [[0]])
    noise_conf.add_noise("h", [error3, error1], [[0], [1]])
    noise_conf.add_noise("x", [error3], [[0]])
    noise_conf.add_noise("cnot", [error2], [[0, 1]])
    noise_conf.add_noise("readout", readout_error)

    nmc = 100000
    # # test sample_expectation_ps
    value1 = sample_expectation_ps_noisfy(c, x=[0, 1], noise_conf=noise_conf, nmc=nmc)
    value2 = c.sample_expectation_ps(x=[0, 1], noise_conf=noise_conf, nmc=nmc)
    value3 = dmc.sample_expectation_ps(x=[0, 1], noise_conf=noise_conf)
    np.testing.assert_allclose(value1, value2, atol=1e-2)
    np.testing.assert_allclose(value3, value2, atol=1e-2)

    # test expectation
    value1 = expectation_noisfy(c, (tc.gates.z(), [0]), noise_conf=noise_conf, nmc=nmc)
    value2 = c.expectation((tc.gates.z(), [0]), noise_conf=noise_conf, nmc=nmc)
    value3 = dmc.expectation((tc.gates.z(), [0]), noise_conf=noise_conf)
    np.testing.assert_allclose(value1, value2, atol=1e-2)
    np.testing.assert_allclose(value3, value2, atol=1e-2)

    # test expectation_ps
    # value = expectation_ps_noisfy(c, x=[0], noise_conf=noise_conf, nmc=10000)
    value1 = c.expectation_ps(x=[0], noise_conf=noise_conf, nmc=nmc)
    value2 = dmc.expectation_ps(x=[0], noise_conf=noise_conf)
    np.testing.assert_allclose(value1, value2, atol=1e-2)


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb")])
@pytest.mark.parametrize("cls", [tc.Circuit, tc.DMCircuit])
def test_noise_keeps_instructions(backend, cls):
    c = cls(1)
    c.x(0)
    c.measure_instruction(0)
    c.reset_instruction(0)
    c.measure_instruction(0)
    c.detector_instruction([0])
    c.detector_instruction([1])
    noise_conf = NoiseConf()
    noise_conf.add_noise("x", tc.channels.amplitudedampingchannel(0.3, 1.0))
    noise_conf.add_noise("reset", tc.channels.depolarizingchannel(0.2, 0.0, 0.0))
    # conditions are only for gates
    noise_conf.add_noise_by_condition(
        lambda d: d["name"] == "measure", tc.channels.resetchannel()
    )
    assert noise_conf.channel_count(c) == 2
    noisy = circuit_with_noise(c, noise_conf, status=np.array([0.5, 0.5]))
    assert isinstance(noisy, cls)
    expected = np.outer([0.3, 0.7], [0.8, 0.2])
    np.testing.assert_allclose(noisy.detector_probabilities(), expected, atol=1e-5)
    if cls is tc.Circuit:
        samples = tc.backend.numpy(noisy.sample_detector(shots=1000, seed=2))
        np.testing.assert_allclose(np.mean(samples, axis=0), [0.7, 0.2], atol=0.06)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
def test_condition_noise_alone(backend):
    c = tc.DMCircuit(1)
    c.x(0)
    noise_conf = NoiseConf()
    noise_conf.add_noise_by_condition(
        lambda d: d["name"] == "x", tc.channels.amplitudedampingchannel(0.25, 1.0)
    )
    value = expectation_noisfy(c, (tc.gates.z(), [0]), noise_conf=noise_conf)
    np.testing.assert_allclose(tc.backend.numpy(value), -0.5, atol=1e-5)
    value = sample_expectation_ps_noisfy(c, z=[0], noise_conf=noise_conf)
    np.testing.assert_allclose(tc.backend.numpy(value), -0.5, atol=1e-5)


@pytest.mark.parametrize("backend", [lf("npb"), lf("tfb"), lf("jaxb"), lf("torchb")])
@pytest.mark.parametrize("cls", [tc.Circuit, tc.DMCircuit])
def test_noise_with_existing_channels(backend, cls):
    c = cls(2, leakage=True)
    c.x(0)
    c.leakage(0, p=1.0)
    c.diagonal(0, 1, diag=np.array([1.0, 1.0, 1.0, -1.0]))
    c.reset_instruction(0)
    c.measure_instruction(0)
    c.detector_instruction([0])
    noise_conf = NoiseConf()
    noise_conf.add_noise("x", tc.channels.amplitudedampingchannel(0.3, 1.0))
    noise_conf.add_noise("diagonal", tc.channels.leakedphasechannel(0.3))
    flip = [np.sqrt(0.8) * np.eye(2), np.sqrt(0.2) * np.array([[0.0, 1.0], [1.0, 0.0]])]
    noise_conf.add_noise("reset", tc.channels.KrausList(flip, "flip", True))
    assert noise_conf.channel_count(c) == 4
    status = tc.array_to_tensor(np.array([0.5, 0.5, 0.5, 0.5]), dtype="float32")
    noisy = circuit_with_noise(c, noise_conf, status=status)
    for restored in (noisy, noisy.copy(), cls.from_json(noisy.to_json())):
        assert restored.gate_summary() == noisy.gate_summary()
        np.testing.assert_allclose(
            tc.backend.numpy(restored.detector_probabilities()), [0.8, 0.2], atol=1e-5
        )
        if cls is not tc.Circuit:  # where the channels are drawn again
            np.testing.assert_allclose(
                tc.backend.numpy(restored.state()),
                tc.backend.numpy(noisy.state()),
                atol=1e-5,
            )


@pytest.mark.parametrize("backend", [lf("npb"), lf("jaxb")])
def test_channel_in_rebuilt_circuits(backend):
    damped = tc.Circuit(1)
    damped.amplitudedamping(0, gamma=1.0, p=1.0)
    # the qir only has the channel, as the outcome depends on the state
    (channel,) = damped.to_qir()
    assert (
        channel.keys()
        == tc.DMCircuit.from_qir([channel], allow_channel=True).to_qir()[0].keys()
    )
    for circuit in (damped, damped.copy(), tc.Circuit.from_json(damped.to_json())):
        for flip in (False, True):
            c = tc.Circuit(1)
            if flip:
                c.x(0)
            c.append(circuit)
            np.testing.assert_allclose(c.state(), [1.0, 0.0], atol=1e-5)
            assert [d["name"] for d in c.to_qir()][-1] == channel["name"]
    leaked = tc.DMCircuit(1, leakage=True)
    leaked.x(0)
    leaked.leakage(0, p=1.0)
    mapped = leaked.initial_mapping({0: 1}, n=2)
    np.testing.assert_allclose(mapped.probability()[2], 1.0, atol=1e-5)
    np.testing.assert_allclose(leaked.to_circuit().probability(), [0, 1, 0], atol=1e-5)
