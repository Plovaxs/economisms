"""The arena's torch simulator is held to PennyLane's `default.qubit`, gate for gate."""

from __future__ import annotations

import math

import pytest
import torch

from prometheus.quantum.statevector import (
    MAX_QUBITS,
    feature_map_states,
    fidelity_kernel,
    variational_circuit,
    zero_state,
)

qml = pytest.importorskip("pennylane")


def _inputs(batch: int, n_qubits: int, n_layers: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    angles = (torch.rand(batch, n_qubits, generator=generator) - 0.5) * 2 * math.pi
    weights = torch.rand(n_layers, n_qubits, 3, generator=generator) * 2 * math.pi
    return angles, weights


def _pennylane(angles: torch.Tensor, weights: torch.Tensor, *, reupload: bool) -> torch.Tensor:
    n_qubits = angles.shape[1]
    wires = range(n_qubits)
    device = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(x: torch.Tensor, w: torch.Tensor) -> list[torch.Tensor]:
        if reupload:
            for layer in range(w.shape[0]):
                qml.AngleEmbedding(x, wires=wires)
                # one layer at a time, with the entangling range the full template would use
                ranges = None if n_qubits == 1 else [layer % (n_qubits - 1) + 1]
                qml.StronglyEntanglingLayers(w[layer : layer + 1], wires=wires, ranges=ranges)
        else:
            qml.AngleEmbedding(x, wires=wires)
            qml.StronglyEntanglingLayers(w, wires=wires)
        return [qml.expval(qml.PauliZ(wire)) for wire in wires]

    return torch.stack([torch.stack(circuit(row, weights)) for row in angles]).float()


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4])
@pytest.mark.parametrize("reupload", [False, True])
def test_the_circuit_matches_pennylane(n_qubits: int, reupload: bool) -> None:
    angles, weights = _inputs(5, n_qubits, 3)
    ours = variational_circuit(angles, weights, reupload=reupload)
    theirs = _pennylane(angles, weights, reupload=reupload)
    assert torch.allclose(ours, theirs, atol=1e-5), (ours - theirs).abs().max()


def test_the_gradients_match_pennylane() -> None:
    angles, weights = _inputs(3, 3, 2)
    mine_w = weights.clone().requires_grad_(True)
    mine_x = angles.clone().requires_grad_(True)
    variational_circuit(mine_x, mine_w, reupload=True).sum().backward()
    their_w = weights.clone().requires_grad_(True)
    their_x = angles.clone().requires_grad_(True)
    _pennylane(their_x, their_w, reupload=True).sum().backward()
    assert mine_w.grad is not None and their_w.grad is not None
    assert mine_x.grad is not None and their_x.grad is not None
    assert torch.allclose(mine_w.grad, their_w.grad, atol=1e-5)
    assert torch.allclose(mine_x.grad, their_x.grad, atol=1e-5)


def test_the_hybrid_layer_is_the_repositorys_quantum_layer() -> None:
    """Same weights, same outputs as `HybridQuantumClassifier`, which runs through PennyLane."""
    from prometheus.arena.models import HybridDense
    from prometheus.quantum.models import HybridQuantumClassifier

    torch.manual_seed(3)
    theirs = HybridQuantumClassifier(6)
    ours = HybridDense(6)
    ours.encoder.load_state_dict(theirs.encoder.state_dict())
    ours.head.load_state_dict(theirs.head.state_dict())
    with torch.no_grad():
        (quantum_weights,) = [p for p in theirs.quantum.parameters()]
        ours.weights.copy_(quantum_weights)
    x = torch.randn(7, 6)
    assert torch.allclose(ours(x), theirs(x), atol=1e-5)


def test_the_feature_map_matches_pennylane() -> None:
    angles, _ = _inputs(4, 3, 1)
    device = qml.device("default.qubit", wires=3)

    @qml.qnode(device, interface="torch")
    def circuit(x: torch.Tensor) -> torch.Tensor:
        for _ in range(2):
            for wire in range(3):
                qml.RY(x[wire], wires=wire)
            for wire in range(3):
                qml.CNOT(wires=[wire, (wire + 1) % 3])
        return qml.state()

    theirs = torch.stack([circuit(row) for row in angles]).to(torch.complex64)
    assert torch.allclose(feature_map_states(angles), theirs, atol=1e-5)


def test_the_kernel_is_a_kernel() -> None:
    angles, _ = _inputs(12, 4, 1)
    states = feature_map_states(angles)
    gram = fidelity_kernel(states, states)
    assert torch.allclose(gram, gram.T, atol=1e-6)
    assert torch.allclose(torch.diagonal(gram), torch.ones(12), atol=1e-5)
    assert torch.linalg.eigvalsh(gram.double()).min() > -1e-6


def test_impossible_sizes_are_refused() -> None:
    with pytest.raises(ValueError, match="n_qubits"):
        zero_state(1, 0)
    with pytest.raises(ValueError, match="n_qubits"):
        zero_state(1, MAX_QUBITS + 1)
    with pytest.raises(ValueError, match="weights"):
        variational_circuit(torch.zeros(2, 3), torch.zeros(1, 2, 3), reupload=False)
