"""A small batched, differentiable state-vector simulator in plain torch.

`quantum.layers.QuantumLayer` runs one circuit through PennyLane. The model arena trains hundreds of
tiny quantum models and needs two more circuits (data re-uploading, and a kernel's feature map), so
this module simulates exactly the gates those need, for a few qubits, on a whole batch at once.

It is not an independent claim about quantum behaviour: `tests/unit/test_quantum_statevector.py`
holds it to PennyLane's own `default.qubit` device, gate convention for gate convention. Exact
state vector, no shots, no noise; wire 0 is the most significant bit, as in PennyLane.
"""

from __future__ import annotations

from functools import cache

import torch

MAX_QUBITS = 10


@cache
def _cnot_permutation(n_qubits: int, control: int, target: int) -> torch.Tensor:
    control_bit = 1 << (n_qubits - 1 - control)
    target_bit = 1 << (n_qubits - 1 - target)
    return torch.tensor(
        [i ^ target_bit if i & control_bit else i for i in range(1 << n_qubits)], dtype=torch.long
    )


@cache
def _z_signs(n_qubits: int) -> torch.Tensor:
    """(2^n, n): +1 where the wire's bit is 0 in that basis state, -1 where it is 1."""
    return torch.tensor(
        [
            [1.0 - 2.0 * ((i >> (n_qubits - 1 - wire)) & 1) for wire in range(n_qubits)]
            for i in range(1 << n_qubits)
        ]
    )


def zero_state(batch: int, n_qubits: int) -> torch.Tensor:
    if not 1 <= n_qubits <= MAX_QUBITS:
        raise ValueError(f"n_qubits must be in [1, {MAX_QUBITS}]")
    state = torch.zeros(batch, 1 << n_qubits, dtype=torch.complex64)
    state[:, 0] = 1.0
    return state


def rx(angle: torch.Tensor) -> torch.Tensor:
    """(..., 2, 2) rotation about X; `angle` is a scalar or a batch."""
    cos, sin = torch.cos(angle / 2), torch.sin(angle / 2)
    zero = torch.zeros_like(cos)
    diagonal = torch.complex(cos, zero)
    off = torch.complex(zero, -sin)
    return torch.stack([torch.stack([diagonal, off], -1), torch.stack([off, diagonal], -1)], -2)


def ry(angle: torch.Tensor) -> torch.Tensor:
    cos, sin = torch.cos(angle / 2), torch.sin(angle / 2)
    matrix = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
    return torch.complex(matrix, torch.zeros_like(matrix))


def rz(angle: torch.Tensor) -> torch.Tensor:
    phase = torch.complex(torch.cos(angle / 2), torch.sin(angle / 2))
    zero = torch.zeros_like(phase)
    return torch.stack([torch.stack([phase.conj(), zero], -1), torch.stack([zero, phase], -1)], -2)


def apply_gate(state: torch.Tensor, gate: torch.Tensor, wire: int, n_qubits: int) -> torch.Tensor:
    """Apply a one-qubit gate, either shared by the batch (2, 2) or one per row (batch, 2, 2)."""
    batch = state.shape[0]
    split = state.reshape(batch, 1 << wire, 2, -1)
    pattern = "ij,bljr->blir" if gate.dim() == 2 else "bij,bljr->blir"
    return torch.einsum(pattern, gate, split).reshape(batch, 1 << n_qubits)


def cnot(state: torch.Tensor, control: int, target: int, n_qubits: int) -> torch.Tensor:
    return state[:, _cnot_permutation(n_qubits, control, target)]


def ring(state: torch.Tensor, n_qubits: int, offset: int = 1) -> torch.Tensor:
    """CNOT(i, i+offset mod n) for every wire i; nothing to entangle on one qubit."""
    if n_qubits < 2:
        return state
    for wire in range(n_qubits):
        state = cnot(state, wire, (wire + offset) % n_qubits, n_qubits)
    return state


def z_expectations(state: torch.Tensor, n_qubits: int) -> torch.Tensor:
    probabilities = state.real**2 + state.imag**2
    return probabilities @ _z_signs(n_qubits)


def variational_circuit(
    angles: torch.Tensor, weights: torch.Tensor, *, reupload: bool
) -> torch.Tensor:
    """RX angle embedding, then strongly entangling layers, then one <Z> per qubit.

    `angles` is (batch, n_qubits), `weights` (n_layers, n_qubits, 3). With `reupload=False` this is
    PennyLane's `AngleEmbedding` followed by `StronglyEntanglingLayers` (the circuit of
    `quantum.layers.QuantumLayer`); with `reupload=True` the angles are embedded again before every
    layer, which lets one circuit represent more frequencies of its inputs.
    """
    batch, n_qubits = angles.shape
    n_layers = weights.shape[0]
    if weights.shape[1:] != (n_qubits, 3):
        raise ValueError("weights must be (n_layers, n_qubits, 3)")
    state = zero_state(batch, n_qubits)
    embedding = [rx(angles[:, wire]) for wire in range(n_qubits)]
    for layer in range(n_layers):
        if layer == 0 or reupload:
            for wire in range(n_qubits):
                state = apply_gate(state, embedding[wire], wire, n_qubits)
        for wire in range(n_qubits):
            phi, theta, omega = weights[layer, wire]
            rotation = rz(omega) @ ry(theta) @ rz(phi)
            state = apply_gate(state, rotation, wire, n_qubits)
        if n_qubits > 1:
            state = ring(state, n_qubits, layer % (n_qubits - 1) + 1)
    return z_expectations(state, n_qubits)


def feature_map_states(angles: torch.Tensor, *, repeats: int = 2) -> torch.Tensor:
    """|phi(x)> for a fixed (untrained) entangling feature map: the basis of a quantum kernel."""
    batch, n_qubits = angles.shape
    state = zero_state(batch, n_qubits)
    for _ in range(repeats):
        for wire in range(n_qubits):
            state = apply_gate(state, ry(angles[:, wire]), wire, n_qubits)
        state = ring(state, n_qubits)
    return state


def fidelity_kernel(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """K[i, j] = |<left_i | right_j>|^2 for two batches of states."""
    overlap = left.conj() @ right.T
    return overlap.real**2 + overlap.imag**2
