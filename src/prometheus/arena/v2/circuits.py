"""The variational circuit of the second arena: any qubit count, depth, entanglement and precision.

Same gate conventions as `prometheus.quantum.statevector` (RX angle embedding, then per wire
RZ(omega) RY(theta) RZ(phi), which is PennyLane's `Rot(phi, theta, omega)`; wire 0 is the most
significant bit). `entanglement="ring"` with `reupload=False` is PennyLane's `AngleEmbedding`
followed by `StronglyEntanglingLayers`. Exact state vector: no shots, no noise, no hardware.
"""

from __future__ import annotations

from typing import Literal

import torch

from prometheus.quantum.statevector import apply_gate, cnot, rx, ry, rz

Entanglement = Literal["linear", "ring", "full"]
ENTANGLEMENTS: tuple[Entanglement, ...] = ("linear", "ring", "full")


def cnot_pairs(n_qubits: int, entanglement: Entanglement, layer: int) -> list[tuple[int, int]]:
    """(control, target) pairs of one entangling layer, in order."""
    if n_qubits < 2:
        return []
    if entanglement == "linear":
        return [(i, i + 1) for i in range(n_qubits - 1)]
    if entanglement == "full":
        return [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
    if entanglement == "ring":
        offset = layer % (n_qubits - 1) + 1
        return [(i, (i + offset) % n_qubits) for i in range(n_qubits)]
    raise ValueError(f"unknown entanglement {entanglement!r}")


def final_state(
    angles: torch.Tensor,
    weights: torch.Tensor,
    *,
    reupload: bool,
    entanglement: Entanglement,
) -> torch.Tensor:
    """(batch, 2^n) amplitudes; the precision follows `angles` and `weights`."""
    batch, n_qubits = angles.shape
    if weights.shape[1:] != (n_qubits, 3):
        raise ValueError("weights must be (layers, qubits, 3)")
    precision = torch.complex128 if angles.dtype == torch.float64 else torch.complex64
    state = torch.zeros(batch, 1 << n_qubits, dtype=precision, device=angles.device)
    state[:, 0] = 1.0
    embedding = [rx(angles[:, wire]) for wire in range(n_qubits)]
    for layer in range(weights.shape[0]):
        if layer == 0 or reupload:
            for wire in range(n_qubits):
                state = apply_gate(state, embedding[wire], wire, n_qubits)
        for wire in range(n_qubits):
            phi, theta, omega = weights[layer, wire]
            state = apply_gate(state, rz(omega) @ ry(theta) @ rz(phi), wire, n_qubits)
        for control, target in cnot_pairs(n_qubits, entanglement, layer):
            state = cnot(state, control, target, n_qubits)
    return state


def z_expectations(state: torch.Tensor) -> torch.Tensor:
    """<Z> of every wire, (batch, n)."""
    n_qubits = state.shape[1].bit_length() - 1
    probabilities = state.real**2 + state.imag**2
    index = torch.arange(state.shape[1], device=state.device)
    signs = torch.stack(
        [1 - 2 * ((index >> (n_qubits - 1 - wire)) & 1) for wire in range(n_qubits)], dim=1
    )
    return probabilities @ signs.to(probabilities.dtype)


def circuit(
    angles: torch.Tensor,
    weights: torch.Tensor,
    *,
    reupload: bool = False,
    entanglement: Entanglement = "ring",
) -> torch.Tensor:
    return z_expectations(
        final_state(angles, weights, reupload=reupload, entanglement=entanglement)
    )
