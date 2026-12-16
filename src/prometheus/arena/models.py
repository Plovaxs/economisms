"""The arena's model set.

Four families compete: classical, deep learning, quantum-only and hybrid. Every quantum-containing
model also has a **control**: the same inputs and the same surrounding network with the quantum part
replaced by a classical part of about the same size. Controls do not compete; they answer one
question, "does the quantum part add anything?".

The quantum-only models read four principal components of the inputs (four qubits), so their
controls read the same four numbers. The hybrids read everything, through a small encoder.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from prometheus.quantum.models import ClassicalMatchedClassifier
from prometheus.quantum.statevector import variational_circuit

Family = Literal["classical", "deep", "quantum", "hybrid"]
View = Literal["flat", "sequence", "compressed"]
Fitter = Literal["naive", "linear", "rbf_kernel", "quantum_kernel", "neural"]

N_QUBITS = 4
N_LAYERS = 2

FAMILY_LABELS: dict[str, str] = {
    "classical": "Classical",
    "deep": "Deep learning",
    "quantum": "Quantum",
    "hybrid": "Hybrid quantum-classical",
}


def _quantum_weights() -> nn.Parameter:
    return nn.Parameter(torch.rand(N_LAYERS, N_QUBITS, 3) * 2.0 * math.pi)


class MLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.net(x).squeeze(-1)
        return output


class RecurrentNet(nn.Module):
    def __init__(self, channels: int, hidden: int = 16) -> None:
        super().__init__()
        self.gru = nn.GRU(channels, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, last = self.gru(x)
        output: torch.Tensor = self.head(last[-1]).squeeze(-1)
        return output


class ConvNet(nn.Module):
    """Two 1-D convolutions over time, then the average and the latest step."""

    def __init__(self, channels: int, width: int = 8) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(width, width, 3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Linear(2 * width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.body(x.transpose(1, 2))
        pooled = torch.cat([hidden.mean(dim=2), hidden[:, :, -1]], dim=1)
        output: torch.Tensor = self.head(pooled).squeeze(-1)
        return output


class SmallNet(nn.Module):
    """The control of the variational circuit: same four inputs, about as many parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_QUBITS, 5), nn.Tanh(), nn.Linear(5, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.net(x).squeeze(-1)
        return output


class VariationalCircuit(nn.Module):
    """Quantum-only: a data re-uploading circuit; the sole classical part rescales its output."""

    def __init__(self) -> None:
        super().__init__()
        self.weights = _quantum_weights()
        self.readout = nn.Linear(N_QUBITS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = torch.tanh(x) * (math.pi / 2)
        expectations = variational_circuit(angles, self.weights, reupload=True)
        output: torch.Tensor = self.readout(expectations).squeeze(-1)
        return output


class HybridDense(nn.Module):
    """Encoder, four-qubit circuit, linear head: the shape of `HybridQuantumClassifier`."""

    def __init__(self, input_dim: int, hidden: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.Tanh(), nn.Linear(hidden, N_QUBITS), nn.Tanh()
        )
        self.weights = _quantum_weights()
        self.head = nn.Linear(N_QUBITS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = self.encoder(x) * (math.pi / 2)
        features = variational_circuit(angles, self.weights, reupload=False)
        output: torch.Tensor = self.head(features).squeeze(-1)
        return output


class RecurrentHybrid(nn.Module):
    """GRU, four-qubit circuit, linear head."""

    def __init__(self, channels: int, hidden: int = 16) -> None:
        super().__init__()
        self.gru = nn.GRU(channels, hidden, batch_first=True)
        self.encoder = nn.Sequential(nn.Linear(hidden, N_QUBITS), nn.Tanh())
        self.weights = _quantum_weights()
        self.head = nn.Linear(N_QUBITS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, last = self.gru(x)
        angles = self.encoder(last[-1]) * (math.pi / 2)
        features = variational_circuit(angles, self.weights, reupload=False)
        output: torch.Tensor = self.head(features).squeeze(-1)
        return output


class RecurrentTwin(nn.Module):
    """`RecurrentHybrid` with a classical layer where the circuit was."""

    def __init__(self, channels: int, hidden: int = 16) -> None:
        super().__init__()
        self.gru = nn.GRU(channels, hidden, batch_first=True)
        self.encoder = nn.Sequential(nn.Linear(hidden, N_QUBITS), nn.Tanh())
        self.substitute = nn.Sequential(nn.Linear(N_QUBITS, N_QUBITS), nn.Tanh())
        self.head = nn.Linear(N_QUBITS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, last = self.gru(x)
        features = self.substitute(self.encoder(last[-1]))
        output: torch.Tensor = self.head(features).squeeze(-1)
        return output


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str
    label: str
    family: Family
    fitter: Fitter
    view: View
    build: Callable[[int], nn.Module] | None = None
    """For neural models: a network from the input width (flat) or channel count (sequence)."""
    control_of: str | None = None
    """Set on a control: the quantum model it stands in for. Controls never compete."""


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("naive", "Naive rule", "classical", "naive", "flat"),
    ModelSpec("linear", "Linear / logistic regression", "classical", "linear", "flat"),
    ModelSpec("rbf_kernel", "Kernel ridge (RBF)", "classical", "rbf_kernel", "flat"),
    ModelSpec("mlp", "Neural network (MLP)", "deep", "neural", "flat", MLP),
    ModelSpec("gru", "Recurrent network (GRU)", "deep", "neural", "sequence", RecurrentNet),
    ModelSpec("cnn", "Convolutional network", "deep", "neural", "sequence", ConvNet),
    ModelSpec(
        "vqc",
        "Variational quantum circuit",
        "quantum",
        "neural",
        "compressed",
        lambda _: VariationalCircuit(),
    ),
    ModelSpec("quantum_kernel", "Quantum kernel ridge", "quantum", "quantum_kernel", "compressed"),
    ModelSpec("hybrid_mlp", "Hybrid MLP + quantum", "hybrid", "neural", "flat", HybridDense),
    ModelSpec(
        "hybrid_gru", "Hybrid GRU + quantum", "hybrid", "neural", "sequence", RecurrentHybrid
    ),
    ModelSpec(
        "small_net",
        "Control of the circuit: small network",
        "deep",
        "neural",
        "compressed",
        lambda _: SmallNet(),
        control_of="vqc",
    ),
    ModelSpec(
        "rbf_compressed",
        "Control of the quantum kernel: RBF kernel",
        "classical",
        "rbf_kernel",
        "compressed",
        control_of="quantum_kernel",
    ),
    ModelSpec(
        "twin_mlp",
        "Control of the MLP hybrid",
        "deep",
        "neural",
        "flat",
        lambda width: ClassicalMatchedClassifier(width, N_QUBITS),
        control_of="hybrid_mlp",
    ),
    ModelSpec(
        "twin_gru",
        "Control of the GRU hybrid",
        "deep",
        "neural",
        "sequence",
        RecurrentTwin,
        control_of="hybrid_gru",
    ),
)
