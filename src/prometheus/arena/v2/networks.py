"""The deep, hybrid and quantum-only networks of the second arena.

Every network maps a window `x` (batch, lookback, channels) and the values known about the target
month `s` (batch, static) to one number per sample: the standardised forecast, or a logit for a
classification. All but DeepAR, N-BEATS and N-HiTS are an `Encoder` (window to a vector) followed by
a linear head that also reads `s`; a hybrid puts a variational circuit between the two, which is
also where its ablations differ.

The architectures borrowed by name are reduced implementations written here: none reproduces a
published model or its training recipe.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from prometheus.arena.v2.circuits import Entanglement, circuit
from prometheus.modelzoo.forecasting import SSMBlock

Params = Mapping[str, Any]
Ablation = Literal["trainable", "frozen", "classical", "no_circuit", "no_bottleneck"]
ABLATIONS: tuple[Ablation, ...] = (
    "trainable",
    "frozen",
    "classical",
    "no_circuit",
    "no_bottleneck",
)


@dataclass(frozen=True, slots=True)
class Shape:
    lookback: int
    channels: int
    static: int
    target_channel: int | None
    """The channel that holds past values of the target, if one does."""


class Encoder(nn.Module):
    """A window to a vector of `size` numbers."""

    size: int


def _activation(name: str) -> nn.Module:
    return {"tanh": nn.Tanh(), "relu": nn.ReLU(), "gelu": nn.GELU()}[name]


class MLPEncoder(Encoder):
    def __init__(
        self, shape: Shape, width: int, depth: int, dropout: float, activation: str, norm: bool
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        size = shape.lookback * shape.channels
        for _ in range(depth):
            layers.append(nn.Linear(size, width))
            if norm:
                layers.append(nn.LayerNorm(width))
            layers.append(_activation(activation))
            layers.append(nn.Dropout(dropout))
            size = width
        self.body = nn.Sequential(*layers)
        self.size = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.body(x.flatten(1))
        return out


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = x + self.body(x)
        return out


class ResidualMLPEncoder(Encoder):
    def __init__(self, shape: Shape, width: int, depth: int, dropout: float) -> None:
        super().__init__()
        self.embed = nn.Linear(shape.lookback * shape.channels, width)
        self.blocks = nn.Sequential(*[_ResidualBlock(width, dropout) for _ in range(depth)])
        self.size = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.blocks(self.embed(x.flatten(1)))
        return out


class RecurrentEncoder(Encoder):
    def __init__(
        self,
        channels: int,
        cell: Literal["rnn", "lstm", "gru"],
        width: int,
        layers: int,
        dropout: float,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        kind = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = kind(
            channels,
            width,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.directions = 2 if bidirectional else 1
        self.drop = nn.Dropout(dropout)
        self.size = width * self.directions

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, hidden = self.rnn(x)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        last = hidden[-self.directions :].transpose(0, 1).flatten(1)
        out: torch.Tensor = self.drop(last)
        return out


class _CausalConv(nn.Module):
    """A convolution that reads only the present and past steps of the window."""

    def __init__(self, inputs: int, outputs: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(inputs, outputs, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.conv(F.pad(x, (self.pad, 0)))
        return out


class ConvEncoder(Encoder):
    """Convolutions over time, then the average and the latest step."""

    def __init__(self, channels: int, width: int, depth: int, kernel: int, dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        size = channels
        for _ in range(depth):
            layers += [
                nn.Conv1d(size, width, kernel, padding="same"),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            size = width
        self.body = nn.Sequential(*layers)
        self.size = 2 * width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.body(x.transpose(1, 2))
        return torch.cat([hidden.mean(dim=2), hidden[:, :, -1]], dim=1)


def covering_depth(depth: int, kernel: int, lookback: int, convolutions: int) -> int:
    """The smallest depth of at least `depth` whose doubling dilations reach the whole window: a
    network that cannot see part of the window would not read the same inputs as the others."""
    while 1 + convolutions * (kernel - 1) * (2**depth - 1) < lookback:
        depth += 1
    return depth


class DilatedEncoder(Encoder):
    """Causal convolutions with doubling dilation; the latest step."""

    def __init__(self, channels: int, width: int, depth: int, kernel: int, dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        size = channels
        for i in range(depth):
            layers += [_CausalConv(size, width, kernel, 2**i), nn.ReLU(), nn.Dropout(dropout)]
            size = width
        self.body = nn.Sequential(*layers)
        self.size = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.body(x.transpose(1, 2))[:, :, -1]
        return out


class _TemporalBlock(nn.Module):
    def __init__(self, inputs: int, width: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.body = nn.Sequential(
            _CausalConv(inputs, width, kernel, dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
            _CausalConv(width, width, kernel, dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.match = nn.Identity() if inputs == width else nn.Conv1d(inputs, width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.body(x) + self.match(x))


class TCNEncoder(Encoder):
    """Residual blocks of dilated causal convolutions (Bai et al. 2018, reduced)."""

    def __init__(self, channels: int, width: int, depth: int, kernel: int, dropout: float) -> None:
        super().__init__()
        self.body = nn.Sequential(
            *[
                _TemporalBlock(channels if i == 0 else width, width, kernel, 2**i, dropout)
                for i in range(depth)
            ]
        )
        self.size = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.body(x.transpose(1, 2))[:, :, -1]
        return out


class ConvRecurrentEncoder(Encoder):
    def __init__(
        self, channels: int, cell: Literal["lstm", "gru"], width: int, depth: int, dropout: float
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        size = channels
        for _ in range(depth):
            layers += [_CausalConv(size, width, 3, 1), nn.ReLU(), nn.Dropout(dropout)]
            size = width
        self.conv = nn.Sequential(*layers)
        self.recurrent = RecurrentEncoder(width, cell, width, 1, dropout)
        self.size = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out: torch.Tensor = self.recurrent(hidden)
        return out


def _positions(length: int, size: int) -> torch.Tensor:
    step = torch.arange(length, dtype=torch.float32)[:, None]
    rate = torch.exp(torch.arange(0, size, 2, dtype=torch.float32) * (-math.log(100.0) / size))
    table = torch.zeros(length, size)
    table[:, 0::2] = torch.sin(step * rate)
    table[:, 1::2] = torch.cos(step * rate)
    return table


def _attention_stack(width: int, heads: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        width,
        nhead=heads,
        dim_feedforward=2 * width,
        dropout=dropout,
        batch_first=True,
        norm_first=True,
        activation="gelu",
    )
    # a pre-norm stack leaves its last output unnormalised, so it is normalised here
    return nn.TransformerEncoder(
        layer, num_layers=layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
    )


class TransformerEncoder(Encoder):
    positions: torch.Tensor

    def __init__(self, shape: Shape, width: int, depth: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.embed = nn.Linear(shape.channels, width)
        self.register_buffer("positions", _positions(shape.lookback, width))
        self.body = _attention_stack(width, heads, depth, dropout)
        self.size = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.body(self.embed(x) + self.positions)[:, -1]
        return out


class PatchEncoder(Encoder):
    """PatchTST, reduced: each channel's window in patches, one shared transformer for all."""

    def __init__(
        self, shape: Shape, width: int, depth: int, heads: int, patch: int, dropout: float
    ) -> None:
        super().__init__()
        while shape.lookback % patch:
            patch -= 1
        self.patch = patch
        count = shape.lookback // patch
        self.embed = nn.Linear(patch, width)
        self.position = nn.Parameter(0.02 * torch.randn(count, width))
        self.body = _attention_stack(width, heads, depth, dropout)
        self.reduce = nn.Linear(count * width, width)
        self.size = width * shape.channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, channels = x.shape
        patches = x.transpose(1, 2).reshape(batch * channels, -1, self.patch)
        hidden = self.body(self.embed(patches) + self.position)
        out: torch.Tensor = self.reduce(hidden.flatten(1)).reshape(batch, -1)
        return out


class _Gated(nn.Module):
    """A gated residual network (the building block of the temporal fusion transformer)."""

    def __init__(self, size: int, dropout: float) -> None:
        super().__init__()
        self.first = nn.Linear(size, size)
        self.second = nn.Linear(size, 2 * size)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.second(self.drop(F.elu(self.first(x)))).chunk(2, dim=-1)
        out: torch.Tensor = self.norm(x + value * torch.sigmoid(gate))
        return out


class FusionEncoder(Encoder):
    """Temporal fusion transformer, much reduced: variable selection, LSTM, one attention, gates."""

    def __init__(self, shape: Shape, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.embed = nn.ModuleList(nn.Linear(1, width) for _ in range(shape.channels))
        self.select = nn.Linear(shape.channels, shape.channels)
        self.variable = _Gated(width, dropout)
        self.lstm = nn.LSTM(width, width, batch_first=True)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.output = _Gated(width, dropout)
        self.size = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.select(x), dim=-1)
        variables = [
            weights[:, :, i : i + 1] * self.variable(embed(x[:, :, i : i + 1]))
            for i, embed in enumerate(self.embed)
        ]
        states, _ = self.lstm(torch.stack(variables).sum(dim=0))
        attended, _ = self.attention(states[:, -1:], states, states, need_weights=False)
        out: torch.Tensor = self.output(states[:, -1] + attended[:, 0])
        return out


STEP_SIZE = 0.1
"""Initial step of the state-space layers. The slowest state then keeps about 0.9 of itself a month;
the block's own default (0.3 to 0.7) forgets a year-old value almost entirely before training."""


class StateSpaceEncoder(Encoder):
    """Stacked diagonal state-space layers, reusing `modelzoo.forecasting.SSMBlock`; `selective`
    makes the step size depend on the input (the idea behind Mamba, not its kernel)."""

    def __init__(self, channels: int, width: int, depth: int, *, selective: bool) -> None:
        super().__init__()
        self.embed = nn.Linear(channels, width)
        self.blocks = nn.ModuleList(SSMBlock(width, selective=selective) for _ in range(depth))
        start = math.log(math.expm1(STEP_SIZE))
        for block in self.blocks:
            assert isinstance(block, SSMBlock)  # noqa: S101
            with torch.no_grad():
                if selective:
                    block.dt_proj.bias.fill_(start)
                else:
                    block.log_dt.fill_(start)
        self.size = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.embed(x)
        for block in self.blocks:
            hidden = block(hidden)
        out: torch.Tensor = hidden[:, -1]
        return out


class Network(nn.Module):
    """A forecaster. `loss` is what training minimises; `forward` is the point forecast or logit."""

    def loss(
        self, x: torch.Tensor, s: torch.Tensor, y: torch.Tensor, *, classification: bool
    ) -> torch.Tensor:
        output = self(x, s)
        if classification:
            return F.binary_cross_entropy_with_logits(output, y)
        return F.mse_loss(output, y)


class Forecaster(Network):
    def __init__(self, encoder: Encoder, static: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.size + static, 1)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.head(torch.cat([self.encoder(x), s], dim=1)).squeeze(-1)
        return out


class DeepAR(Network):
    """A recurrent network that predicts a normal law of the next value at every step of the window
    and of the target, trained by likelihood (Salinas et al. 2020, reduced)."""

    def __init__(self, shape: Shape, width: int, layers: int, dropout: float) -> None:
        super().__init__()
        if shape.target_channel is None:
            raise ValueError("DeepAR needs past values of the target")
        self.channel = shape.target_channel
        self.rnn = nn.LSTM(
            shape.channels,
            width,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.step = nn.Linear(width, 2)
        self.head = nn.Linear(width + shape.static, 2)

    def distribution(self, x: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        states, _ = self.rnn(x)
        out = self.head(torch.cat([self.drop(states[:, -1]), s], dim=1))
        return out[:, 0], F.softplus(out[:, 1]) + 1e-3

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return self.distribution(x, s)[0]

    def loss(
        self, x: torch.Tensor, s: torch.Tensor, y: torch.Tensor, *, classification: bool
    ) -> torch.Tensor:
        states, _ = self.rnn(x)
        inside = self.step(self.drop(states[:, :-1]))
        final = self.head(torch.cat([self.drop(states[:, -1]), s], dim=1))
        mean = torch.cat([inside[:, :, 0], final[:, :1]], dim=1)
        sigma = F.softplus(torch.cat([inside[:, :, 1], final[:, 1:]], dim=1)) + 1e-3
        observed = torch.cat([x[:, 1:, self.channel], y[:, None]], dim=1)
        return (0.5 * ((observed - mean) / sigma) ** 2 + torch.log(sigma)).mean()


def _stack(inputs: int, width: int, depth: int, outputs: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    size = inputs
    for _ in range(depth):
        layers += [nn.Linear(size, width), nn.ReLU(), nn.Dropout(dropout)]
        size = width
    layers.append(nn.Linear(size, outputs))
    return nn.Sequential(*layers)


class BasisExpansion(Network):
    """N-BEATS (pools of 1) and N-HiTS (coarser pools), reduced: blocks that each explain part of
    the target's window (the backcast, subtracted) and add to the forecast. The other channels and
    the static values are context every block reads."""

    def __init__(
        self,
        shape: Shape,
        width: int,
        depth: int,
        dropout: float,
        pools: tuple[int, ...],
    ) -> None:
        super().__init__()
        if shape.target_channel is None:
            raise ValueError("this network needs past values of the target")
        self.channel = shape.target_channel
        self.lookback = shape.lookback
        self.pools = tuple(min(p, shape.lookback) for p in pools)
        context = shape.lookback * (shape.channels - 1) + shape.static
        self.blocks = nn.ModuleList()
        for pool in self.pools:
            size = math.ceil(shape.lookback / pool)
            self.blocks.append(_stack(size + context, width, depth, size + 1, dropout))

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        others = [c for c in range(x.shape[2]) if c != self.channel]
        context = torch.cat([x[:, :, others].flatten(1), s], dim=1)
        residual = x[:, :, self.channel]
        forecast = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        for pool, block in zip(self.pools, self.blocks, strict=True):
            pooled = residual
            if pool > 1:
                pooled = F.max_pool1d(residual[:, None], pool, ceil_mode=True)[:, 0]
            out = block(torch.cat([pooled, context], dim=1))
            back = out[:, :-1]
            if pool > 1:
                back = F.interpolate(
                    back[:, None], size=self.lookback, mode="linear", align_corners=False
                )[:, 0]
            residual = residual - back
            forecast = forecast + out[:, -1]
        return forecast


def _substitute(size: int, budget: int) -> nn.Sequential:
    """A classical map of `size` numbers to `size` numbers whose parameter count is the closest to
    `budget`: one full layer, or two through a narrower middle."""
    inner = max(1, round((budget - size) / (2 * size + 1)))
    full, narrow = size * (size + 1), inner * (2 * size + 1) + size
    if abs(full - budget) <= abs(narrow - budget):
        return nn.Sequential(nn.Linear(size, size), nn.Tanh())
    return nn.Sequential(nn.Linear(size, inner), nn.Tanh(), nn.Linear(inner, size), nn.Tanh())


class Hybrid(Network):
    """Encoder, a bottleneck of one angle per qubit, the variational circuit, a linear head.

    `ablation` changes only what stands between the bottleneck and the head:
    `trainable` the circuit; `frozen` the circuit at its random initial weights; `classical` a
    classical layer of about as many parameters; `no_circuit` nothing; `no_bottleneck` neither the
    bottleneck nor the circuit, so the head reads the encoder.
    """

    def __init__(
        self,
        encoder: Encoder,
        static: int,
        *,
        n_qubits: int,
        q_layers: int,
        reupload: bool,
        entanglement: Entanglement,
        ablation: Ablation,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.ablation = ablation
        self.reupload = reupload
        self.entanglement: Entanglement = entanglement
        if ablation != "no_bottleneck":
            # normalised first: an encoder whose output grows would otherwise push every angle to
            # the end of the tanh, where no gradient returns
            self.norm = nn.LayerNorm(encoder.size)
            self.bottleneck = nn.Linear(encoder.size, n_qubits)
        if ablation in ("trainable", "frozen"):
            self.weights = nn.Parameter(
                torch.rand(q_layers, n_qubits, 3) * 2.0 * math.pi,
                requires_grad=ablation == "trainable",
            )
        if ablation == "classical":
            self.substitute = _substitute(n_qubits, 3 * q_layers * n_qubits)
        width = encoder.size if ablation == "no_bottleneck" else n_qubits
        self.head = nn.Linear(width + static, 1)

    def squeeze(self, hidden: torch.Tensor) -> torch.Tensor:
        """One number in (-1, 1) a qubit."""
        return torch.tanh(self.bottleneck(self.norm(hidden)))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        hidden: torch.Tensor = self.encoder(x)
        if self.ablation == "no_bottleneck":
            return hidden
        squeezed = self.squeeze(hidden)
        if self.ablation == "classical":
            out: torch.Tensor = self.substitute(squeezed)
            return out
        if self.ablation == "no_circuit":
            return squeezed
        return circuit(
            squeezed * (math.pi / 2),
            self.weights,
            reupload=self.reupload,
            entanglement=self.entanglement,
        )

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.head(torch.cat([self.features(x), s], dim=1)).squeeze(-1)
        return out


class Variational(Network):
    """Quantum only: a data re-uploading circuit on the (already compressed) inputs and a linear
    readout of its expectations."""

    def __init__(
        self, inputs: int, *, q_layers: int, reupload: bool, entanglement: Entanglement
    ) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.rand(q_layers, inputs, 3) * 2.0 * math.pi)
        self.reupload = reupload
        self.entanglement: Entanglement = entanglement
        self.head = nn.Linear(inputs, 1)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        angles = torch.tanh(x.flatten(1)) * (math.pi / 2)
        features = circuit(
            angles, self.weights, reupload=self.reupload, entanglement=self.entanglement
        )
        out: torch.Tensor = self.head(features).squeeze(-1)
        return out


DEEP = (
    "mlp",
    "deep_mlp",
    "res_mlp",
    "rnn",
    "lstm",
    "stacked_lstm",
    "gru",
    "stacked_gru",
    "bigru",
    "cnn",
    "dilated_cnn",
    "tcn",
    "cnn_lstm",
    "cnn_gru",
    "nbeats",
    "nhits",
    "deepar",
    "patchtst",
    "tft",
    "transformer",
    "s4d",
    "ssm_selective",
)
HYBRIDS = (
    "hybrid_mlp",
    "hybrid_gru",
    "hybrid_lstm",
    "hybrid_cnn",
    "hybrid_tcn",
    "hybrid_transformer",
)
NEEDS_TARGET_HISTORY = frozenset({"nbeats", "nhits", "deepar"})


def encoder(name: str, shape: Shape, p: Params) -> Encoder:
    width, depth = int(p["width"]), int(p.get("depth", 1))
    dropout = float(p.get("dropout", 0.0))
    if name in ("mlp", "deep_mlp"):
        activation = str(p.get("activation", "gelu"))
        return MLPEncoder(shape, width, depth, dropout, activation, name == "deep_mlp")
    if name == "res_mlp":
        return ResidualMLPEncoder(shape, width, depth, dropout)
    if name in ("rnn", "lstm", "gru"):
        cell: Literal["rnn", "lstm", "gru"] = (
            "rnn" if name == "rnn" else "lstm" if name == "lstm" else "gru"
        )
        return RecurrentEncoder(shape.channels, cell, width, 1, dropout)
    if name == "stacked_lstm":
        return RecurrentEncoder(shape.channels, "lstm", width, depth, dropout)
    if name == "stacked_gru":
        return RecurrentEncoder(shape.channels, "gru", width, depth, dropout)
    if name == "bigru":
        return RecurrentEncoder(shape.channels, "gru", width, depth, dropout, bidirectional=True)
    kernel = int(p.get("kernel", 3))
    if name == "cnn":
        return ConvEncoder(shape.channels, width, depth, kernel, dropout)
    if name == "dilated_cnn":
        depth = covering_depth(depth, kernel, shape.lookback, 1)
        return DilatedEncoder(shape.channels, width, depth, kernel, dropout)
    if name == "tcn":
        depth = covering_depth(depth, kernel, shape.lookback, 2)
        return TCNEncoder(shape.channels, width, depth, kernel, dropout)
    if name == "cnn_lstm":
        return ConvRecurrentEncoder(shape.channels, "lstm", width, depth, dropout)
    if name == "cnn_gru":
        return ConvRecurrentEncoder(shape.channels, "gru", width, depth, dropout)
    heads = int(p.get("heads", 2))
    if name == "transformer":
        return TransformerEncoder(shape, width, depth, heads, dropout)
    if name == "patchtst":
        return PatchEncoder(shape, width, depth, heads, int(p.get("patch", 3)), dropout)
    if name == "tft":
        return FusionEncoder(shape, width, heads, dropout)
    if name in ("s4d", "ssm_selective"):
        return StateSpaceEncoder(shape.channels, width, depth, selective=name == "ssm_selective")
    raise ValueError(f"unknown encoder {name!r}")


def build(name: str, shape: Shape, p: Params, *, ablation: Ablation = "trainable") -> Network:
    """The network `name` with hyperparameters `p` for inputs of `shape`."""
    if name.startswith("hybrid_"):
        return Hybrid(
            encoder(name.removeprefix("hybrid_"), shape, p),
            shape.static,
            n_qubits=int(p["n_qubits"]),
            q_layers=int(p["q_layers"]),
            reupload=bool(p["reupload"]),
            entanglement=p["entanglement"],
            ablation=ablation,
        )
    if name == "vqc":
        return Variational(
            shape.lookback * shape.channels,
            q_layers=int(p["q_layers"]),
            reupload=bool(p["reupload"]),
            entanglement=p["entanglement"],
        )
    if name == "deepar":
        return DeepAR(shape, int(p["width"]), int(p.get("depth", 1)), float(p.get("dropout", 0.0)))
    if name in ("nbeats", "nhits"):
        pools = (1, 1, 1) if name == "nbeats" else (4, 2, 1)
        return BasisExpansion(
            shape, int(p["width"]), int(p.get("depth", 2)), float(p.get("dropout", 0.0)), pools
        )
    return Forecaster(encoder(name, shape, p), shape.static)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total)."""
    total = sum(p.numel() for p in model.parameters())
    return sum(p.numel() for p in model.parameters() if p.requires_grad), total
