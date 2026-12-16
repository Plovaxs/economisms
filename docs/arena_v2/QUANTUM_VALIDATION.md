# Model arena v2: is the quantum part right?

Numbers from [results/verification.json](results/verification.json), produced by
[verification.py](../../src/prometheus/arena/v2/verification.py). The circuit is an exact state-vector simulation: no
shots, no hardware noise, no quantum hardware.

## Conventions

| Item | Choice |
| --- | --- |
| Wire order | wire 0 is the most significant bit of the basis index (PennyLane's convention) |
| Initial state | \|0…0⟩ |
| Data embedding | RX(angle) on each wire, angle = π/2 · tanh(projection) |
| Trainable gate | RZ(ω)·RY(θ)·RZ(φ) on each wire (PennyLane's `Rot(φ, θ, ω)`) |
| Entangler | CNOTs: a line, a ring with range `layer % (n-1) + 1`, or every pair |
| Re-uploading | the embedding repeated before every layer, or once |
| Measurement | ⟨Z⟩ on every wire |
| Precision | complex64 in training; complex128 in these checks |

## Against an independent implementation

216 cases: 2, 4, 6 and 8 qubits; 1, 2 and 4 layers; three entanglement patterns; with and without re-uploading; three
random draws of angles and weights each.

| Check | Largest absolute error |
| --- | --- |
| Our ⟨Z⟩ against the same gates written in PennyLane (`default.qubit`) | 1.3 × 10⁻¹⁵ |
| Ring, no re-uploading, against PennyLane's `AngleEmbedding` + `StronglyEntanglingLayers` | 7.8 × 10⁻¹⁶ |
| Norm of the state, ⟨ψ\|ψ⟩ = 1 | 2.3 × 10⁻¹⁵ |
| Expectations beyond [-1, 1] | 0 |

## Gradients

- The circuit's gradients by backpropagation agree with the parameter-shift rule to 1.1 × 10⁻¹⁵.
- Every hybrid network's gradients, encoder included, agree with central finite differences
  (error relative to 1 + |gradient| below 10⁻⁹): gradient flows through the circuit into the classical layers before it.
- Each hybrid fits 16 random targets to a mean squared error below 0.001, and the circuit-only model to 0.005.

## Where the hybrid was broken, and the fix

On the seasonal positive control the hybrid transformer scored 1.26 of the variance (worse than forecasting the mean)
while the same transformer without the circuit scored 0.48. The encoder's output grew during the first three epochs
until **every** angle sat at the end of the `tanh`: the forecast was constant and no gradient returned. The cause was a
pre-norm transformer with no final normalisation, feeding a `tanh`. The second arena adds the final normalisation and
normalises the encoding in front of every hybrid's projection; the control then gives 0.48. All gradient checks passed
while this defect was present, which is why the controls are part of verification.

The first arena's hybrids use an MLP and a GRU encoder with a `tanh` before the circuit. A GRU state is bounded, and the
first arena's code is unchanged.

## What these checks do not show

That the circuit is correct says nothing about whether it helps. That question is answered by the ablations in
[RESULTS_AND_LIMITATIONS.md](RESULTS_AND_LIMITATIONS.md): the circuit trained, frozen at random angles, replaced by a
classical layer of about the same size, or removed. A state vector of at most 8 qubits is trivially simulable, so no
result here can show a computational advantage.
