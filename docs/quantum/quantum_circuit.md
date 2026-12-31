# Quantum Circuit and VQC Design

**Author:** Member 2 (Quantum Circuit & VQC) | **Project 21:** Variational Quantum Classifier for Breast Cancer

## 1. Overview

The Variational Quantum Classifier (VQC) is a parameterized quantum circuit trained with a classical optimizer. It is implemented with PennyLane in `src/quantum/vqc_circuit.py` (basic circuit) and `src/quantum/vqc_model.py` (configurable version used for training and experiments).

| Element | Choice |
|---|---|
| Framework | PennyLane, device `default.qubit` |
| Qubits | 4 (one per PCA component) |
| Encoding | Angle encoding with `RY(x_i)` |
| Ansatz | 2 layers of trainable `RY`, `RZ` followed by a ring of `CNOT` (0-1, 1-2, 2-3, 3-0) |
| Trainable parameters | 2 layers x 4 qubits x 2 = **16** |
| Observable | Pauli-Z on qubit 0 |
| Gradient method | Parameter-shift rule |

## 2. Circuit Diagram

![VQC circuit](circuit_diagram.png)

Text version (`qml.draw`, example parameter values):

```
0: --RY(x1)--RY--RZ--o-------X--RY--RZ--o-------X--| <Z>
1: --RY(x2)--RY--RZ--X--o----|--RY--RZ--X--o----|--|
2: --RY(x3)--RY--RZ-----X--o-|--RY--RZ-----X--o-|--|
3: --RY(x4)--RY--RZ--------X--o--RY--RZ--------X--o--|
```

## 3. Mathematical Description of the Gates

**Rotation about Y** (encoding and trainable gate): R_y(θ) = exp(-iθY/2) = [[cos(θ/2), -sin(θ/2)], [sin(θ/2), cos(θ/2)]]

**Rotation about Z** (trainable phase gate): R_z(θ) = exp(-iθZ/2) = diag(e^{-iθ/2}, e^{iθ/2})

**CNOT:** flips the target qubit if the control qubit is |1>, i.e. CNOT|a,b> = |a, a XOR b>. It creates entanglement between qubits.

**Step 1, angle encoding.** Each feature x_i in [-π, π] becomes a rotation angle: |ψ(x)> = ⊗_{i=1..4} R_y(x_i)|0>

**Step 2, variational layer l (l = 1, 2).**
U_l(θ_l) = [CNOT_{3→0} · CNOT_{2→3} · CNOT_{1→2} · CNOT_{0→1}] · ⊗_i [R_z(θ_{l,i,1}) · R_y(θ_{l,i,0})]

**Step 3, full circuit and prediction.** U(θ) = U_2(θ_2) · U_1(θ_1), and

ŷ(x) = <ψ(x)| U†(θ) Z_0 U(θ) |ψ(x)> in [-1, +1].

The predicted class is sign(ŷ(x)): +1 = benign, -1 = malignant.

**Training signal.** The loss is the mean squared error L(θ) = (1/m) Σ (ŷ_θ(x_i) - y_i)². The gradient is obtained with the parameter-shift rule:

∂L/∂θ_j = [L(θ_j + π/2) - L(θ_j - π/2)] / 2

## 4. Design Choices

- **Angle encoding with RY:** cheap (4 gates), suited to continuous features, compatible with data rescaled to [-π, π].
- **RY + RZ trainable gates:** together they give a general single-qubit rotation (RY alone keeps the state in the real XZ plane of the Bloch sphere).
- **Ring entanglement (why not a linear chain):** the observable is Z on qubit 0. With a linear chain 0→1→2→3, qubit 0 is only ever a *control*, and in 2 layers the information of qubits 3 and 4 (features x3 and x4) cannot reach qubit 0. We verified numerically that, with the linear chain, perturbing x3 or x4 changed the output by exactly 0.0, so the model silently ignored two of the four features. The closing CNOT 3→0 (also present in the booklet's code skeleton) lets all four features influence the output (unit test 7 in `test_model.py`).
- **Measuring one qubit (local cost):** the project specification asks for Z on qubit 0, and local costs are less affected by barren plateaus than global ones.
- **Shallow depth (2 layers):** suited to the NISQ era.

## 5. Circuit Specifications

| Property | Value |
|---|---|
| Total gates | 28 (12 RY, 8 RZ, 8 CNOT) |
| Circuit depth | 13 |
| Trainable parameters | 16 (shape `(2, 4, 2)`) |
| Measurements | 1 (`expval` of PauliZ on wire 0) |

## 6. Correctness Tests (`python src/quantum/test_model.py`)

| # | Test | Result |
|---|---|---|
| 1 | Data has 4 features, labels in {0, 1} | OK |
| 2 | Batched model equals `vqc_circuit.vqc` on 10 samples | OK |
| 3 | Outputs <Z0> always in [-1, 1] | OK |
| 4 | Number of CNOTs for linear / ring / all-to-all = 3 / 4 / 6 | OK |
| 5 | Parameter-shift gradient equals backprop gradient | OK |
| 6 | x = 0 and θ = 0 gives <Z0> = +1 | OK |
| 7 | Each of the 4 features changes the output | OK |

## 7. Data Interface

- Features: 4 PCA components, rescaled to [-π, π] with a `MinMaxScaler` fitted on the training set (with `clip=True`, so validation and test values also stay in [-π, π]).
- Labels in `processed_data.npz` are {0, 1} (0 = malignant, 1 = benign), converted to {-1, +1} with `y = 2*y - 1` for training.
- Trained results: see `results/summary.md` and `docs/quantum/quantum_results_analysis.md`.
