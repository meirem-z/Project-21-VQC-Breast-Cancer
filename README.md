# Project-21-VQC-Breast-Cancer

**Project 21 — Variational Quantum Classifier for binary breast cancer classification using the Wisconsin Diagnostic dataset.**

## 1. Project Overview

The objective of this project is to develop a Variational Quantum Classifier (VQC) for binary breast cancer classification.

We use the Breast Cancer Wisconsin (Diagnostic) dataset to classify tumors as:
- Malignant (class 0)
- Benign (class 1)

A classical Support Vector Machine (SVM) is also implemented as a baseline to compare its performance with the quantum model.

## 2. Dataset

The dataset is provided by Scikit-learn through `sklearn.datasets.load_breast_cancer()`.

It contains:
- 569 samples.
- 30 numerical features.
- 212 malignant samples.
- 357 benign samples.

## 3. Project Structure

```text
Project-21-VQC-Breast-Cancer/
│
├── data/
│   └── processed_data.npz
│
├── src/
│   └── preprocessing.py
│
├── docs/
│   └── preprocessing_and_svm.md
│
├── notebooks/
│
└── README.md
```

## 4. Data Preprocessing

The preprocessing pipeline consists of the following steps:

1. **Dataset splitting:** Stratified split into 70% training, 15% validation, and 15% testing.
2. **Standardization:** Features are standardized using `StandardScaler`.
3. **Dimensionality reduction:** PCA reduces the original 30 features to 4 principal components.
4. **Angle rescaling:** The four components are rescaled to the interval [-π, π] for quantum angle encoding.

The four principal components preserve approximately **80.28% of the original variance**.

To prevent data leakage, preprocessing transformations are fitted only on the training data and then applied to the validation and test sets.

## 5. Processed Dataset

The processed dataset is saved in:

`data/processed_data.npz`

It contains six arrays:

| Array | Shape | Description |
|---|---|---|
| `X_train` | (398, 4) | Training features |
| `y_train` | (398,) | Training labels |
| `X_val` | (85, 4) | Validation features |
| `y_val` | (85,) | Validation labels |
| `X_test` | (86, 4) | Test features |
| `y_test` | (86,) | Test labels |

### Loading the Dataset

Use the following Python code to load the processed data:

```python
import numpy as np

data = np.load("data/processed_data.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]
```

## 6. Classical SVM Baseline

A Support Vector Machine with an RBF (Radial Basis Function) kernel was implemented using Scikit-learn.

The model was trained using the training set and evaluated on the validation set.

### Validation Results

| Metric | Result |
|---|---:|
| Accuracy | 95.29% |
| F1-score (Malignant) | 93.75% |
| AUC-ROC (Malignant) | 99.59% |
| Training time | Approximately 0.002 seconds |

The confusion matrix is:

```text
[[30  2]
 [ 2 51]]
```

The model correctly classified 81 out of 85 validation samples.

**Note:** These are preliminary validation results. Final evaluation on the held-out test set will be performed when comparing the classical and quantum models.

## 7. Installation and Execution

### Requirements

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib scikit-learn
```

### Run the preprocessing script

From the main project directory, execute:

```bash
python src/preprocessing.py
```

This script loads the dataset, performs preprocessing, trains the classical SVM, calculates validation metrics, and saves the processed dataset.

## 8. Documentation

Additional information about dataset preparation and the classical SVM implementation is available in:

`docs/preprocessing_and_svm.md`





# Quantum Circuit and VQC Design

**Author:** Member 2 (Quantum Circuit & VQC) | **Project 21:** Variational Quantum Classifier for Breast Cancer

## 1. Overview

The Variational Quantum Classifier (VQC) is a parameterized quantum circuit trained with a classical optimizer. It is implemented with PennyLane in `src/quantum/vqc_circuit.py`.

| Element | Choice |
|---|---|
| Framework | PennyLane, device `default.qubit` |
| Qubits | 4 (one per PCA component) |
| Encoding | Angle encoding with `RY(x_i)` |
| Ansatz | 2 layers of trainable `RY`, `RZ` followed by linear `CNOT` |
| Trainable parameters | 2 layers x 4 qubits x 2 = **16** |
| Observable | Pauli-Z on qubit 0 |
| Gradient method | Parameter-shift rule |

## 2. Circuit Diagram

![VQC circuit](circuit_diagram.png)

Text version (rendered by `qml.draw`, parameters shown are example values):

```text
0: --RY(x1)--RY(t)--RZ(t)--o--RY(t)--RZ(t)-----------o-------------| <Z>
1: --RY(x2)--RY(t)--RZ(t)--X--o-------RY(t)--RZ(t)---X-------o-----|
2: --RY(x3)--RY(t)--RZ(t)-----X-------o-------RY(t)--RZ(t)---X---o-|
3: --RY(x4)--RY(t)--RZ(t)---------------X-------RY(t)--RZ(t)--------X-|
```

## 3. Mathematical Description of the Gates

**Rotation about Y.** Used for encoding and as a trainable gate:

R_y(θ) = exp(-iθY/2) = [[cos(θ/2), -sin(θ/2)], [sin(θ/2), cos(θ/2)]]

**Rotation about Z.** Trainable phase gate:

R_z(θ) = exp(-iθZ/2) = diag(e^{-iθ/2}, e^{iθ/2})

**CNOT.** Flips the target qubit if the control qubit is |1>. It creates entanglement between qubits, which allows the circuit to model correlations between the 4 PCA features:

CNOT|a,b> = |a, a XOR b>

**Step 1: Angle encoding.** Each feature x_i in [-π, π] becomes a rotation angle:

|ψ(x)> = U_φ(x)|0000> = ⊗_{i=1..4} R_y(x_i)|0>

**Step 2: Variational layer l (l = 1, 2).**

U_l(θ_l) = [CNOT_{23} · CNOT_{12} · CNOT_{01}] · ⊗_i [R_z(θ_{l,i,1}) · R_y(θ_{l,i,0})]

**Step 3: Full circuit and prediction.**

U(θ) = U_2(θ_2) · U_1(θ_1)

ŷ(x) = <ψ(x)| U†(θ) Z_0 U(θ) |ψ(x)> ∈ [-1, +1]

The predicted class is sign(ŷ(x)), with labels in {-1, +1}.

**Training signal.** The loss is the mean squared error L(θ) = (1/m) Σ (ŷ_θ(x_i) - y_i)². The gradient with respect to each parameter is obtained with the parameter-shift rule:

∂L/∂θ_j = [L(θ_j + π/2) - L(θ_j - π/2)] / 2

## 4. Design Choices

- **Angle encoding with RY:** cheap (only 4 gates), suited to continuous features, and compatible with the preprocessing rescaled to [-π, π].
- **RY + RZ trainable gates:** together they allow general single-qubit rotations (RY alone would limit the state to the real XZ plane of the Bloch sphere).
- **Linear CNOT entanglement:** minimal entanglement with only 3 CNOTs per layer, which keeps the circuit shallow (barren plateau mitigation).
- **Measuring one qubit (local cost):** also helps against barren plateaus compared with measuring all qubits.
- **Shallow depth (2 layers):** suited to the NISQ era.

## 5. Circuit Specifications

| Property | Value |
|---|---|
| Total gates | 26 (12 RY, 8 RZ, 6 CNOT) |
| Circuit depth | 10 |
| Trainable parameters | 16 (shape `(2, 4, 2)`) |
| Measurements | 1 (`expval` of PauliZ on wire 0) |

## 6. Circuit Test Results

All tests were run with `python src/quantum/vqc_circuit.py` and `python src/quantum/test_on_real_data.py`.

### 6.1 Correctness checks

| Test | Result |
|---|---|
| Output range on random inputs | <Z0> always in [-1, 1] |
| x = 0 and θ = 0 (state stays |0000>) | <Z0> = +1.0 (expected +1) |
| Parameter-shift gradient vs finite difference | 0.500784 vs 0.500783 (match) |
| Gradient shape | (2, 4, 2), one value per parameter |

### 6.2 Test on the real preprocessed data (`X_test`, 86 samples)

The circuit was run with random initial parameters (seed 42), **before any training**.

| Quantity | Value |
|---|---|
| Input shape | (86, 4) |
| <Z0> range | -0.725 to +0.709 |
| Mean <Z0> | -0.357 |
| Predicted +1 / -1 | 12 / 74 |
| Accuracy with random parameters | 27.91% |

The accuracy is low and biased toward class -1, as expected: the parameters are random and not yet trained. This test only confirms that the circuit accepts the real data and returns valid outputs. The trained performance is reported in the training and evaluation section.

## 7. Notes on the Data Interface

- Features: 4 PCA components, rescaled to [-π, π] with a `MinMaxScaler` fitted on the training set.
- Validation and test values can slightly exceed [-π, π] (observed range for `X_test`: -5.6 to 4.6) because the scaler is fitted on the training set only, which avoids data leakage. Since `RY` is periodic, the circuit still runs correctly.
- Labels in `processed_data.npz` are {0, 1} (0 = malignant, 1 = benign). They are converted to {-1, +1} with `y = 2*y - 1` before training.

## 8. How to Run

```bash
pip install pennylane matplotlib numpy
python src/quantum/vqc_circuit.py
python src/quantum/test_on_real_data.py data/processed_data.npz
```

## 9. Project Status

- [x] Dataset loading and exploration
- [x] Stratified dataset splitting
- [x] Standardization
- [x] PCA dimensionality reduction
- [x] Angle rescaling
- [x] Classical SVM baseline
- [x] Processed dataset export
- [x] Preprocessing and SVM documentation
- [x] Variational Quantum Classifier implementation
- [x] Final evaluation and comparison

