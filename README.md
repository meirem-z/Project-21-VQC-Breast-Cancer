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





## Quantum Circuit and VQC (Member 2)

The quantum circuit is implemented in `src/quantum/vqc_circuit.py` with PennyLane:
4 qubits, angle encoding (RY), 2 variational layers (trainable RY, RZ + linear CNOT),
measurement of Pauli-Z on qubit 0 (16 trainable parameters).

### Run
```bash
pip install pennylane matplotlib numpy
python src/quantum/vqc_circuit.py
```

### Circuit diagram
![VQC circuit](docs/circuit_diagram.png)

### Circuit test results
![Test output](docs/vqc_output.png)

| Test | Result |
|---|---|
| Output range | <Z0> always in [-1, 1] |
| x = 0, theta = 0 | <Z0> = +1.0 (expected +1) |
| Parameter-shift vs finite difference | 0.500784 vs 0.500783 |
| Gradient shape | (2, 4, 2) = 16 parameters |

Full details: [docs/quantum_circuit.md](docs/quantum_circuit.md)

## 9. Project Status

- [x] Dataset loading and exploration
- [x] Stratified dataset splitting
- [x] Standardization
- [x] PCA dimensionality reduction
- [x] Angle rescaling
- [x] Classical SVM baseline
- [x] Processed dataset export
- [x] Preprocessing and SVM documentation
- [ ] Variational Quantum Classifier implementation
- [ ] Final evaluation and comparison

