# Project-21-VQC-Breast-Cancer

**Project 21 — Variational Quantum Classifier for binary breast cancer classification using the Wisconsin Diagnostic dataset.**

University Ferhat Abbas Sétif 1 — Master 2 Quantum Computing — Quantum Machine Learning (2026–2027), Prof. A. Moussaoui.

## Team

| Member | Role | Name |
|---|---|---|
| Member 1 | Classical part: data preprocessing and classical SVM baseline | Zaghlaoui Meriem |
| Member 2 | Quantum part: circuit, VQC training, ablations, barren plateau, noise study | Lakehal Chaima |
| Member 3 | Comparison and validation of the quantum and classical models |Messen Yousra | 

Group leader: Lakehal Chaima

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

```
Project-21-VQC-Breast-Cancer/
│
├── data/
│   └── processed_data.npz            # preprocessed data (Member 1)
│
├── src/
│   ├── classical/
│   │   └── preprocessing.py          # preprocessing + classical baselines (Member 1)
│   ├── quantum/                      # quantum circuit and model (Member 2)
│   │   ├── vqc_circuit.py            # basic circuit and diagram
│   │   ├── vqc_model.py              # configurable model, training, metrics
│   │   └── test_model.py             # unit tests
│   ├── training/                     # experiments (Member 2)
│   │   ├── run_main.py               # main experiment (3 seeds), figures, predictions
│   │   └── run_ablations.py          # layers, entanglement, optimizer, re-uploading
│   ├── evaluation/                   # analyses (Member 2)
│   │   ├── run_barren_plateau.py     # gradient variance vs number of qubits
│   │   ├── run_noise.py              # NISQ noise and finite-shot study
│   │   └── make_summary.py           # builds results/summary.md
│   └── run_all.py                    # runs the whole quantum pipeline
│
├── results/                          # figures, JSON results, predictions of the VQC
├── docs/
│   ├── preprocessing_and_svm.md
│   ├──  quantum/ 
├    ├── quantum_circuit.md
│    ├── quantum_results_analysis.md
│    └── circuit_diagram.png
│
├── requirements.txt
└── README.md
```

## 4. Installation

```
pip install -r requirements.txt
```

The main libraries are numpy, scipy, scikit-learn, matplotlib and pennylane (exact versions in `requirements.txt`).

## 5. Data Preprocessing (Member 1)

The preprocessing pipeline consists of the following steps:

1. **Dataset splitting:** Stratified split into 70% training, 15% validation, and 15% testing.
2. **Standardization:** Features are standardized using `StandardScaler`.
3. **Dimensionality reduction:** PCA reduces the original 30 features to 4 principal components.
4. **Angle rescaling:** The four components are rescaled to the interval [-π, π] for quantum angle encoding.

The four principal components preserve approximately **80.28% of the original variance**.

To prevent data leakage, preprocessing transformations are fitted only on the training data and then applied to the validation and test sets. The rescaling uses `clip=True`, so validation and test values also stay in [-π, π].

The processed dataset is saved in `data/processed_data.npz`. It contains six arrays:

| Array | Shape | Description |
|---|---|---|
| `X_train` | (398, 4) | Training features |
| `y_train` | (398,) | Training labels |
| `X_val` | (85, 4) | Validation features |
| `y_val` | (85,) | Validation labels |
| `X_test` | (86, 4) | Test features |
| `y_test` | (86,) | Test labels |

Labels: 0 = malignant, 1 = benign.

```python
import numpy as np

data = np.load("data/processed_data.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]
```

Run the preprocessing script from the main project directory:

```
python src/classical/preprocessing.py
```

## 6. Classical SVM Baseline (Member 1)

A Support Vector Machine with an RBF kernel was implemented using Scikit-learn, trained on the training set and evaluated on the validation set.

| Metric (validation) | Result |
|---|---|
| Accuracy | 95.29% |
| F1-score (Malignant) | 93.75% |
| AUC-ROC (Malignant) | 99.59% |
| Training time | Approximately 0.002 seconds |

Confusion matrix (malignant = class 0):

```
[[30  2]
 [ 2 51]]
```

Details: `docs/preprocessing_and_svm.md`.

## 7. Quantum Part: Variational Quantum Classifier (Member 2)

A VQC implemented with PennyLane: 4 qubits, angle encoding (RY), 2 trainable layers (RY, RZ + ring of CNOT: 0-1, 1-2, 2-3, 3-0), measurement of Pauli-Z on qubit 0 (16 trainable parameters, 28 gates, depth 13). The ring closes the loop so that all four features can influence qubit 0 (a linear chain ignores features 3 and 4).

![VQC circuit](docs/quantum/circuit_diagram.png)

Run the whole quantum pipeline (tests, training, ablations, barren-plateau analysis, noise study, summary tables). Training uses the parameter-shift rule on a CPU simulator: about 6 minutes per run, about 1 hour for everything:

```
python src/run_all.py
```

Each script can also be run alone (for example `python src/quantum/test_model.py` for the 7 unit tests, or `python src/training/run_main.py`).

### Main results (test set, malignant = positive class)

| Model | Accuracy | F1 | AUC |
|---|---|---|---|
| Majority class | 0.628 | 0.000 | 0.500 |
| Classical SVM (RBF), reference values | 0.953 | 0.933 | 0.994 |
| **VQC (4 qubits, 2 layers, ring CNOT, mean ± std of 3 seeds)** | **0.892 ± 0.006** | **0.843 ± 0.007** | **0.947 ± 0.013** |

The VQC learns (about 89% test accuracy after training; before training it ranges from 51% to 80%, depending on the random angles) but does not outperform the classical SVM on this task. The final, official comparison is made by Member 3.

![Loss curve](results/fig_loss_curve.png)
![Decision boundary](results/fig_decision_boundary.png)

Full tables and analysis: `results/summary.md`, `docs/quantum/quantum_circuit.md`, `docs/quantum/quantum_results_analysis.md`.

## 8. Project Status

- [x] Dataset loading and exploration
- [x] Stratified dataset splitting
- [x] Standardization, PCA, angle rescaling
- [x] Classical SVM baseline
- [x] Processed dataset export
- [x] Preprocessing and SVM documentation
- [x] Variational Quantum Classifier implementation and training
- [x] Ablations, barren-plateau analysis, noise study
- [ ] Final comparison and validation (quantum vs classical, on the test set)
- [ ] Final report (15-20 pages), technical documentation (8-12 pages)
- [ ] Defense slides and demo video

## 9. Tools Used

Parts of the quantum code and documentation were developed with the help of an AI assistant (Claude, Anthropic). The circuit structure follows the project booklet and the PennyLane documentation. Member 2 is responsible for the quantum part and verified its results.
