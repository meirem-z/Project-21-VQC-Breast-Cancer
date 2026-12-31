# Data Preprocessing and Classical SVM

## 1. Dataset Description

The project uses the Breast Cancer Wisconsin (Diagnostic) dataset provided by Scikit-learn.

The dataset contains:
- 569 samples.
- 30 numerical features describing cell nuclei.
- 212 malignant cases (class 0).
- 357 benign cases (class 1).

The classification task is to distinguish between malignant and benign breast cancer cases.

## 2. Dataset Splitting

The dataset was divided into three subsets using stratified sampling to preserve the original class proportions:

| Subset | Number of samples | Percentage |
|---|---:|---:|
| Training | 398 | 70% |
| Validation | 85 | 15% |
| Testing | 86 | 15% |
| **Total** | **569** | **100%** |

A fixed random state was used to ensure reproducibility.

## 3. Data Preprocessing

### 3.1 Standardization

The original dataset contains features with different numerical scales. Standardization was therefore applied using Scikit-learn's `StandardScaler`.

Each feature was transformed to have approximately:
- Mean = 0
- Standard deviation = 1

The scaler was fitted only on the training data. The same transformation was then applied to the validation and test sets to prevent data leakage.

### 3.2 Principal Component Analysis (PCA)

Principal Component Analysis (PCA) was applied to reduce the original 30 features to 4 principal components.

The PCA model was fitted on the standardized training data and then used to transform the validation and test sets.

The explained variance ratios were:

- First component: 45.16%
- Second component: 19.63%
- Third component: 8.90%
- Fourth component: 6.60%

Together, the four components preserve approximately **80.28% of the original variance**.

This dimensionality reduction makes the dataset suitable for the four-qubit quantum classifier.

### 3.3 Angle Rescaling

The four PCA components were rescaled to the interval [-π, π] using Scikit-learn's `MinMaxScaler`.

The scaler was fitted on the training data and reused for the validation and test sets.

This transformation prepares the data for angle encoding in the quantum circuit, where each feature can be used as a rotation angle.

## 4. Classical SVM Baseline

A classical Support Vector Machine (SVM) was implemented using Scikit-learn to provide a baseline for comparison with the Variational Quantum Classifier (VQC).

The model used:
- Algorithm: Support Vector Machine.
- Kernel: Radial Basis Function (RBF).
- Training data: 398 samples.
- Input features: 4 PCA components.

The model was trained on the training set and initially evaluated on the validation set.

## 5. Validation Results

The SVM achieved the following validation results:

| Metric | Result |
|---|---:|
| Accuracy | 95.29% |
| F1-score (Malignant) | 93.75% |
| AUC-ROC (Malignant) | 99.59% |
| Training time | Approximately 0.002 seconds |

### 5.1 Confusion Matrix

The confusion matrix, with malignant as class 0 and benign as class 1, is:

```text
[[30  2]
 [ 2 51]]
```

Interpretation:

- 30 malignant samples were correctly classified.
- 2 malignant samples were incorrectly classified as benign.
- 2 benign samples were incorrectly classified as malignant.
- 51 benign samples were correctly classified.

The model correctly classified 81 out of 85 validation samples.

### 5.2 Test Results

The SVM reached 95.35% accuracy, 93.33% F1 and 99.42% AUC on the test set.
It correctly classified 82 of 86 samples and missed 4 of 32 malignant cases.

## 6. Exported Dataset

The processed data was saved in:

`data/processed_data.npz`

The file contains six NumPy arrays:

- `X_train` and `y_train`
- `X_val` and `y_val`
- `X_test` and `y_test`

The feature arrays contain four PCA components per sample, rescaled for quantum angle encoding.

This file allows the quantum classifier to use the same prepared dataset without repeating the preprocessing steps.

## 7. Conclusion

The preprocessing pipeline reduced the original 30 features to four principal components while preserving approximately 80.28% of the variance.

The classical RBF-SVM achieved 95.29% accuracy and 99.59% AUC-ROC on the validation set.

These results provide an initial classical reference for comparison with the Variational Quantum Classifier. Final model comparisons will be performed using the held-out test set.