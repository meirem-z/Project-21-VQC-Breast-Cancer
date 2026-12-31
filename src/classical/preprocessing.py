"""Member 1: data preprocessing and classical baselines (Project 21)."""
import os
import time

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

# 1. Load the dataset (labels: 0 = malignant, 1 = benign)
data = load_breast_cancer()
X, y = data.data, data.target
print("Samples:", X.shape[0], "| Features:", X.shape[1])
print("Target names:", data.target_names)
print("Class counts (malignant, benign):", np.bincount(y))

# 2. Split: 70% train, 15% validation, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

for name, labels in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:
    print(f"{name}: {len(labels)} samples, malignant={sum(labels == 0)}, benign={sum(labels == 1)}")

# 3. Standardize (fit on training data only)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# 4. PCA to 4 components
pca = PCA(n_components=4)
X_train_pca = pca.fit_transform(X_train_scaled)
X_val_pca = pca.transform(X_val_scaled)
X_test_pca = pca.transform(X_test_scaled)
print("\nExplained variance ratio:", pca.explained_variance_ratio_)
print("Total explained variance:", pca.explained_variance_ratio_.sum() * 100, "%")

# 5. Rescale to [-pi, pi]; clip so validation/test values stay in range
rescaler = MinMaxScaler(feature_range=(-np.pi, np.pi), clip=True)
X_train_final = rescaler.fit_transform(X_train_pca)
X_val_final = rescaler.transform(X_val_pca)
X_test_final = rescaler.transform(X_test_pca)

# 6. Train the baselines
dummy = DummyClassifier(strategy="most_frequent").fit(X_train_final, y_train)

svm_model = SVC(kernel="rbf")
start = time.perf_counter()
svm_model.fit(X_train_final, y_train)
svm_training_time = time.perf_counter() - start


# 7. Evaluate (malignant is the positive class)
def evaluate(name, model, X_data, y_true, split):
    """Print accuracy, F1, AUC and confusion matrix (malignant = positive)."""
    pred = model.predict(X_data)
    if isinstance(model, SVC):
        score = -model.decision_function(X_data)
    else:
        score = model.predict_proba(X_data)[:, 0]
    print(f"\n{name} - {split}")
    print("Accuracy:", accuracy_score(y_true, pred))
    print("F1 (malignant):", f1_score(y_true, pred, pos_label=0, zero_division=0))
    print("AUC:", roc_auc_score(y_true == 0, score))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, pred, labels=[0, 1]))


for name, model in [("Majority class", dummy), ("SVM (RBF)", svm_model)]:
    evaluate(name, model, X_val_final, y_val, "VALIDATION")
    evaluate(name, model, X_test_final, y_test, "TEST")
print("\nSVM training time:", svm_training_time, "seconds")

# 8. Save the processed data for the quantum model
os.makedirs("data", exist_ok=True)
np.savez("data/processed_data.npz",
         X_train=X_train_final, X_val=X_val_final, X_test=X_test_final,
         y_train=y_train, y_val=y_val, y_test=y_test)
print("\nSaved data/processed_data.npz")