# Import the necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer


# Load the Breast Cancer Wisconsin dataset
data = load_breast_cancer()

# Separate features and target
X = data.data
y = data.target

# Display basic information
print("Dataset loaded successfully!")
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])

print("\nFeature names:")
print(data.feature_names)

print("\nTarget names:")
print(data.target_names)

print("\nTarget distribution:")
print(pd.Series(y).value_counts())

# Split the dataset into training, validation and test sets

from sklearn.model_selection import train_test_split

# First split: 70% training and 30% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second split: divide the temporary data equally
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Display the sizes of the three sets
print("\nDataset splitting results:")
print("Training samples:", X_train.shape[0])
print("Validation samples:", X_val.shape[0])
print("Test samples:", X_test.shape[0])

# Display class distribution in each set
print("\nTraining class distribution:")
print(pd.Series(y_train).value_counts())

print("\nValidation class distribution:")
print(pd.Series(y_val).value_counts())

print("\nTest class distribution:")
print(pd.Series(y_test).value_counts())

# Standardize the dataset

from sklearn.preprocessing import StandardScaler

# Create the scaler
scaler = StandardScaler()

# Fit the scaler on training data and transform it
X_train_scaled = scaler.fit_transform(X_train)

# Use the same scaler to transform validation and test data
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Display the new shapes
print("\nStandardization results:")
print("Training shape:", X_train_scaled.shape)
print("Validation shape:", X_val_scaled.shape)
print("Test shape:", X_test_scaled.shape)

# Check the mean and standard deviation of training features
print("\nMean of standardized training features:")
print(np.mean(X_train_scaled, axis=0))

print("\nStandard deviation of standardized training features:")
print(np.std(X_train_scaled, axis=0))

# Apply PCA to reduce the number of features

from sklearn.decomposition import PCA

# Create PCA with 4 components
pca = PCA(n_components=4)

# Fit PCA on training data and transform it
X_train_pca = pca.fit_transform(X_train_scaled)

# Transform validation and test data
X_val_pca = pca.transform(X_val_scaled)
X_test_pca = pca.transform(X_test_scaled)

# Display the new shapes
print("\nPCA results:")
print("Training shape:", X_train_pca.shape)
print("Validation shape:", X_val_pca.shape)
print("Test shape:", X_test_pca.shape)

# Display explained variance
print("\nExplained variance ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal explained variance:")
print(sum(pca.explained_variance_ratio_) * 100, "%")

# Rescale PCA components to the range [-pi, pi]

from sklearn.preprocessing import MinMaxScaler

# Create the rescaler
rescaler = MinMaxScaler(feature_range=(-np.pi, np.pi))

# Fit on training data and transform it
X_train_final = rescaler.fit_transform(X_train_pca)

# Transform validation and test data
X_val_final = rescaler.transform(X_val_pca)
X_test_final = rescaler.transform(X_test_pca)

# Display the results
print("\nRescaling results:")
print("Training shape:", X_train_final.shape)
print("Validation shape:", X_val_final.shape)
print("Test shape:", X_test_final.shape)

print("\nMinimum values in training data:")
print(np.min(X_train_final, axis=0))

print("\nMaximum values in training data:")
print(np.max(X_train_final, axis=0))

# Train and evaluate the classical SVM model

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
import time

# Create the SVM model with an RBF kernel
svm_model = SVC(kernel="rbf")

# Measure training time
start_time = time.time()

# Train the model using the training data
svm_model.fit(X_train_final, y_train)

end_time = time.time()

svm_training_time = end_time - start_time

# Predict the validation labels
y_val_pred = svm_model.predict(X_val_final)

# Obtain decision scores for ROC-AUC
y_val_scores = svm_model.decision_function(X_val_final)

# Calculate evaluation metrics
accuracy = accuracy_score(y_val, y_val_pred)

# Label 0 represents malignant, so we use it as the positive class
f1 = f1_score(y_val, y_val_pred, pos_label=0)

# SVC decision scores are positive towards class 1 (benign)
# We reverse their direction to obtain malignant scores
# Convert labels: malignant = 1, benign = 0 for AUC calculation
y_val_malignant = (y_val == 0).astype(int)

# Calculate AUC using malignant decision scores
auc = roc_auc_score(y_val_malignant, -y_val_scores)

# Calculate the confusion matrix
cm = confusion_matrix(y_val, y_val_pred, labels=[0, 1])

# Display results
print("\nClassical SVM Results (Validation Set):")
print("Accuracy:", accuracy)
print("F1-score (Malignant):", f1)
print("AUC-ROC (Malignant):", auc)
print("Training time:", svm_training_time, "seconds")

print("\nConfusion Matrix:")
print(cm)

# Save processed data for the quantum model

np.savez(
    "data/processed_data.npz",
    X_train=X_train_final,
    X_val=X_val_final,
    X_test=X_test_final,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test
)

print("\nProcessed data saved successfully!")

# Verify the saved dataset

saved_data = np.load("data/processed_data.npz")

print("\nVerifying saved data:")

for name in saved_data.files:
    print(name, saved_data[name].shape)