
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.utils import to_categorical

# Create folders
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("=" * 55)
print("MULTICLASS FLOWER CLASSIFICATION USING ANN")
print("=" * 55)

# 1. Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target
class_names = iris.target_names

print("\nDataset loaded successfully!")
print("Dataset shape:", X.shape)
print("Features:", iris.feature_names)
print("Classes:", class_names)

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Standardize features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. One-hot encode target labels
y_train_encoded = to_categorical(y_train, num_classes=3)
y_test_encoded = to_categorical(y_test, num_classes=3)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 5. Build ANN model
model = Sequential([
    Input(shape=(4,)),
    Dense(16, activation="relu"),
    Dense(8, activation="relu"),
    Dense(3, activation="softmax")
])

# 6. Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nANN Model Summary:")
model.summary()

# 7. Train model
print("\nTraining ANN model...")

history = model.fit(
    X_train,
    y_train_encoded,
    validation_split=0.2,
    epochs=100,
    batch_size=8,
    verbose=1
)

# 8. Evaluate model
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test_encoded,
    verbose=0
)

# 9. Generate predictions
y_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 55)
print("MODEL EVALUATION")
print("=" * 55)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# 10. Classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open("outputs/classification_report.txt", "w") as f:
    f.write(report)

# 11. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Iris Flower Classification - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=300)
plt.close()

# 12. Accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("ANN Accuracy over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/accuracy_graph.png", dpi=300)
plt.close()

# 13. Loss graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("ANN Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Categorical Crossentropy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/loss_graph.png", dpi=300)
plt.close()

# 14. Save sample predictions
results = pd.DataFrame({
    "Actual Species": [class_names[i] for i in y_test],
    "Predicted Species": [class_names[i] for i in y_pred],
    "Correct": y_test == y_pred
})

results.to_csv("outputs/sample_predictions.csv", index=False)

print("\nSample Predictions:")
print(results.head(10).to_string(index=False))

# 15. Save metrics
with open("outputs/metrics.txt", "w") as f:
    f.write("MULTICLASS FLOWER CLASSIFICATION RESULTS\n")
    f.write("=" * 45 + "\n")
    f.write(f"Test Loss: {test_loss:.4f}\n")
    f.write(f"Test Accuracy: {test_accuracy * 100:.2f}%\n")

    f.write("\nConfusion Matrix:\n")
    f.write(str(cm))

# 16. Save model and scaler
model.save("models/iris_ann_model.keras")
import joblib
joblib.dump(scaler, "models/standard_scaler.pkl")

print("\nModel and scaler saved successfully!")

print("\nGenerated output files:")
for filename in os.listdir("outputs"):
    print("-", filename)

print("\nEXPERIMENT 4 COMPLETED SUCCESSFULLY!")
