# Train and save the machine learning model
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle
import os

# Get the directory where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "cart_data.csv")
model_path = os.path.join(script_dir, "model.pkl")

# Load dataset
data = pd.read_csv(csv_path)
print("✓ Dataset loaded successfully")

# Features and target
X = data.drop("cart_abandoned", axis=1)
y = data["cart_abandoned"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"✓ Model trained with accuracy: {accuracy:.4f}")

# Save model
with open(model_path, 'wb') as f:
    pickle.dump(model, f)
print(f"✓ Model saved to {model_path}")

# Save feature names
feature_names = list(X.columns)
feature_path = os.path.join(script_dir, "features.pkl")
with open(feature_path, 'wb') as f:
    pickle.dump(feature_names, f)
print(f"✓ Features saved")

print("\nModel Statistics:")
print(f"  Accuracy: {accuracy*100:.2f}%")
print(f"  Confusion Matrix: {cm}")
print(f"  Features: {feature_names}")
