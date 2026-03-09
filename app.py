# Online Shopping Cart Abandonment Prediction
# This script predicts whether a customer will abandon their shopping cart

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

warnings.filterwarnings('ignore')

# Get the directory where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Construct the path to the CSV file
csv_path = os.path.join(script_dir, "cart_data.csv")

# Check if file exists
if not os.path.exists(csv_path):
    print(f"Error: {csv_path} not found!")
    print(f"Looking for file in: {script_dir}")
    exit(1)

# Load dataset
try:
    data = pd.read_csv(csv_path)
    print(f"✓ Successfully loaded data from {csv_path}")
except Exception as e:
    print(f"Error reading CSV file: {e}")
    exit(1)

print("\n" + "="*60)
print("DATASET PREVIEW")
print("="*60)
print(data.head(10))
print(f"\nDataset shape: {data.shape}")
print(f"Column names: {list(data.columns)}")
print(f"Data types:\n{data.dtypes}")
print(f"\nMissing values:\n{data.isnull().sum()}")

# Features and target
X = data.drop("cart_abandoned", axis=1)
y = data["cart_abandoned"]

print("\n" + "="*60)
print("CLASS DISTRIBUTION")
print("="*60)
print(y.value_counts())
print(f"Abandoned (1): {(y == 1).sum()} | Not Abandoned (0): {(y == 0).sum()}")

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTrain set size: {X_train.shape[0]} | Test set size: {X_test.shape[0]}")

# Model
print("\n" + "="*60)
print("MODEL TRAINING")
print("="*60)
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
print("✓ Model trained successfully")

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\n" + "="*60)
print("MODEL PERFORMANCE")
print("="*60)
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
            xticklabels=['Not Abandoned', 'Abandoned'],
            yticklabels=['Not Abandoned', 'Abandoned'])
plt.title("Confusion Matrix - Cart Abandonment Prediction")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig(os.path.join(script_dir, "confusion_matrix.png"), dpi=300, bbox_inches='tight')
print("✓ Confusion matrix saved to confusion_matrix.png")
plt.close()

# Detailed report
print("\n" + "="*60)
print("CLASSIFICATION REPORT")
print("="*60)
report = classification_report(y_test, y_pred, 
                               target_names=['Not Abandoned', 'Abandoned'])
print(report)

# Feature importance
print("\n" + "="*60)
print("FEATURE COEFFICIENTS")
print("="*60)
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
}).sort_values('Coefficient', ascending=False)
print(feature_importance)

# Example predictions
print("\n" + "="*60)
print("EXAMPLE PREDICTIONS")
print("="*60)

examples = [
    [10, 1, 500, 1, 0, 1],      # Low engagement - likely to abandon
    [60, 8, 2000, 3, 1, 10],    # High engagement - likely to complete
    [25, 3, 800, 2, 1, 3],      # Medium engagement
]

feature_names = list(X.columns)

for i, sample in enumerate(examples, 1):
    prediction = model.predict([sample])[0]
    probability = model.predict_proba([sample])[0]
    
    print(f"\nExample {i}:")
    for j, feature in enumerate(feature_names):
        print(f"  {feature}: {sample[j]}")
    
    result = "WILL ABANDON" if prediction == 1 else "WILL COMPLETE"
    prob_abandon = probability[1] * 100
    prob_complete = probability[0] * 100
    
    print(f"  → Prediction: {result}")
    print(f"    Probability of abandoning: {prob_abandon:.2f}%")
    print(f"    Probability of completing: {prob_complete:.2f}%")

print("\n" + "="*60)
print("✓ MODEL COMPLETE")
print("="*60)
