# Online Shopping Cart Abandonment Prediction

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("cart_data.csv")

print("Dataset Preview")
print(data.head())

# Features and target
X = data.drop("cart_abandoned", axis=1)
y = data["cart_abandoned"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Detailed report
print(classification_report(y_test, y_pred))

# Example prediction
sample_user = [[10, 5, 2, 3, 1, 1]]
prediction = model.predict(sample_user)

if prediction[0] == 1:
    print("User will abandon the cart")
else:
    print("User will complete purchase")