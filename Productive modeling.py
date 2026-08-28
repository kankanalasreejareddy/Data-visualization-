# Predictive Modeling Using Machine Learning
# Algorithm: Random Forest Classifier

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

# --------------------------------------------------
# 1. Create Sample Dataset
# --------------------------------------------------

data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                    2, 3, 4, 5, 6, 7, 8, 9, 1, 4],
    "Attendance": [55, 60, 65, 70, 75, 80, 85, 90, 92, 95,
                   58, 67, 72, 78, 82, 87, 91, 94, 50, 73],
    "Previous_Score": [40, 45, 50, 55, 60, 65, 70, 75, 80, 85,
                       42, 48, 57, 62, 68, 72, 78, 83, 35, 58],
    "Result": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
               0, 0, 0, 1, 1, 1, 1, 1, 0, 0]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

# --------------------------------------------------
# 2. Separate Features and Target
# --------------------------------------------------

X = df[["Study_Hours", "Attendance", "Previous_Score"]]
y = df["Result"]

# --------------------------------------------------
# 3. Split Dataset into Training and Testing
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# 4. Create Random Forest Model
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# --------------------------------------------------
# 5. Make Predictions
# --------------------------------------------------

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 6. Model Accuracy
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --------------------------------------------------
# 7. Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fail", "Pass"]
)

disp.plot()
plt.title("Confusion Matrix - Random Forest")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 8. ROC Curve
# --------------------------------------------------

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {roc_auc:.2f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Guess"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 9. Feature Importance
# --------------------------------------------------

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(7, 5))

importance.plot(kind="bar")

plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 10. Predict New Student Result
# --------------------------------------------------

new_student = [[7, 88, 75]]

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("\nPrediction for New Student: PASS")
else:
    print("\nPrediction for New Student: FAIL")
