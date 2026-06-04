import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    accuracy_score,
)


# ---------------------------
# Load Dataset
# ---------------------------
df = pd.read_csv("Housing.csv")

# ---------------------------
# Encode Categorical Columns
# ---------------------------
le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

# ---------------------------
# Create Binary Target
# Houses above median price = Expensive (1)
# Houses below or equal median price = Affordable (0)
# ---------------------------
median_price = df["price"].median()
df["Expensive_House"] = (df["price"] > median_price).astype(int)

# ---------------------------
# Features and Target
# ---------------------------
X = df.drop(["price", "Expensive_House"], axis=1)
y = df["Expensive_House"]

# ---------------------------
# Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# ---------------------------
# Feature Scaling
# ---------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------
# Logistic Regression Model
# ---------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------------------
# Predictions
# ---------------------------
y_pred = model.predict(X_test)

# Probability Scores
y_prob = model.predict_proba(X_test)[:, 1]

# ---------------------------
# Evaluation
# ---------------------------
print("Median price:", median_price)
print("Class distribution (0=Affordable, 1=Expensive):")
print(y.value_counts().sort_index())
print()

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob))

# ---------------------------
# Threshold Tuning Example
# ---------------------------
custom_threshold = 0.7
y_pred_custom = (y_prob > custom_threshold).astype(int)
print(f"\nCustom Threshold = {custom_threshold}")
print("Precision:", precision_score(y_test, y_pred_custom, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred_custom, zero_division=0))

# ---------------------------
# Confusion Matrix
# ---------------------------
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# ---------------------------
# ROC Curve
# ---------------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label="Logistic Regression")
plt.plot([0, 1], [0, 1], "--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()
