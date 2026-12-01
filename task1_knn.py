
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 1. Read dataset
df = pd.read_csv("bank.csv", sep=";")

print("Dataset rows:", len(df))

# 2. Select input and target columns
numeric = ["age", "balance"]
categorical = ["job", "housing"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Train/test rows:", len(X_train), "/", len(X_test))

# 4. Preprocessing
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# 5. Create KNN Pipeline
knn = Pipeline([
    ("prepare", preprocessing),
    ("model", KNeighborsClassifier(n_neighbors=3))
])

# 6. Train model
knn.fit(X_train, y_train)

# 7. Make predictions
predicted = knn.predict(X_test)
probability = knn.predict_proba(X_test)[:, 1]

# 8. Evaluate model
print("\nKNN Classification Results")

print("Confusion Matrix:")
print(confusion_matrix(y_test, predicted))

print("Precision:", round(precision_score(y_test, predicted, zero_division=0), 3))
print("Recall:", round(recall_score(y_test, predicted, zero_division=0), 3))
print("F1-score:", round(f1_score(y_test, predicted, zero_division=0), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, probability), 3))

# 9. Explain False Positive and False Negative
print("\nExplanation:")
print("False Positive: The model predicts that a customer subscribed, but actually they did not.")
print("False Negative: The model predicts that a customer did not subscribe, but actually they did.")
