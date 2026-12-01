import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Read dataset
df = pd.read_csv("bank.csv", sep=";")

# Select features
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Dataset rows:", len(df))
print("Train/test rows:", len(X_train), "/", len(X_test))

# Preprocessing
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# Store results for comparison
results = []

# Train Decision Trees with depth 4 and 8
for depth in [4, 8]:

    tree = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    # Train model
    tree.fit(X_train, y_train)

    # Predictions
    predicted = tree.predict(X_test)
    probability = tree.predict_proba(X_test)[:, 1]

    # Calculate metrics
    precision = precision_score(y_test, predicted, zero_division=0)
    recall = recall_score(y_test, predicted, zero_division=0)
    f1 = f1_score(y_test, predicted, zero_division=0)
    auc = roc_auc_score(y_test, probability)

    results.append((depth, f1, auc))

    print("\nDecision Tree - Depth", depth)

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predicted))

    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1-score:", round(f1, 3))
    print("ROC-AUC:", round(auc, 3))

# Comparison table
print("\nComparison Table")
print("Depth | F1-score | ROC-AUC")

for depth, f1, auc in results:
    print(depth, "|", round(f1, 3), "|", round(auc, 3))

# Find better depth using test F1 as required by lab
best = max(results, key=lambda item: item[1])

print(
    "\nDepth", best[0],
    "has the better test F1-score of", round(best[1], 3)
)