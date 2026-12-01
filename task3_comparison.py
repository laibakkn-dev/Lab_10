import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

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

# 2. Select numerical and categorical columns
numeric = ["age", "balance", "campaign", "previous"]

categorical = ["job", "education", "housing", "loan"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. Split into training (60%) and temporary (40%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# 4. Split temporary data into validation (20%) and test (20%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

# 5. Preprocessing function
def create_preprocessing():

    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

# 6. Create six candidate models
candidates = []

# KNN models
for k in [3, 5, 9]:

    model = Pipeline([
        ("prepare", create_preprocessing()),
        ("model", KNeighborsClassifier(n_neighbors=k))
    ])

    candidates.append((f"KNN (k={k})", model))

# Decision Tree models
for depth in [3, 5, 8]:

    model = Pipeline([
        ("prepare", create_preprocessing()),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    candidates.append((f"Decision Tree (depth={depth})", model))

# 7. Train and evaluate candidates on validation data
results = []

print("\nValidation Results")

for name, model in candidates:

    model.fit(X_train, y_train)

    val_predictions = model.predict(X_val)

    val_f1 = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    results.append((val_f1, name, model))

    print(name, "- Validation F1-score:", round(val_f1, 3))

# 8. Select model with highest validation F1-score
best_f1, best_name, best_model = max(
    results,
    key=lambda item: item[0]
)

print("\nSelected Classifier:", best_name)
print("Best Validation F1-score:", round(best_f1, 3))

# 9. Evaluate selected model on untouched test data
test_predictions = best_model.predict(X_test)

test_probability = best_model.predict_proba(X_test)[:, 1]

precision = precision_score(
    y_test, test_predictions, zero_division=0
)

recall = recall_score(
    y_test, test_predictions, zero_division=0
)

f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

auc = roc_auc_score(
    y_test, test_probability
)

print("\nFinal Test Results")

print("Confusion Matrix:")
cm = confusion_matrix(y_test, test_predictions)
print(cm)

print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1-score:", round(f1, 3))
print("ROC-AUC:", round(auc, 3))

# 10. Conclusion
false_negatives = cm[1][0]

print("\nConclusion:")
print(
    "False negatives represent customers who actually subscribed "
    "but were predicted as not subscribed."
)

print(
    f"The model missed {false_negatives} actual subscribers. "
    f"The recall is {recall:.3f}, which measures how many actual "
    "subscribers the model correctly identified."
)
