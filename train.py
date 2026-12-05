
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# --------------------------------
# 1. LOAD DATASET
# --------------------------------

df = pd.read_csv("set4_air_quality.csv")

print("First 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

# --------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# --------------------------------

os.makedirs("reports", exist_ok=True)

sns.countplot(data=df, x="air_quality")
plt.title("Air Quality Distribution")
plt.savefig("reports/air_quality_distribution.png")
plt.show()
plt.close()

sns.boxplot(data=df, x="air_quality", y="pm25")
plt.title("PM2.5 vs Air Quality")
plt.savefig("reports/pm25_vs_air_quality.png")
plt.show()
plt.close()

# --------------------------------
# 3. DATA PREPROCESSING
# --------------------------------

df = df.drop_duplicates()

X = df.drop("air_quality", axis=1)
y = df["air_quality"].astype(str).str.strip().str.lower()

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------
# 4. DEFINE MODELS
# --------------------------------

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=6,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

# --------------------------------
# 5. MLflow EXPERIMENT
# --------------------------------

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Air_Quality_Classification")

results = []
best_model = None
best_score = -1
best_model_name = ""

# --------------------------------
# 6. MODEL TRAINING AND EVALUATION
# --------------------------------

for name, classifier in models.items():

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    print("\nModel:", name)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    # Confusion Matrix
    cm = confusion_matrix(
        y_test, y_pred,
        labels=["good", "moderate", "poor"]
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["good", "moderate", "poor"],
        yticklabels=["good", "moderate", "poor"]
    )

    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(
        "reports/" + name.lower().replace(" ", "_") + "_confusion_matrix.png"
    )
    plt.show()
    plt.close()

    # --------------------------------
    # 7. LOG RESULTS IN MLFLOW
    # --------------------------------

    with mlflow.start_run(run_name=name):

        mlflow.log_param("model", name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        mlflow.log_metrics({
            "accuracy": accuracy,
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": f1
        })

        mlflow.sklearn.log_model(
    model,
    artifact_path="model",
    skops_trusted_types=[
        "numpy.dtype",
        "sklearn.tree._tree.Tree"
    ]
)

        mlflow.log_artifact(
            "reports/" + name.lower().replace(" ", "_")
            + "_confusion_matrix.png"
        )

    results.append((name, accuracy, precision, recall, f1))

    # Select best model using Macro F1
    if f1 > best_score:
        best_score = f1
        best_model = model
        best_model_name = name

# --------------------------------
# 8. DISPLAY MODEL COMPARISON
# --------------------------------

print("\nMODEL COMPARISON")

for result in results:
    print(result)

print("\nBest Model:", best_model_name)
print("Best Macro F1:", best_score)

# --------------------------------
# 9. SAVE BEST MODEL
# --------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/air_quality_model.pkl"
)

print("\nBest model saved successfully!")
print("Location: models/air_quality_model.pkl")
