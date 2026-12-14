import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocess import clean, make_target

CAT_COLS = ["home_ownership", "verification_status", "purpose"]
THRESHOLD = 0.5


def build_pipeline(num_cols, C=1.0):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),  # learns medians from train only
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore")  # new categories won't crash the API
    pre = ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, CAT_COLS),
    ])
    model = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
    return Pipeline([("pre", pre), ("model", model)])


def main(C=1.0):
    raw = pd.read_csv("data/loans.csv")
    X, y = clean(raw), make_target(raw)
    num_cols = [c for c in X.columns if c not in CAT_COLS]

    # train_test_split, test_size=0.2, stratify=y, random_state=42
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
    )

    mlflow.set_experiment("lendingclub-default")
    with mlflow.start_run():
        pipe = build_pipeline(num_cols, C=C)
        # fit pipe on the training data
        pipe.fit(X_train, y_train)
        # Predicted probabilities and class predictions
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= THRESHOLD).astype(int)

        metrics = {
            "test_roc_auc": roc_auc_score(y_test, probs),
            "test_pr_auc": average_precision_score(y_test, probs),
            "recall": recall_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "accuracy": accuracy_score(y_test, preds)
        }
        
        mlflow.log_params({"model": "Logistic Regression", "C": C, "threshold": THRESHOLD})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipe, name="Logistic Regression", serialization_format="cloudpickle")
        print(metrics)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(pipe, "models/model.pkl")   # the API will load this file


if __name__ == "__main__":
    main()    