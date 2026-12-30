"""Compare models with cross-validation, test the best one, and save it."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).parent


def main():
    df = pd.read_csv(ROOT / "data" / "Dengue_clinical_dataset.csv")
    X = df.drop(columns=["Id", "Outcome"])  # Id carries no medical meaning
    y = (df["Outcome"] == "Positive").astype(int)

    cat = ["Gender", "Location"]
    num = ["Age", "Platelet Count", "WBC", "Duration_of_Fever"]
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cat),
         ("num", StandardScaler(), num)],
        remainder="passthrough")

    models = {
        "Baseline (majority class)": DummyClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "SVM": SVC(probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    for name, model in models.items():
        s = cross_validate(Pipeline([("prep", prep), ("model", model)]), X_tr, y_tr, cv=cv,
                           scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
        row = {"Model": name}
        row.update({k[5:]: round(v.mean(), 4) for k, v in s.items() if k.startswith("test_")})
        results.append(row)

    table = pd.DataFrame(results)
    print(table.to_string(index=False))
    best = table.iloc[1:].sort_values(["roc_auc", "f1"], ascending=False).iloc[0]["Model"]

    pipe = Pipeline([("prep", prep), ("model", models[best])]).fit(X_tr, y_tr)
    pred, prob = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, prob)
    imp = permutation_importance(pipe, X_te, y_te, scoring="roc_auc",
                                 n_repeats=10, random_state=42)
    test = {"accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, prob)}

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(pipe, ROOT / "models" / "model.joblib")
    report = {"best": best, "cv": results, "test": test,
              "confusion": confusion_matrix(y_te, pred).tolist(),
              "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
              "importance": dict(zip(X.columns, imp.importances_mean.tolist()))}
    (ROOT / "models" / "report.json").write_text(json.dumps(report))
    print("\nBest model:", best)
    print("Test set:", {k: round(v, 4) for k, v in test.items()})


if __name__ == "__main__":
    main()
