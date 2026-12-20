"""Entry point MLflow Project: melatih model churn dan mencatat run ke MLflow."""
import argparse
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--n_estimators", type=int, default=200)
parser.add_argument("--max_depth", type=int, default=10)
parser.add_argument("--min_samples_leaf", type=int, default=3)
parser.add_argument("--dataset", type=str, default="telco_preprocessing")
args = parser.parse_args()

base = Path(args.dataset)
train = pd.read_csv(base / "train.csv")
test = pd.read_csv(base / "test.csv")
X_train, y_train = train.drop(columns="Churn"), train["Churn"]
X_test, y_test = test.drop(columns="Churn"), test["Churn"]

mlflow.sklearn.autolog()  # model disimpan otomatis di artifact path "model"

# Saat dijalankan lewat `mlflow run`, run sudah aktif (MLFLOW_RUN_ID) dan akan dilanjutkan.
with mlflow.start_run() as run:
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    mlflow.log_metric("test_accuracy", model.score(X_test, y_test))
    print("Akurasi test:", model.score(X_test, y_test))
    # dipakai workflow untuk build Docker image
    Path("run_id.txt").write_text(run.info.run_id)
    print("RUN_ID:", run.info.run_id)
