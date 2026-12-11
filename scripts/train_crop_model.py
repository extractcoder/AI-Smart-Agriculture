
from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "crop_training_demo.csv"
MODEL_DIR = ROOT / "models"
FEATURES = ["N","P","K","temperature","humidity","ph","rainfall"]

def main():
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(n_estimators=250, random_state=42,
                                               class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "crop_model.joblib")
    metrics = {"test_accuracy": round(float(accuracy_score(y_test,pred)),4),
               "test_rows": int(len(y_test)),
               "warning": "Score is on synthetic demonstration data; not evidence of field performance.",
               "classification_report": classification_report(y_test,pred,output_dict=True)}
    (MODEL_DIR / "crop_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print("Saved model:", MODEL_DIR / "crop_model.joblib")
    print("Held-out demo accuracy:", metrics["test_accuracy"])
    print(metrics["warning"])

if __name__ == "__main__":
    main()
