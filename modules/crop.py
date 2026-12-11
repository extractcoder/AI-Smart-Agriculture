
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "crop_model.joblib"

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

def predict_crop(values):
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Crop model not found. Run: python scripts/train_crop_model.py")
    model = joblib.load(MODEL_PATH)
    row = pd.DataFrame([[values[k] for k in FEATURES]], columns=FEATURES)
    pred = model.predict(row)[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(model.predict_proba(row).max())
    return str(pred), confidence
