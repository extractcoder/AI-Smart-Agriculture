
from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "disease_model.keras"
LABELS = ROOT / "models" / "disease_labels.json"

def predict_disease(uploaded_file):
    if not MODEL.exists() or not LABELS.exists():
        raise FileNotFoundError(
            "No trained disease model is included. Add a labelled plant-leaf dataset and follow the training instructions in README.md."
        )
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for disease inference. Install it with: pip install tensorflow") from exc
    model = tf.keras.models.load_model(MODEL)
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    image = Image.open(uploaded_file).convert("RGB").resize((224,224))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    probs = model.predict(np.expand_dims(arr, 0), verbose=0)[0]
    idx = int(np.argmax(probs))
    return labels[idx], float(probs[idx])
