"""Chargement du modèle ONNX et prédiction."""
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "model"))
CLASSES_FILENAME = os.getenv("CLASSES_FILENAME", "classes.json")
MODEL_FILENAME = os.getenv("MODEL_FILENAME", "modele.onnx")
LOG_FILE = Path(os.getenv("LOG_FILE", "predictions.csv"))
SEUIL = 0.6  # en dessous : "incertain"

_session = None
_classes = None


def charger():
    global _session, _classes
    if _session is None:
        _classes = json.loads((MODEL_DIR / CLASSES_FILENAME).read_text(encoding="utf-8"))
        _session = ort.InferenceSession(str(MODEL_DIR / MODEL_FILENAME),
                                        providers=["CPUExecutionProvider"])
    return _session, _classes


def preparer(image: Image.Image) -> np.ndarray:
    """Même préparation que pendant l'entraînement."""
    img = image.convert("RGB").resize((224, 224), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def predire(image: Image.Image) -> dict:
    session, classes = charger()
    scores = session.run(None, {session.get_inputs()[0].name: preparer(image)})[0][0]
    e = np.exp(scores - scores.max())
    probas = e / e.sum()
    choix = [{"classe": classes[i], "confiance": round(float(probas[i]), 4)}
             for i in probas.argsort()[::-1][:3]]
    verdict = choix[0]["classe"] if choix[0]["confiance"] >= SEUIL else "incertain"
    _journaliser(verdict, choix[0])
    return {"verdict": verdict, "top3": choix}


def _journaliser(verdict, premier):
    """Trace chaque prédiction pour le monitoring."""
    nouveau = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(["date", "verdict", "classe", "confiance"])
        w.writerow([datetime.now(timezone.utc).isoformat(), verdict,
                    premier["classe"], premier["confiance"]])
