"""API REST."""
import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from app.inference import charger, predire

app = FastAPI(title="API Fruits et Légumes", version="1.0.0")
# La page du Space est sur un autre domaine : on l'autorise à appeler l'API
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def racine():
    return {"message": "API en ligne", "documentation": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "nb_classes": len(charger()[1])}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(file.file.read()))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Le fichier n'est pas une image valide")
    return predire(image)
