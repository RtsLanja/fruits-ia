import io

from fastapi.testclient import TestClient
from PIL import Image

from app import inference
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["nb_classes"] == len(inference.charger()[1])


def test_predict():
    tampon = io.BytesIO()
    Image.new("RGB", (100, 100), "orange").save(tampon, "JPEG")
    r = client.post("/predict", files={"file": ("a.jpg", tampon.getvalue(), "image/jpeg")})
    assert r.status_code == 200
    assert len(r.json()["top3"]) == 3


def test_fichier_invalide():
    r = client.post("/predict", files={"file": ("a.txt", b"bonjour", "text/plain")})
    assert r.status_code == 400
