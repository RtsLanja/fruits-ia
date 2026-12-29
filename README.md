# Reconnaissance de fruits et légumes (ResNet18)

## Architecture du pipeline

```mermaid
flowchart LR
    A[Données<br>Fruits-360 + photos perso] --> B[Entraînement<br>Colab GPU, PyTorch]
    B --> C[model/<br>modele_final.pth + classes.json]
    C --> D[GitHub]
    D --> E[Tests API<br>pytest]
    E --> F[Build Docker]
    F --> H[API FastAPI<br>sur Render]
    E --> G[Page web<br>Hugging Face Space]
    G --> H
    H --> I[Monitoring<br>predictions.csv, monitor.py]
    I -. nouvelles photos .-> A
```

## API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | état du service |
| POST | `/predict` | envoie une image (champ `file`), reçoit le verdict et le top 3 |

Documentation interactive : `/docs`. Interface : le Space Hugging Face.

## Lancer en local

Créer et activer un environnement virtuel afin d'installer les dépendances sans modifier Python système :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m uvicorn app.main:app --port 7860
```

Les noms des fichiers du modèle se configurent dans `.env` avec `CLASSES_FILENAME` et `MODEL_FILENAME` (par défaut : `classes.json` et `modele.onnx`, dans `MODEL_DIR`).

## Liens

- Dépôt GitHub : à compléter
- API Render : à compléter
- Space Hugging Face : à compléter
