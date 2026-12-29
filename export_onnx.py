"""Convertit modele_final.pth en modele.onnx (à lancer dans Colab ou en local)."""
import json
import sys
from pathlib import Path

import torch
from torchvision import models

dossier = Path(sys.argv[1] if len(sys.argv) > 1 else "model")
classes = json.loads((dossier / "classes.json").read_text(encoding="utf-8"))
m = models.resnet18()
m.fc = torch.nn.Linear(m.fc.in_features, len(classes))
m.load_state_dict(torch.load(dossier / "modele_final.pth", map_location="cpu"))
m.eval()
torch.onnx.export(m, torch.zeros(1, 3, 224, 224), str(dossier / "modele.onnx"),
                  input_names=["image"], output_names=["scores"], dynamo=False)
print("OK :", dossier / "modele.onnx")
