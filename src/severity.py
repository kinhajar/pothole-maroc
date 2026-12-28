"""Estimation de la gravite des nids-de-poule (faible / moyenne / forte)
selon la surface du masque par rapport a la surface de l'image."""
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"C:\Users\pro\pothole-maroc")
MODELE = ROOT / "results" / "colab_640" / "weights" / "best.pt"
IMAGES = ROOT / "data" / "maroc" / "pothole-maroc-seg.v3i.yolov8" / "test" / "images"
SORTIE = ROOT / "results" / "gravite_exemples"

# Seuils calcules sur le jeu d'entrainement (percentiles 33 % et 66 %)
SEUIL_BAS = 0.00694
SEUIL_HAUT = 0.03612

# Couleurs BGR (OpenCV) : vert, orange, rouge
COULEURS = {"faible": (0, 200, 0), "moyenne": (0, 165, 255), "forte": (0, 0, 255)}


def classer(ratio):
    """Retourne la gravite selon la fraction de l'image occupee."""
    if ratio < SEUIL_BAS:
        return "faible"
    if ratio < SEUIL_HAUT:
        return "moyenne"
    return "forte"


def annoter(model, chemin):
    """Detecte les trous, calcule leur gravite et dessine le resultat."""
    img = cv2.imread(str(chemin))
    h, w = img.shape[:2]
    res = model.predict(img, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
    calque = img.copy()
    etiquettes = []
    if res.masks is not None:
        for poly in res.masks.xy:
            if len(poly) < 3:
                continue
            pts = poly.astype(np.int32)
            ratio = cv2.contourArea(pts) / (h * w)
            gravite = classer(ratio)
            cv2.fillPoly(calque, [pts], COULEURS[gravite])
            x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
            etiquettes.append((gravite, ratio, x, y))
    sortie = cv2.addWeighted(calque, 0.4, img, 0.6, 0)
    echelle = max(w / 800, 0.6)
    for gravite, ratio, x, y in etiquettes:
        texte = f"{gravite} {ratio * 100:.1f}%"
        cv2.putText(sortie, texte, (x, max(y - 5, int(25 * echelle))),
                    cv2.FONT_HERSHEY_SIMPLEX, echelle, COULEURS[gravite],
                    max(2, int(2 * echelle)))
    return sortie


if __name__ == "__main__":
    SORTIE.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODELE))
    for chemin in sorted(IMAGES.glob("*.jpg"))[:20]:
        cv2.imwrite(str(SORTIE / chemin.name), annoter(model, chemin))
        print("ok", chemin.name)
