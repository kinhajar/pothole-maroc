"""Extension : approche classique OpenCV (sans apprentissage), evaluee comme YOLO."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"C:\Users\pro\pothole-maroc")
BASE = ROOT / "data" / "maroc" / "pothole-maroc-seg.v3i.yolov8" / "test"
IMAGES = BASE / "images"
LABELS = BASE / "labels"
SORTIE = ROOT / "results" / "opencv_exemples"

TAILLE = 640           # les images sont reduites a 640 pixels au maximum
AIRE_MIN = 0.005       # surface mini d'un trou (fraction de l'image)
AIRE_MAX = 0.60        # surface maxi
CIRCULARITE_MIN = 0.25
SEUIL_IOU = 0.5


def charger(chemin):
    """Lit l'image et la reduit a 640 pixels au maximum."""
    img = cv2.imread(str(chemin))
    h, w = img.shape[:2]
    f = TAILLE / max(h, w)
    return cv2.resize(img, (int(w * f), int(h * f)))


def detecter(img):
    """Liste des contours candidats (nids-de-poule)."""
    h, w = img.shape[:2]
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flou = cv2.GaussianBlur(gris, (7, 7), 0)
    # Les trous sont souvent plus sombres que la route : Otsu inverse
    _, masque = cv2.threshold(flou, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, noyau)
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    trous = []
    for c in contours:
        aire = cv2.contourArea(c)
        if not (AIRE_MIN * h * w <= aire <= AIRE_MAX * h * w):
            continue
        perimetre = cv2.arcLength(c, True)
        if perimetre == 0:
            continue
        circularite = 4 * np.pi * aire / perimetre ** 2
        if circularite < CIRCULARITE_MIN:
            continue
        trous.append(c)
    return trous


def masque_contour(c, forme):
    """Masque binaire (0/1) d'un contour."""
    m = np.zeros(forme, np.uint8)
    cv2.drawContours(m, [c], -1, 1, -1)
    return m


def masques_verite(fichier, forme):
    """Masques binaires des annotations (format YOLO segmentation)."""
    h, w = forme
    masques = []
    if fichier.exists():
        for ligne in fichier.read_text().splitlines():
            v = ligne.split()
            if len(v) >= 7:
                pts = np.array(v[1:], dtype=float).reshape(-1, 2) * [w, h]
                m = np.zeros(forme, np.uint8)
                cv2.fillPoly(m, [pts.astype(np.int32)], 1)
                masques.append(m)
    return masques


def iou(a, b):
    """Intersection sur union de deux masques."""
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / union if union else 0


if __name__ == "__main__":
    SORTIE.mkdir(parents=True, exist_ok=True)
    tp = nb_pred = nb_gt = 0
    for i, chemin in enumerate(sorted(IMAGES.glob("*.jpg"))):
        img = charger(chemin)
        forme = img.shape[:2]
        trous = detecter(img)
        preds = [masque_contour(c, forme) for c in trous]
        verite = masques_verite(LABELS / (chemin.stem + ".txt"), forme)
        pris = set()
        for g in verite:
            meilleur, indice = 0, None
            for j, p in enumerate(preds):
                if j in pris:
                    continue
                s = iou(g, p)
                if s > meilleur:
                    meilleur, indice = s, j
            if indice is not None and meilleur >= SEUIL_IOU:
                tp += 1
                pris.add(indice)
        nb_pred += len(preds)
        nb_gt += len(verite)
        if i < 20:
            for g in verite:
                cs, _ = cv2.findContours(g, cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cs, -1, (0, 200, 0), 2)
            cv2.drawContours(img, trous, -1, (255, 255, 0), 2)
            cv2.imwrite(str(SORTIE / chemin.name), img)
    precision = tp / nb_pred if nb_pred else 0
    rappel = tp / nb_gt if nb_gt else 0
    print("Annotations (verite) :", nb_gt)
    print("Detections OpenCV    :", nb_pred)
    print("Bonnes detections    :", tp)
    print(f"Precision (IoU>=0.5) : {precision:.3f}")
    print(f"Rappel    (IoU>=0.5) : {rappel:.3f}")
