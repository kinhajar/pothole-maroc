"""Comptage des nids-de-poule sur une video, sans double comptage."""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(r"C:\Users\pro\pothole-maroc")
MODELE = ROOT / "results" / "colab_640" / "weights" / "best.pt"
VIDEO = ROOT / "data" / "maroc" / "video" / "video.mp4"
SORTIE = ROOT / "results" / "video_comptage.mp4"

MIN_IMAGES = 5   # un trou doit etre suivi sur 5 images pour etre compte
CONFIANCE = 0.25


def compter(chemin_video):
    """Suit les trous image par image et compte les identifiants uniques."""
    model = YOLO(str(MODELE))
    cap = cv2.VideoCapture(str(chemin_video))
    if not cap.isOpened():
        print("Impossible d'ouvrir la video :", chemin_video)
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    sortie = cv2.VideoWriter(str(SORTIE), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (largeur, hauteur))
    vues = {}        # identifiant -> nombre d'images ou le trou est vu
    comptes = set()  # identifiants deja comptes
    numero = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        numero += 1
        res = model.track(image, imgsz=640, conf=CONFIANCE, device="cpu",
                          persist=True, tracker="bytetrack.yaml",
                          verbose=False)[0]
        if res.boxes is not None and res.boxes.id is not None:
            for identifiant in res.boxes.id.int().tolist():
                vues[identifiant] = vues.get(identifiant, 0) + 1
                if vues[identifiant] >= MIN_IMAGES:
                    comptes.add(identifiant)
        annotee = res.plot()
        cv2.putText(annotee, f"Nids-de-poule comptes : {len(comptes)}",
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        sortie.write(annotee)
        if numero % 30 == 0:
            print("image", numero, "- trous comptes :", len(comptes))
    cap.release()
    sortie.release()
    print("Images traitees :", numero)
    print("Nombre de nids-de-poule comptes :", len(comptes))
    print("Video annotee :", SORTIE)


if __name__ == "__main__":
    compter(sys.argv[1] if len(sys.argv) > 1 else VIDEO)