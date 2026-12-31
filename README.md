# Détection des nids-de-poule sur les routes marocaines

Projet de Vision par Ordinateur (FST Mohammedia, Pr. Ilham EL MOURABIT) – Hajar EZZAHER.

Détection et segmentation de nids-de-poule avec YOLOv8-seg, estimation de leur gravité
(faible, moyenne, forte) et comptage sur vidéo sans double comptage.

## Installation

```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Le modèle final (`results/colab_640/weights/best.pt`), les 60 photos de test marocaines et la vidéo de comptage sont inclus. Le reste des données n'est pas sur GitHub.
## Données

- Jeu public : Roboflow Universe, *Pothole Segmentation Computer Vision Dataset* (Muhammad Moin, CC BY 4.0), 780 images (544 train, 156 valid, 80 test).
- Jeu marocain : 60 photos de routes marocaines annotées à la main (Roboflow, segmentation), utilisées uniquement pour le test.

## Utilisation

Entraînement : fine-tuning de `yolov8n-seg` (baseline : 15 époques, imgsz 320, CPU ; modèle final : 50 époques, imgsz 640, GPU Colab).

Évaluation du modèle final :

```
yolo segment val model=results/colab_640/weights/best.pt data=data/pothole/data.yaml imgsz=640 split=test device=cpu
yolo segment val model=results/colab_640/weights/best.pt data=data/data_maroc.yaml imgsz=640 split=test device=cpu
```

Gravité (seuils calculés sur le jeu d'entraînement, percentiles 33 % et 66 %) :

```
python src/seuils_gravite.py
python src/severity.py
```

Comptage sur vidéo (suivi ByteTrack, un trou est compté s'il est suivi sur au moins 5 images) :

```
python src/video_count.py
```

La vidéo à analyser se place dans `data/maroc/video/video.mp4`.

## Résultats (masques)

| Jeu | Précision | Rappel | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Public (test), baseline | 0,805 | 0,682 | 0,820 | 0,498 |
| Public (test), modèle final | 0,889 | 0,856 | 0,942 | 0,660 |
| Maroc, baseline | 0,520 | 0,311 | 0,313 | 0,144 |
| Maroc, modèle final | 0,466 | 0,388 | 0,317 | 0,156 |

L'écart entre le jeu public et le jeu marocain vient surtout du changement de domaine
(revêtements, lumière, petits trous, trous remplis d'eau).

## Limites

- Le jeu public contient des copies d'une même photo (augmentations), ce qui rend le score public optimiste.
- La gravité dépend de la distance de prise de vue (perspective).
- Le comptage vidéo n'a été testé que sur une courte vidéo de test.
## Extension, notebook et modèle

- `src/opencv_baseline.py` : approche classique OpenCV (extension), évaluée par IoU sur le jeu marocain.
- `notebooks/train_colab_v2.ipynb` : entraînement de la version 2 sur Google Colab (50 époques, 640 pixels).
- `results/colab_640/weights/best.pt` : modèle final (version 2), pour relancer les commandes ci-dessus.
