from pathlib import Path
import numpy as np

# Dossier des annotations d'entrainement (jeu public)
ROOT = Path(r"C:\Users\pro\pothole-maroc")
labels = ROOT / "data" / "pothole" / "train" / "labels"


def aire_polygone(coords):
    """Surface d'un polygone (formule du lacet), en fraction de l'image."""
    pts = np.array(coords).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


aires = []
for fichier in labels.glob("*.txt"):
    for ligne in fichier.read_text().splitlines():
        valeurs = ligne.split()
        # classe + au moins 3 points (x, y)
        if len(valeurs) >= 7 and len(valeurs[1:]) % 2 == 0:
            aires.append(aire_polygone([float(v) for v in valeurs[1:]]))

aires = np.array(aires)
seuil_bas, seuil_haut = np.percentile(aires, [33, 66])

print("Nombre de nids-de-poule :", len(aires))
print("Surface min / mediane / max :", aires.min(), np.median(aires), aires.max())
print("Seuil faible/moyenne :", seuil_bas)
print("Seuil moyenne/forte  :", seuil_haut)