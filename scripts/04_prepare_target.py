"""
Script 04 — Préparation de l'estampe cible (La Grande Vague de Kanagawa).

Rôle dans le pipeline :
    Transforme l'image source d'Hokusai en trois tableaux numériques utilisés
    ensuite par `05_generate_kanagawa.py` pour découper l'image (Quadtree) et
    choisir les tuiles les plus fidèles :
      - `target_lab.npy`      : image redimensionnée en espace CIE Lab (float32)
      - `target_mask.npy`     : masque binaire Terre/Eau (0 = vague/sombre, 1 = clair)
      - `target_salience.npy` : carte de saillance guidant la finesse du découpage

    Les trois fichiers sont enregistrés dans `DATA_V2_DIR` (`data/features_satellite/`).

"""

# Modules standards et bibliothèques de traitement d'image / calcul numérique
import os          # Manipulation des chemins et création de dossiers
import cv2         # Lecture, redimensionnement, filtres, Canny, Sobel et conversion Lab
import numpy as np # Tableaux numériques, calculs matriciels et sauvegarde .npy

# Import centralisé des chemins et dimensions depuis config.py :
# - DATA_V2_DIR     -> `data/features_satellite/`
# - TARGET_W        -> largeur de travail (1536 px)
# - TARGET_H        -> hauteur de travail (1024 px)
# - WAVE_IMAGE_PATH -> chemin vers l'estampe source d'Hokusai
from config import DATA_V2_DIR, TARGET_H, TARGET_W, WAVE_IMAGE_PATH

# Crée le dossier de sortie s'il n'existe pas encore
os.makedirs(DATA_V2_DIR, exist_ok=True)

# Arrêt immédiat avec message explicite si l'image d'Hokusai est introuvable
if not os.path.exists(WAVE_IMAGE_PATH):
    raise FileNotFoundError(f"Image source introuvable : {WAVE_IMAGE_PATH}")

# ---------------------------------------------------------------------------
# 1. CHARGEMENT, REDIMENSIONNEMENT ET CONVERSION EN ESPACE CIE LAB
# ---------------------------------------------------------------------------

print("1/3 - Chargement et redimensionnement de l'estampe d'Hokusai...")

# Lecture de l'image (OpenCV charge les canaux dans l'ordre BGR : Bleu=0, Vert=1, Rouge=2)
img_bgr = cv2.imread(WAVE_IMAGE_PATH)
if img_bgr is None:
    raise ValueError(f"Impossible de lire l'image source : {WAVE_IMAGE_PATH}")

# Redimensionnement aux dimensions de travail (1536x1024).
# `INTER_AREA` réalise une moyenne propre des pixels lors d'une réduction de taille,
# ce qui évite l'aliasing (effets d'escalier) sur les traits fins de la gravure.
img_resized = cv2.resize(img_bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)

# Conversion BGR -> CIE Lab puis passage en float32 :
#   - canal 0 (L) : clarté/luminance de 0 (noir) à 255 (blanc)
#   - canal 1 (a) : axe vert <-> rouge (neutre autour de 128)
#   - canal 2 (b) : axe bleu <-> jaune (neutre autour de 128)
# Ce format est identique à celui extrait sur les tuiles satellites dans le script 03.
img_lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2Lab).astype(np.float32)
np.save(os.path.join(DATA_V2_DIR, "target_lab.npy"), img_lab)

# ---------------------------------------------------------------------------
# 2. MASQUE BINAIRE (0 = vague/sombre, 1 = ciel/écume) + CRÊTE RENFORCÉE
# ---------------------------------------------------------------------------

print("2/3 - Construction du masque Terre/Eau + renforcement sélectif de la crête...")

# Extraction du canal Rouge (indice 2 en BGR) :
# dans l'estampe d'Hokusai, le bleu de Prusse sombre contient très peu de rouge,
# tandis que le ciel crème et l'écume en contiennent beaucoup. Cela sépare plus
# proprement la vague du fond qu'une simple conversion en niveaux de gris.
red_channel = img_resized[:, :, 2]

# Léger flou gaussien (fenêtre 5x5, sigma automatique = 0) pour lisser le grain
# du papier et éviter que des micro-taches isolées ne trouent le masque binaire.
blurred_red = cv2.GaussianBlur(red_channel, (5, 5), 0)

# Seuillage binaire à 168 :
#   - valeur > 168  -> 1 (zones claires : ciel, écume, assimilées à "terre" au matching)
#   - valeur <= 168 -> 0 (zones sombres : corps de la vague / mer, assimilées à "eau")
_, mask = cv2.threshold(blurred_red, 168, 1, cv2.THRESH_BINARY)

# Détection des contours fins de la gravure (sur version niveaux de gris floutée) :
# `Canny(55, 145)` retient les transitions franches (traits d'encre, griffes d'écume).
orig_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(cv2.GaussianBlur(orig_gray, (5, 5), 0), 55, 145)

# Dilatation 2x2 (1 itération) pour épaissir légèrement les contours détectés
# afin qu'ils restent lisibles après réduction en petites tuiles.
thick_edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)

# Masque rectangulaire limitant le renforcement des contours à la zone principale
# de la vague (de y=0 à 88% de la hauteur -> 901 px, et x=0 à 72% de la largeur -> 1105 px),
# pour ne pas sur-accentuer les traits dans le coin droit du ciel ou le bas de l'image.
wave_zone = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
wave_zone[0:int(TARGET_H * 0.88), 0:int(TARGET_W * 0.72)] = 255

# Exclusion du cartouche de calligraphie/signature en haut à gauche (x < 220, y < 360)
# afin d'éviter de transformer les idéogrammes en bloc sombre forcé dans le ciel.
wave_zone[0:360, 0:220] = 0

# Ne conserve que les contours situés à l'intérieur de `wave_zone`, puis force
# ces pixels à 0 dans le masque pour bien ancrer la silhouette de la crête.
crest_lines = cv2.bitwise_and(thick_edges, wave_zone)
mask[crest_lines > 0] = 0

# Sauvegarde du masque final au format uint8 compact (valeurs 0 et 1 uniquement)
np.save(os.path.join(DATA_V2_DIR, "target_mask.npy"), mask.astype(np.uint8))

# ---------------------------------------------------------------------------
# 3. CARTE DE SAILLANCE POUR GUIDER LE DÉCOUPAGE QUADTREE
# ---------------------------------------------------------------------------

print("3/3 - Calcul de la carte de saillance (contraste Lab + contours) pour le quadtree...")

# Normalisation de la luminance L entre 0.0 et 1.0 (format float32)
l_norm = img_lab[:, :, 0] / 255.0

# Filtres de Sobel (noyau 3x3) mesurant la variation locale de clarté :
#   - `grad_x` : changements horizontaux (bords verticaux)
#   - `grad_y` : changements verticaux (bords horizontaux)
grad_x = cv2.Sobel(l_norm, cv2.CV_32F, 1, 0, ksize=3)
grad_y = cv2.Sobel(l_norm, cv2.CV_32F, 0, 1, ksize=3)

# Intensité globale du gradient (norme euclidienne des deux dérivées)
grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

# Score de saillance borné entre 0.0 et 1.0 :
#   - `grad_mag * 0.45` donne du poids aux contrastes et contours (crête, Fuji, barques)
#   - `(1.0 - mask) * 0.25` ajoute une base de 0.25 sur la vague sombre (où mask == 0)
# Dans `05_generate_kanagawa.py`, un bloc >= 64 px est incité à se subdiviser si sa
# saillance maximale dépasse 0.35 (avec une variance minimale de masque ou de Lab).
salience = np.clip(grad_mag * 0.45 + (1.0 - mask.astype(np.float32)) * 0.25, 0.0, 1.0)
np.save(os.path.join(DATA_V2_DIR, "target_salience.npy"), salience.astype(np.float32))

print(f"Terminé : target_lab.npy, target_mask.npy et target_salience.npy enregistrés dans '{DATA_V2_DIR}'.")
