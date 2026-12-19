"""
Script build_theme_features_v2 — Extraction des fiches d'identité visuelles d'un thème.

Rôle dans le pipeline :
    Équivalent de `03_build_tile_features.py` pour n'importe quel corpus thématique
    rangé dans `data/corpus/<THEME_DIR>/`. Parcourt les images du thème, écarte les
    fichiers invalides et les quasi-doublons visuels, puis extrait la signature de
    chaque image (forme normalisée 16x16, grille couleur CIE Lab 4x4 et statistiques).

Fichiers produits dans `data/features_themes/<THEME_DIR>/` (DATA_V2_THEMES_DIR) :
    - `features_masks_16.npy` : formes en niveaux de gris 16x16 normalisées (float32)
    - `features_lab_4x4.npy`  : grilles réduites 4x4 en espace CIE Lab (float32)
    - `features_stats.npy`    : [L_mean, a_mean, b_mean, L_std] par image (float32)
    - `features_meta.json`    : métadonnées associées (même ordre que les tableaux .npy)

"""

# Modules standards Python
import os    # Gestion des chemins et création des dossiers
import json  # Export des métadonnées au format JSON
import glob  # Recherche de fichiers par extension (*.jpg, *.png, etc.)

# Bibliothèques tierces
import cv2            # Lecture des images, conversions gris/Lab et redimensionnements
import numpy as np    # Calculs matriciels et sauvegarde compacte au format .npy
from tqdm import tqdm # Barre de progression dans le terminal (n'affecte pas le résultat)

# Import centralisé des chemins depuis config.py :
# - BASE_DIR           -> racine du projet (`kanagawa/`)
# - CORPUS_DIR         -> `data/corpus/`
# - DATA_V2_THEMES_DIR -> `data/features_themes/`
from config import BASE_DIR, CORPUS_DIR, DATA_V2_THEMES_DIR

# ---------------------------------------------------------------------------
# 1. PARAMÈTRE À MODIFIER : NOM DU DOSSIER THÉMATIQUE À INDEXER
# ---------------------------------------------------------------------------

import sys
THEME_DIR = sys.argv[1] if len(sys.argv) > 1 else "db_epices"

# ---------------------------------------------------------------------------
# 2. RÉSOLUTION DES DOSSIERS D'ENTRÉE ET DE SORTIE
# ---------------------------------------------------------------------------

# Emplacement attendu du thème dans la nouvelle architecture : `data/corpus/<THEME_DIR>/`
theme_root = os.path.join(CORPUS_DIR, THEME_DIR)
if not os.path.isdir(theme_root):
    raise FileNotFoundError(f"Dossier thématique introuvable : {theme_root}")

# Utilise en priorité le sous-dossier `images/` (créé par `normalize_raw_images.py`),
# sinon lit directement les images placées à la racine de `theme_root`.
images_subdir = os.path.join(theme_root, "images")
img_folder = images_subdir if os.path.isdir(images_subdir) else theme_root

# Dossier de sortie dédié au thème : `data/features_themes/<THEME_DIR>/`
OUT_FEATURES_DIR = os.path.join(DATA_V2_THEMES_DIR, THEME_DIR)
os.makedirs(OUT_FEATURES_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 3. COLLECTE ET TRI DES IMAGES DU THÈME
# ---------------------------------------------------------------------------

print(f"1/2 - Scan et extraction des signatures CIE Lab pour '{THEME_DIR}'...")

valid_exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
all_paths = []
for ext in valid_exts:
    all_paths.extend(glob.glob(os.path.join(img_folder, ext)))

# Tri alphabétique indispensable pour garantir un ordre de filtrage des doublons
# et un alignement des tableaux strictement reproductibles.
all_paths = sorted(all_paths)

# ---------------------------------------------------------------------------
# 4. EXTRACTION DES DESCRIPTEURS (forme 16x16, Lab 4x4, statistiques)
# ---------------------------------------------------------------------------

# Quatre listes parallèles : l'indice `i` de chaque liste décrit la même image unique.
masks_16 = []       # Silhouette de luminosité 16x16 normalisée (continue, en float32)
lab_4x4_list = []   # Grille 4x4 en espace CIE Lab (motif clair/sombre et teinte interne)
stats_list = []     # Statistiques globales [L_mean, a_mean, b_mean, L_std]
features_meta = []  # Métadonnées JSON (thème, chemin relatif, nom de fichier)

# Mémoire des vignettes grises 16x16 déjà acceptées pour repérer les quasi-doublons visuels
seen_hashes = []

for fpath in tqdm(all_paths, desc=THEME_DIR):
    # Lecture de l'image (OpenCV charge les canaux dans l'ordre BGR)
    img_bgr = cv2.imread(fpath)

    # Écarte les fichiers corrompus/illisibles ou anormalement petits (< 64 px)
    if img_bgr is None or img_bgr.shape[0] < 64 or img_bgr.shape[1] < 64:
        continue

    # Miniature en niveaux de gris 16x16 normalisée entre 0.0 (noir) et 1.0 (blanc).
    # `INTER_AREA` réalise une moyenne propre des zones lors de la réduction.
    gray_16 = (
        cv2.resize(
            cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
            (16, 16),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        / 255.0
    )

    # Déduplication visuelle : ignore l'image si sa différence absolue moyenne
    # avec une image déjà conservée est inférieure à 0.015 (1,5 % d'écart).
    if any(np.mean(np.abs(prev - gray_16)) < 0.015 for prev in seen_hashes):
        continue
    seen_hashes.append(gray_16)

    # Étirement de contraste local de la forme 16x16 (de 0 à 1) si la plage dynamique
    # dépasse 0.08 : permet de comparer la géométrie clair/sombre d'une image même si
    # elle est globalement sombre ou pâle. Contrairement aux tuiles satellites binaires
    # (0/1 en uint8), cette signature thématique reste continue en float32.
    g_min, g_max = float(gray_16.min()), float(gray_16.max())
    shape_16 = (gray_16 - g_min) / (g_max - g_min) if (g_max - g_min) > 0.08 else gray_16

    # Conversion en espace perceptuel CIE Lab puis passage en float32 :
    #   - canal 0 (L) : clarté/luminance de 0 (noir) à 255 (blanc)
    #   - canal 1 (a) : axe vert <-> rouge (neutre autour de 128)
    #   - canal 2 (b) : axe bleu <-> jaune (neutre autour de 128)
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    l_mean = float(np.mean(img_lab[:, :, 0]))  # Luminance moyenne
    a_mean = float(np.mean(img_lab[:, :, 1]))  # Teinte moyenne vert/rouge
    b_mean = float(np.mean(img_lab[:, :, 2]))  # Teinte moyenne bleu/jaune
    l_std = float(np.std(img_lab[:, :, 0]))    # Contraste interne (écart-type de L)

    # Réduction en grille 4x4 Lab pour capturer la répartition spatiale interne
    lab_4 = cv2.resize(img_lab, (4, 4), interpolation=cv2.INTER_AREA)

    # Enregistrement aligné dans les 4 structures
    masks_16.append(shape_16)
    lab_4x4_list.append(lab_4)
    stats_list.append([l_mean, a_mean, b_mean, l_std])
    features_meta.append({
        "theme": THEME_DIR,
        # Chemin relatif portable (séparateur `/`) depuis la racine du projet :
        # évite de casser les métadonnées si le dossier `kanagawa/` est déplacé.
        "path": os.path.relpath(fpath, BASE_DIR).replace("\\", "/"),
        "filename": os.path.basename(fpath),
    })

# ---------------------------------------------------------------------------
# 5. SAUVEGARDE DES DESCRIPTEURS DANS `data/features_themes/<THEME_DIR>/`
# ---------------------------------------------------------------------------

print(f"2/2 - Sauvegarde dans '{OUT_FEATURES_DIR}'...")
np.save(os.path.join(OUT_FEATURES_DIR, "features_masks_16.npy"), np.array(masks_16, dtype=np.float32))
np.save(os.path.join(OUT_FEATURES_DIR, "features_lab_4x4.npy"), np.array(lab_4x4_list, dtype=np.float32))
np.save(os.path.join(OUT_FEATURES_DIR, "features_stats.npy"), np.array(stats_list, dtype=np.float32))
with open(os.path.join(OUT_FEATURES_DIR, "features_meta.json"), "w", encoding="utf-8") as f:
    json.dump(features_meta, f)

print(f"\nTerminé : {len(features_meta)} images uniques indexées.")
