"""
Script normalize_raw_images — Nettoyage et normalisation d'un corpus thématique brut.

Rôle dans le pipeline :
    Prépare les images brutes téléchargées pour un thème (par exemple via gallery-dl)
    dans `data/corpus/<THEME_DIR>/raw/` afin de constituer un dossier propre
    `data/corpus/<THEME_DIR>/images/` exploitable par `build_theme_features_v2.py`.
    Le script :
      1. charge les empreintes des images déjà présentes dans `images/` (ajout incrémental),
      2. écarte les fichiers illisibles ou trop petits (< 220 px),
      3. recadre chaque photo en carré centré puis la redimensionne en 256x256 px,
      4. rejette les images trop floues (variance du Laplacien < 18.0),
      5. élimine les quasi-doublons visuels (signature grise 16x16, écart < 0.015),
      6. enregistre les images retenues en JPEG numéroté (`<THEME_DIR>_0001.jpg`, etc.).

"""

# Modules standards Python
import os    # Gestion des chemins et création des dossiers
import glob  # Recherche de fichiers par motif/extension (récursive)

# Bibliothèques tierces de traitement d'image et calcul numérique
import cv2            # Conversion en niveaux de gris, filtre Laplacien et resize 16x16
import numpy as np    # Calculs matriciels (moyenne des écarts absolus, float32)
from PIL import Image # Ouverture multi-format, recadrage carré, resize Lanczos et export JPEG
from tqdm import tqdm # Barre de progression dans le terminal (n'affecte pas le résultat)

# Import centralisé du dossier corpus depuis config.py :
# - CORPUS_DIR -> `data/corpus/`
from config import CORPUS_DIR

# ---------------------------------------------------------------------------
# 1. PARAMÈTRE PRINCIPAL : NOM DU THÈME À NETTOYER
# ---------------------------------------------------------------------------

import sys
THEME_DIR = sys.argv[1] if len(sys.argv) > 1 else "db_epices"

# ---------------------------------------------------------------------------
# 2. RÉSOLUTION ET VÉRIFICATION DES DOSSIERS D'ENTRÉE ET DE SORTIE
# ---------------------------------------------------------------------------

theme_root = os.path.join(CORPUS_DIR, THEME_DIR)
raw_dir = os.path.join(theme_root, "raw")        # Images brutes (source)
out_img_dir = os.path.join(theme_root, "images") # Images propres (sortie)

# Vérifie l'existence de `raw/` AVANT de créer `images/` pour éviter de laisser
# un dossier de sortie vide en cas de faute de frappe sur THEME_DIR.
if not os.path.isdir(raw_dir):
    raise FileNotFoundError(f"Dossier brut introuvable : {raw_dir}")

os.makedirs(out_img_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# 3. RECHERCHE RÉCURSIVE DES FICHIERS BRUTS
# ---------------------------------------------------------------------------

# Le motif `**` avec `recursive=True` parcourt aussi les sous-dossiers créés
# automatiquement par gallery-dl lors du téléchargement de plusieurs tableaux.
exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
raw_files = []
for ext in exts:
    raw_files.extend(glob.glob(os.path.join(raw_dir, "**", ext), recursive=True))

# `set(...)` évite les chemins en double si un motif se recoupe ;
# `sorted(...)` garantit un ordre de traitement et de numérotation reproductible.
raw_files = sorted(set(raw_files))

print(f"Traitement de {len(raw_files)} fichiers bruts pour '{THEME_DIR}'...")

# ---------------------------------------------------------------------------
# 4. PRISE EN COMPTE DES IMAGES DÉJÀ PRESENTES (ANTI-DOUBLON INCRÉMENTAL)
# ---------------------------------------------------------------------------

# Si `images/` contient déjà des fichiers nettoyés lors d'une passe précédente,
# on mémorise leurs signatures grises 16x16 afin de ne pas réimporter les mêmes
# photos et de continuer la numérotation à la suite.
seen_hashes = []
existing_imgs = sorted(glob.glob(os.path.join(out_img_dir, "*.jpg")))

for fpath in existing_imgs:
    im = cv2.imread(fpath)
    if im is not None:
        # Conversion BGR (OpenCV) -> niveaux de gris -> miniature 16x16 normalisée [0, 1]
        g16 = (
            cv2.resize(
                cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                (16, 16),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)
            / 255.0
        )
        seen_hashes.append(g16)

# Indice de départ pour nommer les nouvelles images à la suite des existantes
start_idx = len(existing_imgs) + 1
kept = 0  # Nombre de nouvelles images validées et enregistrées

# ---------------------------------------------------------------------------
# 5. FILTRAGE, RECADRAGE, DÉDUPLICATION ET SAUVEGARDE
# ---------------------------------------------------------------------------

for fpath in tqdm(raw_files, desc=THEME_DIR):
    # `try/except` ignore proprement les fichiers corrompus, tronqués ou non-images
    # qui interrompraient sinon le traitement de tout le lot.
    try:
        # Ouverture via un bloc `with` pour fermer proprement le fichier après conversion RGB
        # (gère aussi les images en mode palette, RGBA ou niveaux de gris).
        with Image.open(fpath) as src:
            img = src.convert("RGB")

        # Filtre de résolution minimale : écarte les vignettes trop petites (< 220 px)
        w, h = img.size
        if w < 220 or h < 220:
            continue

        # Recadrage carré centré : conserve la plus grande fenêtre carrée possible
        # au milieu de l'image sans déformer les proportions, puis réduit en 256x256 px
        # avec le filtre de haute qualité LANCZOS.
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        img_sq = img.crop((left, top, left + side, top + side)).resize(
            (256, 256), Image.Resampling.LANCZOS
        )

        # Conversion en tableau NumPy puis en niveaux de gris (canal unique RGB -> GRAY)
        # pour les deux contrôles qualité suivants.
        arr = np.array(img_sq)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        # Filtre de netteté par variance du Laplacien :
        # un Laplacien élevé traduit beaucoup de contours francs (image nette) ;
        # sous 18.0, l'image est jugée trop floue ou trop plate et est rejetée.
        if cv2.Laplacian(gray, cv2.CV_64F).var() < 18.0:
            continue

        # Empreinte visuelle simplifiée : miniature grise 16x16 normalisée entre 0.0 et 1.0.
        # `INTER_AREA` moyenne proprement chaque bloc lors de la réduction.
        gray_16 = (
            cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
            / 255.0
        )

        # Anti-doublon visuel : rejette l'image si sa différence absolue moyenne avec
        # une image déjà conservée (ou déjà présente dans `images/`) est < 0.015 (1,5 %).
        if any(np.mean(np.abs(prev - gray_16)) < 0.015 for prev in seen_hashes):
            continue

        # Validation : mémorise la signature, génère un nom séquentiel sur 4 chiffres
        # (ex. `db_epices_0001.jpg`) et sauvegarde en JPEG qualité 92.
        seen_hashes.append(gray_16)
        out_name = f"{THEME_DIR}_{start_idx + kept:04d}.jpg"
        img_sq.save(os.path.join(out_img_dir, out_name), quality=92)
        kept += 1

    except Exception:
        continue

print(f"\nTerminé : {kept} nouvelles images propres ajoutées dans '{out_img_dir}'.")
