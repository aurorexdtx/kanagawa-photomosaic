"""
Script 03 — Extraction des fiches d'identité visuelles des tuiles satellites (GSI + Esri).

Rôle dans le pipeline :
    Associe chaque image satellite téléchargée (`data/tiles/gsi/` et `data/tiles/esri/`)
    à son masque vectoriel Terre/Eau 16x16 calculé par `02_build_index.py`, puis extrait
    une signature perceptuelle en espace couleur CIE Lab afin de permettre à
    `05_generate_kanagawa.py` de comparer et choisir les tuiles rapidement.

Fichiers produits dans `data/features_satellite/` (DATA_V2_DIR) :
    - `features_masks_16.npy` : masques binaires Terre/Eau 16x16 (uint8)
    - `features_lab_4x4.npy`  : grilles réduites 4x4 en espace Lab (float32)
    - `features_stats.npy`    : [L_mean, a_mean, b_mean, L_std] par tuile (float32)
    - `features_meta.json`    : métadonnées associées (même ordre que les tableaux .npy)

"""

# Modules standards Python
import os    # Gestion des chemins, création et parcours de dossiers
import json  # Lecture et écriture des métadonnées au format JSON
import re    # Expression régulière pour extraire (z, x, y) depuis les noms de fichiers

# Bibliothèques tierces
import cv2         # Lecture des images, conversion BGR -> Lab et redimensionnement 4x4
import numpy as np # Tableaux numériques et sauvegarde compacte au format .npy
import mercantile  # Calcul des coordonnées GPS (lat/lon) — requis par manifest_tiles dans 05
from tqdm import tqdm  # Barre de progression dans le terminal (n'affecte pas le résultat)

# Import centralisé des chemins depuis config.py
# - BASE_DIR         -> racine du projet (`kanagawa/`)
# - DATA_V2_DIR      -> `data/features_satellite/`
# - TILE_SOURCES     -> [("gsi", "data/tiles/gsi"), ("esri", "data/tiles/esri")]
# - TILES_16X16_PATH -> `data/japan/japan_tiles_16x16.npy`
# - TILES_META_PATH  -> `data/japan/japan_tiles_meta.json`
from config import (
    BASE_DIR,
    DATA_V2_DIR,
    TILE_SOURCES,
    TILES_16X16_PATH,
    TILES_META_PATH,
)

# Crée le dossier de sortie `data/features_satellite/` s'il n'existe pas encore
os.makedirs(DATA_V2_DIR, exist_ok=True)

# Regex identifiant uniquement les tuiles nommées `<zoom>_<x>_<y>.<extension>`.
# Ignore automatiquement tout autre fichier (ex. `test_tokyo_bay.jpg`, fichiers système).
TILE_RE = re.compile(r"^(\d+)_(\d+)_(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)

# ---------------------------------------------------------------------------
# 1. CHARGEMENT DE L'INDEX VECTORIEL 16x16 (produit par 02_build_index.py)
# ---------------------------------------------------------------------------

print("1/3 - Chargement de l'index vectoriel 16x16...")
db_matrices = np.load(TILES_16X16_PATH)
with open(TILES_META_PATH, "r", encoding="utf-8") as f:
    db_meta = json.load(f)

# Dictionnaire de correspondance rapide : clé "z_x_y" -> (index dans db_matrices, métadonnées).
# Évite de parcourir toute la liste `db_meta` pour chaque image satellite scannée.
meta_lookup = {f"{m['z']}_{m['x']}_{m['y']}": (idx, m) for idx, m in enumerate(db_meta)}

print(f"   -> {len(meta_lookup)} tuiles vectorielles indexées.")

# ---------------------------------------------------------------------------
# 2. EXTRACTION DES SIGNATURES LAB 4x4 ET STATISTIQUES (GSI + Esri)
# ---------------------------------------------------------------------------

print("2/3 - Extraction des signatures Lab 4x4 et statistiques sur GSI + Esri...")

# Quatre listes parallèles : l'élément `i` de chaque liste décrit la même tuile satellite.
masks_16 = []       # Masque binaire Terre/Eau 16x16 récupéré depuis l'index vectoriel
lab_4x4_list = []   # Grille 4x4 en espace Lab (capte l'orientation claire/sombre interne)
stats_list = []     # Statistiques globales [L_mean, a_mean, b_mean, L_std]
features_meta = []  # Métadonnées JSON (source, coordonnées, chemin relatif, nom de fichier)

for source_name, cache_dir in TILE_SOURCES:
    # Passe la source si son dossier n'existe pas (ex. une seule source présente)
    if not os.path.isdir(cache_dir):
        print(f"   [!] Dossier absent ignoré : {cache_dir}")
        continue

    # Tri alphabétique indispensable pour garantir un ordre reproductible des tableaux
    files = sorted(os.listdir(cache_dir))
    print(f"   -> Scan de '{source_name}' ({len(files)} fichiers)...")

    for fname in tqdm(files, desc=source_name):
        # Vérifie que le nom suit bien le format `z_x_y.jpg|jpeg|png`
        match = TILE_RE.match(fname)
        if not match:
            continue

        # Extrait les coordonnées Web Mercator (zoom, colonne x, ligne y)
        z, x, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
        key = f"{z}_{x}_{y}"

        # Ignore l'image si elle ne figure pas dans l'index vectoriel du Japon
        if key not in meta_lookup:
            continue

        # Charge l'image satellite (OpenCV lit les couleurs dans l'ordre BGR)
        fpath = os.path.join(cache_dir, fname)
        img_bgr = cv2.imread(fpath)

        # Écarte les fichiers illisibles ou les images anormalement petites (< 64 px)
        if img_bgr is None or img_bgr.shape[0] < 64 or img_bgr.shape[1] < 64:
            continue

        # Conversion en espace perceptuel CIE Lab sur 8 bits puis passage en float32 :
        #   - canal 0 (L) : clarté/luminance de 0 (noir) à 255 (blanc)
        #   - canal 1 (a) : axe vert <-> rouge (neutre autour de 128)
        #   - canal 2 (b) : axe bleu <-> jaune (neutre autour de 128)
        # Ce format correspond exactement à celui utilisé dans 04 et 05.
        img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
        l_chan = img_lab[:, :, 0]
        l_mean = float(np.mean(l_chan))  # Luminance moyenne de la tuile
        l_std = float(np.std(l_chan))    # Contraste interne (écart-type de la luminance)

        # Écarte les tuiles d'erreur quasi uniformément noires (< 2) ou blanches (> 253)
        if (l_mean < 2.0 or l_mean > 253.0) and l_std < 0.3:
            continue

        # Réduit l'image Lab en grille 4x4 (INTER_AREA = moyenne propre des pixels par zone),
        # ce qui permet de comparer la répartition clair/sombre à l'intérieur de la tuile.
        lab_4 = cv2.resize(img_lab, (4, 4), interpolation=cv2.INTER_AREA)

        # Moyennes chromatiques globales sur les axes vert/rouge (a) et bleu/jaune (b)
        a_mean = float(np.mean(img_lab[:, :, 1]))
        b_mean = float(np.mean(img_lab[:, :, 2]))

        # Récupère le masque 16x16 correspondant dans l'index vectoriel
        idx, meta_entry = meta_lookup[key]

        # Calcule le centre GPS de la tuile (conservé tant que 05_generate_kanagawa.py
        # lit `lat` et `lon` dans `manifest_tiles`).
        bounds = mercantile.bounds(x, y, z)
        center_lat = round((bounds.south + bounds.north) * 0.5, 5)
        center_lon = round((bounds.west + bounds.east) * 0.5, 5)

        # Ajoute les descripteurs alignés sur le même index dans les 4 listes
        masks_16.append(db_matrices[idx])
        lab_4x4_list.append(lab_4)
        stats_list.append([l_mean, a_mean, b_mean, l_std])
        features_meta.append({
            "source": source_name,
            "z": z,
            "x": x,
            "y": y,
            "lat": center_lat,
            "lon": center_lon,
            "water_ratio": meta_entry["water_ratio"],
            # Chemin relatif portable (avec `/`) au lieu d'un chemin absolu figé,
            # afin que le dossier reste fonctionnel même s'il est déplacé sur un autre PC.
            "path": os.path.relpath(fpath, BASE_DIR).replace("\\", "/"),
            "filename": fname,
        })

# ---------------------------------------------------------------------------
# 3. SAUVEGARDE DES DESCRIPTEURS DANS `data/features_satellite/`
# ---------------------------------------------------------------------------

print(f"3/3 - Sauvegarde des descripteurs dans '{DATA_V2_DIR}'...")
np.save(os.path.join(DATA_V2_DIR, "features_masks_16.npy"), np.array(masks_16, dtype=np.uint8))
np.save(os.path.join(DATA_V2_DIR, "features_lab_4x4.npy"), np.array(lab_4x4_list, dtype=np.float32))
np.save(os.path.join(DATA_V2_DIR, "features_stats.npy"), np.array(stats_list, dtype=np.float32))
with open(os.path.join(DATA_V2_DIR, "features_meta.json"), "w", encoding="utf-8") as f:
    json.dump(features_meta, f)

print(f"Terminé : {len(features_meta)} tuiles satellites utilisables.")
