"""
Script 02 — Construction de l'index spatial des tuiles (masques Terre/Eau 16x16).

Rôle dans le pipeline :
    Découpe l'archipel principal du Japon en tuiles cartographiques (niveaux de
    zoom 10 à 13), transforme chaque tuile en une petite matrice binaire 16x16
    (1 = terre, 0 = eau), puis enregistre :
      - `data/japan/japan_tiles_16x16.npy`  : tableau des masques 16x16
      - `data/japan/japan_tiles_meta.json`  : coordonnées (z, x, y) et ratio d'eau

    Ces deux fichiers sont ensuite lus par `03_build_tile_features.py` pour
    associer chaque masque géographique aux vraies photos satellites (GSI / Esri).

"""

# Modules standards Python pour manipuler les chemins et exporter du JSON
import os
import json

# Bibliothèques tierces de calcul numérique, géomatique et rastérisation
import numpy as np                         # Tableaux numériques (masques uint8) et export .npy
import geopandas as gpd                    # Lecture des fichiers vectoriels GeoPackage (.gpkg)
import mercantile                          # Conversion d'une zone GPS en grille de tuiles (z, x, y)
from rasterio.features import rasterize    # Conversion de polygones vectoriels en grille de pixels
from rasterio.transform import from_bounds # Calcul de la correspondance GPS <-> indices de pixels
from shapely.geometry import box           # Création du rectangle géométrique représentant une tuile
from tqdm import tqdm                      # Barre de progression dans le terminal (facultative)

# Import centralisé des chemins depuis config.py (évite les chemins écrits en dur)
# - DATA_JAPAN_V1_DIR -> dossier `data/japan`
# - TILES_16X16_PATH  -> `data/japan/japan_tiles_16x16.npy`
# - TILES_META_PATH   -> `data/japan/japan_tiles_meta.json`
from config import DATA_JAPAN_V1_DIR, TILES_16X16_PATH, TILES_META_PATH

# ---------------------------------------------------------------------------
# 1. PARAMÈTRES D'INDEXATION (identiques à l'exécution d'origine)
# ---------------------------------------------------------------------------

# Niveaux de zoom Web Mercator :
# plus z est grand, plus la tuile couvre une petite surface géographique avec détail
# (10 = grand golfe / large portion de côte ; 13 = petit lac ou méandre de fleuve).
ZOOMS = [10, 11, 12, 13]

# Taille de la signature binaire de chaque tuile : grille de 16x16 = 256 cases.
MATRIX_SIZE = 16

# Emprise géographique englobante (longitude_ouest, latitude_sud, longitude_est, latitude_nord)
# couvrant l'archipel principal du Japon (de Kyushu à Hokkaido).
JAPAN_BOUNDS = (128.0, 30.0, 146.0, 45.8)

# Plafond d'exemples conservés pour les tuiles entièrement homogènes (100% terre ou 100% eau),
# afin d'éviter de saturer l'index avec des milliers de carrés vides ou pleins identiques.
MAX_PURE_TILES = 300

# ---------------------------------------------------------------------------
# 2. CHARGEMENT DES COUCHES VECTORIELLES ET INDEXATION SPATIALE
# ---------------------------------------------------------------------------

print("1/3 - Chargement des données vectorielles du Japon...")
land_gdf = gpd.read_file(os.path.join(DATA_JAPAN_V1_DIR, "japan_land.gpkg"))
water_gdf = gpd.read_file(os.path.join(DATA_JAPAN_V1_DIR, "japan_water.gpkg"))

# Index spatiaux (R-tree) : structures de recherche rapide par boîtes englobantes.
# Sans eux, il faudrait tester l'intersection avec TOUS les polygones du Japon
# pour chaque tuile, ce qui serait beaucoup plus lent.
land_sindex = land_gdf.sindex
water_sindex = water_gdf.sindex

# ---------------------------------------------------------------------------
# 3. GÉNÉRATION DE LA GRILLE DE TUILES CANDIDATES (z, x, y)
# ---------------------------------------------------------------------------

print("2/3 - Génération de la grille de tuiles candidates...")
candidate_tiles = []
for z in ZOOMS:
    # `mercantile.tiles` énumère toutes les tuiles Web Mercator recouvrant JAPAN_BOUNDS au zoom z.
    candidate_tiles.extend(mercantile.tiles(*JAPAN_BOUNDS, zooms=[z]))

print(f"   -> {len(candidate_tiles)} tuiles potentielles à analyser sur les zooms {ZOOMS}.")

# ---------------------------------------------------------------------------
# 4. RASTÉRISATION DES MASQUES 16x16 (Terre = 1, Eau = 0)
# ---------------------------------------------------------------------------

print("3/3 - Rastérisation des masques 16x16 (Terre=1, Eau=0)...")
matrices = []        # Stocke les grilles 16x16 (np.ndarray uint8)
metadata = []        # Stocke les métadonnées associées, au même index que `matrices`
pure_land_kept = 0   # Compteur de tuiles presque/entièrement terrestres conservées
pure_water_kept = 0  # Compteur de tuiles 100% océan conservées

for tile in tqdm(candidate_tiles):
    # Récupère les coordonnées GPS (west, south, east, north) de la tuile courante
    # et crée un rectangle Shapely correspondant.
    bounds = mercantile.bounds(tile)
    tile_box = box(bounds.west, bounds.south, bounds.east, bounds.north)

    # Étape A — Recherche rapide des polygones de terre dont la boîte englobante touche la tuile
    possible_land_idx = list(land_sindex.intersection(tile_box.bounds))
    if possible_land_idx:
        # Filtre exact (intersection géométrique réelle, plus précise que la boîte englobante)
        land_sub = land_gdf.iloc[possible_land_idx]
        land_clip = land_sub[land_sub.intersects(tile_box)]
    else:
        land_clip = None

    # Aucune terre ne touche la tuile -> 100% océan (matrice de zéros)
    if land_clip is None or land_clip.empty:
        if pure_water_kept < MAX_PURE_TILES:
            matrices.append(np.zeros((MATRIX_SIZE, MATRIX_SIZE), dtype=np.uint8))
            metadata.append({"z": tile.z, "x": tile.x, "y": tile.y, "water_ratio": 1.0})
            pure_water_kept += 1
        continue

    # Étape B — Projection géométrique : fait correspondre les bornes GPS de la tuile
    # aux 16 colonnes x 16 lignes de la matrice cible.
    transform = from_bounds(
        bounds.west, bounds.south, bounds.east, bounds.north, MATRIX_SIZE, MATRIX_SIZE
    )

    # Dessine les polygones de terre avec la valeur 1 sur un fond initialisé à 0 (eau)
    mask = rasterize(
        [(geom, 1) for geom in land_clip.geometry],
        out_shape=(MATRIX_SIZE, MATRIX_SIZE),
        transform=transform,
        fill=0,
        dtype=np.uint8,
    )

    # Étape C — Soustraction des lacs et rivières intérieurs présents dans la tuile
    possible_water_idx = list(water_sindex.intersection(tile_box.bounds))
    if possible_water_idx:
        water_sub = water_gdf.iloc[possible_water_idx]
        water_clip = water_sub[water_sub.intersects(tile_box)]
        if not water_clip.empty:
            water_mask = rasterize(
                [(geom, 1) for geom in water_clip.geometry],
                out_shape=(MATRIX_SIZE, MATRIX_SIZE),
                transform=transform,
                fill=0,
                dtype=np.uint8,
            )
            # Partout où il y a un plan d'eau intérieur (1), la terre redevient eau (0)
            mask[water_mask == 1] = 0

    # Part de cases à 0 (eau) sur les 256 cases de la grille 16x16
    water_ratio = 1.0 - (np.sum(mask) / (MATRIX_SIZE * MATRIX_SIZE))

    # Étape D — Filtrage et enregistrement selon le ratio d'eau :
    # - tuiles mixtes (3% à 97% d'eau : côtes, îles, lacs, fleuves) -> toutes conservées
    # - tuiles quasi-entièrement terrestres (< 3% d'eau) -> plafonnées à MAX_PURE_TILES
    #   et enregistrées avec `water_ratio: 0.0`
    # - (les tuiles > 97% d'eau mais touchant un minuscule fragment de terre sont ignorées,
    #    conformément à la logique d'origine)
    if 0.03 <= water_ratio <= 0.97:
        matrices.append(mask)
        metadata.append({
            "z": tile.z,
            "x": tile.x,
            "y": tile.y,
            "water_ratio": round(float(water_ratio), 3),
        })
    elif water_ratio < 0.03 and pure_land_kept < MAX_PURE_TILES:
        matrices.append(mask)
        metadata.append({"z": tile.z, "x": tile.x, "y": tile.y, "water_ratio": 0.0})
        pure_land_kept += 1

# ---------------------------------------------------------------------------
# 5. SAUVEGARDE DE L'INDEX FINAL
# ---------------------------------------------------------------------------

# Convertit la liste de grilles 16x16 en un seul tenseur (N, 16, 16) compact en uint8
matrices_array = np.array(matrices, dtype=np.uint8)
np.save(TILES_16X16_PATH, matrices_array)

# Sauvegarde les métadonnées associées (même ordre que le tableau .npy)
with open(TILES_META_PATH, "w", encoding="utf-8") as f:
    json.dump(metadata, f)

print(f"\nTerminé : {len(matrices_array)} tuiles indexées.")
print(f"Fichiers créés : '{TILES_16X16_PATH}' et '{TILES_META_PATH}'")
