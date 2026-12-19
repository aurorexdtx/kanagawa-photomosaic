"""
Script 01 — Préparation de la couche géographique des eaux intérieures du Japon.

Rôle dans le pipeline :
    Fusionne tous les fichiers GeoPackage (.gpkg) des plans d'eau régionaux
    (lacs, rivières, réservoirs) situés dans `data/raw/japan_water/` en un seul
    fichier `data/japan/japan_water.gpkg`, utilisé ensuite par `02_build_index.py`
    pour soustraire l'eau intérieure aux polygones terrestres.

"""

# Modules standards Python pour manipuler les chemins et chercher des fichiers
import os
import glob

# Bibliothèques tierces pour la manipulation de tableaux et de données géospatiales
import pandas as pd      # Concatène plusieurs tableaux régionaux en un seul (pd.concat)
import geopandas as gpd  # Lit, manipule et exporte les couches géographiques (.gpkg)
import pyogrio           # Inspecte rapidement la liste des couches internes d'un GeoPackage

# Import centralisé des chemins depuis config.py (évite d'écrire les dossiers en dur)
# - DATA_RAW_DIR      -> dossier `data/raw`
# - DATA_JAPAN_V1_DIR -> dossier `data/japan`
from config import DATA_JAPAN_V1_DIR, DATA_RAW_DIR

# ---------------------------------------------------------------------------
# 1. DÉFINITION DES CHEMINS ET PRÉPARATION DU DOSSIER DE SORTIE
# ---------------------------------------------------------------------------

# Dossier source contenant les fichiers .gpkg régionaux bruts
WATER_RAW_DIR = os.path.join(DATA_RAW_DIR, "japan_water")

# Chemin complet du GeoPackage fusionné attendu par 02_build_index.py
OUT_GPKG_PATH = os.path.join(DATA_JAPAN_V1_DIR, "japan_water.gpkg")

# Crée le dossier `data/japan/` s'il n'existe pas déjà.
# `exist_ok=True` évite une erreur si le dossier existe déjà.
os.makedirs(DATA_JAPAN_V1_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 2. RECHERCHE DES FICHIERS GEOPACKAGE (.gpkg) DES PLANS D'EAU
# ---------------------------------------------------------------------------

# Motif récursif `data/raw/japan_water/**/*.gpkg` :
# le double astérisque `**` avec `recursive=True` explore aussi tous les sous-dossiers.
search_pattern = os.path.join(WATER_RAW_DIR, "**", "*.gpkg")
all_matches = glob.glob(search_pattern, recursive=True)

# Ne conserve que les vrais fichiers (écarte un éventuel dossier nommé `*.gpkg`),
# puis trie alphabétiquement pour garantir un ordre de fusion reproductible.
gpkg_files = sorted(path for path in all_matches if os.path.isfile(path))

# Stoppe le script immédiatement avec un message explicite si aucun fichier n'est présent.
if not gpkg_files:
    raise FileNotFoundError(f"Aucun fichier .gpkg trouvé dans '{WATER_RAW_DIR}'.")

# ---------------------------------------------------------------------------
# 3. DÉTECTION AUTOMATIQUE DE LA COUCHE DES SURFACES D'EAU
# ---------------------------------------------------------------------------

# Un fichier GeoPackage peut regrouper plusieurs couches (routes, frontières, cours d'eau
# linéaires, polygones de plans d'eau, etc.). On liste celles du premier fichier trouvé :
# `pyogrio.list_layers(...)` retourne un tableau dont la colonne 0 contient les noms.
available_layers = pyogrio.list_layers(gpkg_files[0])[:, 0]

# Sélectionne automatiquement la première couche correspondant à une surface d'eau :
# - nom contenant "water_a" (convention courante pour les polygones : area)
# - ou nom égal à "water"
# Renvoie `None` si aucune couche ne correspond.
water_layer = next(
    (name for name in available_layers if "water_a" in name or name == "water"),
    None,
)

# Arrêt propre si le fichier ne contient aucune couche d'eau exploitable.
if not water_layer:
    raise ValueError(f"Aucune couche d'eau trouvée parmi : {list(available_layers)}")

print(f"Couche sélectionnée : '{water_layer}' ({len(gpkg_files)} fichier(s) à fusionner)")

# ---------------------------------------------------------------------------
# 4. LECTURE ET FUSION DE TOUS LES FICHIERS RÉGIONAUX
# ---------------------------------------------------------------------------

# Liste temporaire accueillant un GeoDataFrame (tableau géographique) par fichier régional.
water_list = []

for gpkg_path in gpkg_files:
    print(f"   -> Lecture de : {os.path.basename(gpkg_path)}")
    # Charge uniquement la couche d'eau ciblée pour ignorer les autres couches inutiles
    # (plus rapide et moins gourmand en mémoire vive).
    gdf = gpd.read_file(gpkg_path, layer=water_layer)
    water_list.append(gdf)

# Empile tous les tableaux régionaux en un seul GeoDataFrame :
# - `ignore_index=True` réindexe proprement les lignes de 0 à N-1 sans doublons d'index.
# - `crs=water_list[0].crs` préserve le système de coordonnées géographiques (projection)
#   du premier fichier afin que toutes les géométries restent correctement géolocalisées.
water_japan = gpd.GeoDataFrame(
    pd.concat(water_list, ignore_index=True),
    crs=water_list[0].crs,
)

# ---------------------------------------------------------------------------
# 5. EXPORT DU FICHIER FUSIONNÉ FINAL
# ---------------------------------------------------------------------------

# Enregistre l'ensemble des lacs et rivières au format GeoPackage (`driver="GPKG"`).
# Ce fichier sera lu directement par `02_build_index.py` pour produire
# `japan_tiles_16x16.npy` et `japan_tiles_meta.json`.
water_japan.to_file(OUT_GPKG_PATH, driver="GPKG")

print(f"Terminé : {len(water_japan)} entités d'eau enregistrées dans '{OUT_GPKG_PATH}'.")
