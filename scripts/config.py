"""
Script config — Configuration centralisée des chemins et dimensions du projet.

Rôle dans le pipeline :
    Sert de point de référence unique pour tous les autres scripts du dossier
    `scripts/`. Au lieu d'écrire les chemins de dossiers en dur dans chaque fichier
    (ce qui provoque des bugs dès qu'on déplace le projet), tout est calculé
    dynamiquement à partir de l'emplacement réel de `config.py` :

        kanagawa/
        ├── scripts/   (config.py + les 8 autres scripts Python)
        ├── data/
        │   ├── raw/                 (estampe d'Hokusai + GeoPackages bruts)
        │   ├── japan/               (couches fusionnées + index vectoriel 16x16)
        │   ├── tiles/
        │   │   ├── gsi/             (tuiles satellites GSI)
        │   │   └── esri/            (tuiles satellites Esri World Imagery)
        │   ├── features_satellite/  (descripteurs satellites + calques cible)
        │   ├── corpus/              (banques d'images thématiques : raw/ et images/)
        │   └── features_themes/     (descripteurs CIE Lab par thème)
        └── output/                  (mosaïques PNG finales)

    Ce fichier ne produit aucun résultat lorsqu'on l'exécute directement : il est
    uniquement importé par les autres scripts.
"""

# Modules standards Python
import os    # Calcul de chemins portables et compatibles Windows / macOS / Linux
import glob  # Recherche de fichiers par motif (*.jpg, *.png) pour localiser l'estampe

# ---------------------------------------------------------------------------
# 1. ANCRAGE DYNAMIQUE DES CHEMINS (PORTABILITÉ DU PROJET)
# ---------------------------------------------------------------------------

# `__file__` désigne le fichier `config.py` lui-même.
# - `os.path.abspath(__file__)` convertit son emplacement en chemin complet.
# - `os.path.dirname(...)` récupère le dossier qui le contient (`kanagawa/scripts/`).
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

# Remonte d'un niveau (`..`) depuis `scripts/` pour pointer vers la racine `kanagawa/`.
# Ainsi, tout le projet fonctionne quel que soit le disque, le dossier parent ou
# l'endroit depuis lequel tu lances la commande `python`.
BASE_DIR = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))

# ---------------------------------------------------------------------------
# 2. DOSSIERS PRINCIPAUX DE DONNÉES ET DE SORTIE
# ---------------------------------------------------------------------------

# Racine unique regroupant toutes les données (brutes, intermédiaires et indexées)
DATA_DIR = os.path.join(BASE_DIR, "data")

# Données sources brutes (estampe Hokusai + sous-dossier `japan_water/` avec .gpkg)
# Importé par : 01_prepare_data.py
DATA_RAW_DIR = os.path.join(DATA_DIR, "raw")

# Données géographiques vectorielles du Japon (`japan_land.gpkg`, `japan_water.gpkg`)
# et index spatial 16x16 (`japan_tiles_16x16.npy`, `japan_tiles_meta.json`)
# Importé par : 01_prepare_data.py, 02_build_index.py
DATA_JAPAN_V1_DIR = os.path.join(DATA_DIR, "japan")

# Descripteurs des tuiles satellites (`features_*.npy/.json`) ET calques de l'estampe
# cible (`target_lab.npy`, `target_mask.npy`, `target_salience.npy`)
# Importé par : 03_build_tile_features.py, 04_prepare_target.py,
#               05_generate_kanagawa.py, generate_theme_v2.py
DATA_V2_DIR = os.path.join(DATA_DIR, "features_satellite")

# Descripteurs CIE Lab propres à chaque corpus thématique (`<THEME_DIR>/features_*`)
# Importé par : build_theme_features_v2.py, generate_theme_v2.py
DATA_V2_THEMES_DIR = os.path.join(DATA_DIR, "features_themes")

# Banques d'images thématiques (`<THEME_DIR>/raw/` et `<THEME_DIR>/images/`)
# Importé par : normalize_raw_images.py, build_theme_features_v2.py, generate_theme_v2.py
CORPUS_DIR = os.path.join(DATA_DIR, "corpus")

# Dossier final accueillant les mosaïques haute définition (`kanagawa_v2_*.png`)
# Importé par : 05_generate_kanagawa.py, generate_theme_v2.py
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# ---------------------------------------------------------------------------
# 3. SOURCES DES TUILES SATELLITES (ORDRE DE PARCOURS CONSERVÉ)
# ---------------------------------------------------------------------------

# Liste de couples `(nom_logique, chemin_du_dossier)` :
#   - `gsi`  : tuiles de l'institut géographique japonais (fort détail sur le territoire)
#   - `esri` : tuiles Esri World Imagery (comble la haute mer avec de vrais bleus océan)
# L'ordre GSI puis Esri est conservé pour garantir exactement le même ordonnancement
# des tableaux dans `03_build_tile_features.py` et `05_generate_kanagawa.py`.
TILE_SOURCES = [
    ("gsi", os.path.join(DATA_DIR, "tiles", "gsi")),
    ("esri", os.path.join(DATA_DIR, "tiles", "esri")),
]

# ---------------------------------------------------------------------------
# 4. FICHIERS D'ENTRÉE ET D'INDEX DE RÉFÉRENCE
# ---------------------------------------------------------------------------

# Chemin prioritaire vers l'estampe de *La Grande Vague de Kanagawa*
# Importé par : 04_prepare_target.py
WAVE_IMAGE_PATH = os.path.join(DATA_RAW_DIR, "kanagawa_wave.jpg")

# Filet de sécurité : si le fichier ne s'appelle pas exactement `kanagawa_wave.jpg`,
# sélectionne la première image `.jpg` ou `.png` trouvée dans `data/raw/` (triée
# alphabétiquement pour que le choix reste reproductible d'une exécution à l'autre).
if not os.path.exists(WAVE_IMAGE_PATH) and os.path.isdir(DATA_RAW_DIR):
    imgs = sorted(
        glob.glob(os.path.join(DATA_RAW_DIR, "*.jpg"))
        + glob.glob(os.path.join(DATA_RAW_DIR, "*.png"))
    )
    if imgs:
        WAVE_IMAGE_PATH = imgs[0]

# Chemins directs vers l'index vectoriel 16x16 produit par `02_build_index.py`
# et lu par `03_build_tile_features.py`
TILES_16X16_PATH = os.path.join(DATA_JAPAN_V1_DIR, "japan_tiles_16x16.npy")
TILES_META_PATH = os.path.join(DATA_JAPAN_V1_DIR, "japan_tiles_meta.json")

# ---------------------------------------------------------------------------
# 5. DIMENSIONS DE TRAVAIL DE L'ESTAMPE CIBLE
# ---------------------------------------------------------------------------

# Résolution interne utilisée par `04_prepare_target.py` (ratio 3:2) :
# - 1536 et 1024 sont des multiples exacts de 512 (3 x 2 carrés racines dans le Quadtree)
#   ainsi que de 16 (taille minimale des blocs), évitant tout bord tronqué.
# - Multipliées par `OUTPUT_SCALE = 4` dans les scripts de génération, elles produisent
#   les images finales en 6144 x 4096 px.
TARGET_W = 1536
TARGET_H = 1024
