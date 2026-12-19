# Photomosaïque adaptative — La Grande Vague de Kanagawa

Pipeline Python qui reconstruit *La Grande Vague de Kanagawa* d'Hokusai par découpage adaptatif (*quadtree*) et appariement dans l'espace colorimétrique **CIE Lab** (ISO/CIE 11664-4:2019), sans retouche de couleur, à partir de tuiles satellites du Japon ou de corpus d'images thématiques.

## Arborescence attendue

Les dossiers `data/` et `output/` sont exclus du dépôt via `.gitignore` (poids total ~20 Go et droits tiers).

```text
kanagawa/
├── scripts/
│   ├── config.py
│   ├── 01_prepare_data.py
│   ├── 02_build_index.py
│   ├── 03_build_tile_features.py
│   ├── 04_prepare_target.py
│   ├── 05_generate_kanagawa.py
│   ├── normalize_raw_images.py
│   ├── build_theme_features_v2.py
│   ├── generate_theme_v2.py
│   └── run_theme.py
├── data/
│   ├── raw/                     # Estampe d'Hokusai + japan_water/*.gpkg
│   ├── japan/                   # japan_land.gpkg, japan_water.gpkg et index
│   ├── tiles/                   # gsi/ et esri/ (téléchargés en amont)
│   ├── features_satellite/
│   └── corpus/<THEME>/raw/
└── output/
```

## Installation

```powershell
pip install -r requirements.txt
```

## Sources de données (à récupérer séparément)

- **Estampe source** : Katsushika Hokusai, *La Grande Vague de Kanagawa* (vers 1830–1832), Metropolitan Museum of Art (H. O. Havemeyer Collection, legs de 1929, entrée `45434`, n° `JP1847`), récupérée via Wikimedia Commons : https://commons.wikimedia.org/wiki/File:Tsunami_by_hokusai_19th_century.jpg (fiche Met Open Access : https://www.metmuseum.org/art/collection/search/45434 ; domaine public aux États-Unis, réutilisation à vérifier selon le droit local).
- **Plans d'eau régionaux (`data/raw/japan_water/`)** : format GeoPackage OGC (`.gpkg`, SQLite 3, https://www.geopackage.org/), téléchargés depuis **Geofabrik / OpenStreetMap** — 8 archives régionales `.gpkg.zip` du Japon (Chūbu, Chūgoku, Hokkaidō, Kansai, Kantō, Kyūshū, Shikoku, Tōhoku) : https://download.geofabrik.de/asia/japan/. Données `© OpenStreetMap contributors`, licence **ODbL 1.0** : https://www.openstreetmap.org/copyright.
- **Contours des terres (`data/japan/japan_land.gpkg`)** : provenance exacte à confirmer (pour référence, *OSMData Land Polygons* — https://osmdata.openstreetmap.de/data/land-polygons.html, licence ODbL — est diffusé en Shapefile et non directement en `.gpkg`).
- **Tuiles satellites GSI** (*Geospatial Information Authority of Japan*) : https://maps.gsi.go.jp/development/ichiran.html — attribution requise (« 国土地理院 » ou « 地理院タイル » avec lien vers cette page). À placer dans `data/tiles/gsi/` (zooms 10 à 13).
- **Tuiles satellites Esri World Imagery** : https://doc.arcgis.com/en/data-appliance/latest/imagery-elevation/world-imagery.htm (attribution : *Esri, Vantor, Earthstar Geographics, and the GIS User Community*) — complète les zones maritimes vides chez GSI. À placer dans `data/tiles/esri/`.
- **Corpus thématiques** : téléchargés via `gallery-dl` (https://github.com/mikf/gallery-dl).

## Utilisation

### 1. Version satellite (Japon)

```powershell
python scripts/01_prepare_data.py
python scripts/02_build_index.py
python scripts/03_build_tile_features.py
python scripts/04_prepare_target.py
python scripts/05_generate_kanagawa.py
```

### 2. Déclinaison thématique (lanceur `run_theme.py`)

Télécharger, normaliser, indexer et générer en une seule commande :

```powershell
python scripts/run_theme.py db_mon_theme "URL"
```

- Modifier le nombre d'images : ajouter `--range 1-300` à la fin.
- Relancer sans retélécharger (si `data/corpus/db_mon_theme/raw/` existe déjà) :

```powershell
python scripts/run_theme.py db_mon_theme
```

## Licence et limites

Le code Python de ce dépôt est distribué sous licence **MIT** (voir `LICENSE`). Cette licence ne couvre pas les cartes vectorielles, tuiles satellites ni images tierces, qui restent soumises à leurs licences et droits d'auteur respectifs.