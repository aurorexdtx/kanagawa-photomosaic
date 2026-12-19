"""
Script generate_theme_v2 — Génération de la mosaïque adaptative pour un thème.

Rôle dans le pipeline :
    Reprend l'estampe d'Hokusai déjà préparée par `04_prepare_target.py`
    (`data/features_satellite/target_*.npy`) et les descripteurs visuels d'un
    corpus thématique indexé par `build_theme_features_v2.py`
    (`data/features_themes/<THEME_DIR>/`), découpe l'image en blocs adaptatifs
    (Quadtree), sélectionne la meilleure image du thème pour chaque bloc sans
    retouche couleur, puis enregistre `output/kanagawa_v2_<THEME_DIR>.png`
    (6144 x 4096 px).

"""

# Modules standards et bibliothèques de traitement d'image / calcul numérique
import os                # Gestion des chemins et création du dossier de sortie
import json              # Lecture des métadonnées `features_meta.json`
import cv2               # Lecture des images (BGR), conversion BGR -> RGB et resize
import numpy as np       # Calculs matriciels, variances, percentiles et scores
from PIL import Image    # Canevas RGB haute définition et redimensionnement Lanczos
from tqdm import tqdm    # Barre de progression dans le terminal (n'affecte pas le résultat)

# Import centralisé des chemins depuis config.py :
# - CORPUS_DIR         -> `data/corpus/`
# - DATA_V2_DIR        -> `data/features_satellite/` (contient les fichiers target_*.npy)
# - DATA_V2_THEMES_DIR -> `data/features_themes/` (contient les index thématiques)
# - OUTPUT_DIR         -> `output/`
from config import CORPUS_DIR, DATA_V2_DIR, DATA_V2_THEMES_DIR, OUTPUT_DIR

# ---------------------------------------------------------------------------
# 1. PARAMÈTRE PRINCIPAL : NOM DU THÈME À GÉNÉRER
# ---------------------------------------------------------------------------

import sys
THEME_DIR = sys.argv[1] if len(sys.argv) > 1 else "db_epices"

# ---------------------------------------------------------------------------
# 2. PARAMÈTRES DE GÉNÉRATION (strictement identiques au script d'origine)
# ---------------------------------------------------------------------------

# Découpage Quadtree (sur la grille de travail 1536 x 1024 px) :
# - MIN_BLOCK_SIZE = 16  -> 16 * 4 = tuiles min de 64 x 64 px (détails : écume, crête)
# - MAX_BLOCK_SIZE = 128 -> 128 * 4 = tuiles max de 512 x 512 px (zones calmes : ciel)
# - OUTPUT_SCALE   = 4   -> rendu final de 6144 x 4096 px
MIN_BLOCK_SIZE = 16
MAX_BLOCK_SIZE = 128
OUTPUT_SCALE = 4

# Seuils de variance déclenchant la subdivision d'un carré en 4 sous-blocs
MASK_VAR_THRESH = 0.025  # Variance du masque binaire Terre/Eau
LAB_VAR_THRESH = 0.016   # Variance combinée de clarté (L) et de couleur (a, b)

# Pondérations de la fonction de score (plus le score est bas, meilleure est l'image)
SHAPE_WEIGHT = 1.15    # Accord avec la silhouette 16x16 de luminosité/masque
COLOR_WEIGHT = 1.55    # Proximité de luminance et chrominance CIE Lab
PATTERN_WEIGHT = 0.35  # Accord du dégradé interne clair/sombre (grille 4x4)
SMOOTH_WEIGHT = 0.25   # Préférence pour les images calmes dans les zones homogènes
REUSE_PENALTY = 0.028  # Pénalité freinant la répétition excessive d'une même image

# ---------------------------------------------------------------------------
# 3. VÉRIFICATION ET RÉSOLUTION DES DOSSIERS
# ---------------------------------------------------------------------------

FEATURES_DIR = os.path.join(DATA_V2_THEMES_DIR, THEME_DIR)
if not os.path.isdir(FEATURES_DIR):
    raise FileNotFoundError(
        f"Index introuvable dans '{FEATURES_DIR}'. Lance d'abord 'build_theme_features_v2.py'."
    )

theme_root = os.path.join(CORPUS_DIR, THEME_DIR)
if not os.path.isdir(theme_root):
    raise FileNotFoundError(f"Dossier thématique introuvable : {theme_root}")

# Utilise en priorité `images/` (créé par `normalize_raw_images.py`), sinon la racine du thème.
# Reconstruire les chemins depuis `CORPUS_DIR` + `filename` fonctionne même si `features_meta.json`
# contient encore un ancien chemin absolu avant déplacement du dossier projet.
images_subdir = os.path.join(theme_root, "images")
IMG_FOLDER = images_subdir if os.path.isdir(images_subdir) else theme_root

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 4. DÉCOUPAGE ADAPTATIF EN QUADTREE
# ---------------------------------------------------------------------------

def build_quadtree(
    target_mask,
    target_lab,
    target_salience,
    min_size,
    max_size,
    mask_var_thresh,
    lab_var_thresh,
):
    """Découpe l'estampe en carrés variables selon les contours et contrastes Lab."""
    H, W = target_mask.shape
    blocks = []

    # Normalisation des canaux Lab autour de [0, 1] (L) et [-1, 1] (a, b)
    l_chan = target_lab[:, :, 0] / 255.0
    a_chan = (target_lab[:, :, 1] - 128.0) / 128.0
    b_chan = (target_lab[:, :, 2] - 128.0) / 128.0

    def subdivide(x, y, size):
        # Ignore les zones hors limites, non carrées ou inférieures à la taille minimale
        if x >= W or y >= H:
            return
        w_eff = min(size, W - x)
        h_eff = min(size, H - y)
        if w_eff != h_eff or w_eff < min_size:
            return

        # Mesures d'hétérogénéité du bloc courant (masque, luminance, couleur, saillance)
        m_var = float(np.var(target_mask[y:y + size, x:x + size]))
        l_var = float(np.var(l_chan[y:y + size, x:x + size]))
        c_var = float(
            np.var(a_chan[y:y + size, x:x + size])
            + np.var(b_chan[y:y + size, x:x + size])
        )
        sal_max = float(np.max(target_salience[y:y + size, x:x + size]))

        # Subdivise en 4 tant que size > max_size ou si le bloc dépasse un seuil de détail
        need_split = (
            size > max_size
            or (
                size > min_size
                and (
                    m_var > mask_var_thresh
                    or (l_var + 1.4 * c_var) > lab_var_thresh
                    or (
                        size >= 64
                        and sal_max > 0.35
                        and (l_var > lab_var_thresh * 0.45 or m_var > mask_var_thresh * 0.45)
                    )
                )
            )
        )

        if need_split:
            half = size // 2
            subdivide(x, y, half)               # Haut-gauche
            subdivide(x + half, y, half)        # Haut-droite
            subdivide(x, y + half, half)        # Bas-gauche
            subdivide(x + half, y + half, half) # Bas-droite
        else:
            blocks.append((x, y, size))

    # Pavage initial de 1536 x 1024 en 6 carrés racines de 512 x 512 px
    for y in range(0, H, 512):
        for x in range(0, W, 512):
            subdivide(x, y, 512)

    return blocks


# ---------------------------------------------------------------------------
# 5. PROGRAMME PRINCIPAL : CHARGEMENT, SÉLECTION DES IMAGES ET ASSEMBLAGE
# ---------------------------------------------------------------------------

def main():
    # --- A. Chargement de la cible Hokusai et de l'index du thème ---
    print(f"1/3 - Chargement de la cible Hokusai et de la BDD '{THEME_DIR}'...")
    target_mask = np.load(os.path.join(DATA_V2_DIR, "target_mask.npy"))
    target_lab = np.load(os.path.join(DATA_V2_DIR, "target_lab.npy"))
    target_salience = np.load(os.path.join(DATA_V2_DIR, "target_salience.npy"))
    H, W = target_mask.shape

    db_masks = np.load(os.path.join(FEATURES_DIR, "features_masks_16.npy"))
    db_lab_4x4 = np.load(os.path.join(FEATURES_DIR, "features_lab_4x4.npy"))
    db_stats = np.load(os.path.join(FEATURES_DIR, "features_stats.npy"))
    with open(os.path.join(FEATURES_DIR, "features_meta.json"), "r", encoding="utf-8") as f:
        db_meta = json.load(f)

    # --- B. Chargement des images du thème en mémoire vive (RAM) ---
    print(f"2/3 - Mise en cache RAM de {len(db_meta)} images uniques...")
    tile_bgr_cache = []
    for m in tqdm(db_meta, desc="Chargement RAM"):
        img_path = os.path.join(IMG_FOLDER, m["filename"])
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image introuvable ou illisible : {img_path}")
        tile_bgr_cache.append(img)

    # Aplatit chaque masque/forme 16x16 en vecteur de 256 valeurs float32
    db_masks_flat = db_masks.reshape(len(db_masks), -1).astype(np.float32)

    # --- C. Génération des blocs adaptatifs (Quadtree) ---
    blocks = build_quadtree(
        target_mask,
        target_lab,
        target_salience,
        MIN_BLOCK_SIZE,
        MAX_BLOCK_SIZE,
        MASK_VAR_THRESH,
        LAB_VAR_THRESH,
    )
    print(f"   -> Quadtree : {len(blocks)} tuiles adaptatives générées.")

    # --- D. Normalisation des descripteurs du thème et de l'estampe cible ---
    # Étalement de la luminance moyenne du thème entre ses percentiles [3 %, 98,5 %]
    # pour exploiter toute la dynamique claire/sombre disponible dans ce thème.
    tile_l_mean = db_stats[:, 0]
    tile_l_p03, tile_l_p98 = np.percentile(tile_l_mean, [3, 98.5])
    tile_l_norm = np.clip((tile_l_mean - tile_l_p03) / (tile_l_p98 - tile_l_p03 + 1e-6), 0.0, 1.0)

    # Centrage des axes chromatiques (neutre = 128) et normalisation du contraste interne (L_std)
    tile_a_norm = (db_stats[:, 1] - 128.0) / 64.0
    tile_b_norm = (db_stats[:, 2] - 128.0) / 64.0
    tile_std_norm = np.clip(db_stats[:, 3] / 45.0, 0.0, 1.5)

    # Motif interne de luminance 4x4 centré sur la moyenne de chaque image
    tile_l_4 = db_lab_4x4[:, :, :, 0].reshape(len(db_meta), -1)
    tile_l_4_centered = (tile_l_4 - tile_l_4.mean(axis=1, keepdims=True)) / 64.0

    # Percentiles [2 %, 98 %] de la luminance cible d'Hokusai
    tgt_l_p02, tgt_l_p98 = np.percentile(target_lab[:, :, 0], [2, 98])

    # Compteur d'utilisation par image et grille d'occupation (en pas de MIN_BLOCK_SIZE)
    usage_counts = np.zeros(len(db_meta), dtype=np.float32)
    placed_grid = np.full((H // MIN_BLOCK_SIZE, W // MIN_BLOCK_SIZE), -1, dtype=np.int32)

    # Canevas final haute définition (6144 x 4096 px)
    final_w, final_h = W * OUTPUT_SCALE, H * OUTPUT_SCALE
    canvas = Image.new("RGB", (final_w, final_h), (0, 0, 0))

    # --- E. Boucle de sélection et d'assemblage bloc par bloc ---
    print(f"3/3 - Assemblage haute définition de '{THEME_DIR}'...")
    for (x, y, size) in tqdm(blocks, desc=THEME_DIR):
        # Masque cible réduit à 16x16 pour correspondre à `db_masks_flat`
        m_block = target_mask[y:y + size, x:x + size].astype(np.float32)
        m_16 = cv2.resize(m_block, (16, 16), interpolation=cv2.INTER_AREA) if size != 16 else m_block
        m_flat = m_16.flatten()

        # Statistiques Lab et motif 4x4 du bloc cible courant
        lab_block = target_lab[y:y + size, x:x + size]
        lab_4 = cv2.resize(lab_block, (4, 4), interpolation=cv2.INTER_AREA)
        tgt_lab_mean = lab_block.mean(axis=(0, 1))

        tgt_l_norm = float(np.clip((tgt_lab_mean[0] - tgt_l_p02) / (tgt_l_p98 - tgt_l_p02 + 1e-6), 0.0, 1.0))
        tgt_a_norm = float((tgt_lab_mean[1] - 128.0) / 64.0)
        tgt_b_norm = float((tgt_lab_mean[2] - 128.0) / 64.0)
        tgt_l_std = float(np.std(lab_block[:, :, 0]))

        tgt_l_4 = lab_4[:, :, 0].flatten()
        tgt_l_4_centered = (tgt_l_4 - tgt_l_4.mean()) / 64.0

        # 1. Distance de forme 16x16
        shape_diffs = np.mean(np.abs(db_masks_flat - m_flat), axis=1)

        # 2. Distance perceptuelle Lab (pondération propre aux thèmes : 1.25 clarté / 0.35 teinte)
        lum_diffs = np.abs(tile_l_norm - tgt_l_norm)
        chroma_diffs = np.sqrt((tile_a_norm - tgt_a_norm) ** 2 + (tile_b_norm - tgt_b_norm) ** 2)
        color_diffs = 1.25 * lum_diffs + 0.35 * chroma_diffs

        # 3. Distance du motif interne 4x4
        pattern_diffs = np.mean(np.abs(tile_l_4_centered - tgt_l_4_centered), axis=1)

        # 4. Pénalité de bruit interne dans les zones calmes (plus forte sur les grands carrés)
        is_calm = max(0.0, 1.0 - (tgt_l_std / 22.0))
        calm_factor = is_calm * (1.6 if size >= 64 else 0.5)
        smooth_diffs = calm_factor * tile_std_norm

        # 5. Pénalité de réutilisation (amplifiée sur les blocs >= 64 px et >= 32 px)
        size_mult = 3.2 if size >= 64 else (1.5 if size >= 32 else 1.0)
        rep_penalty = usage_counts * REUSE_PENALTY * size_mult

        # Score global (l'image retenue minimise ce score)
        scores = (
            SHAPE_WEIGHT * shape_diffs
            + COLOR_WEIGHT * color_diffs
            + PATTERN_WEIGHT * pattern_diffs
            + SMOOTH_WEIGHT * smooth_diffs
            + rep_penalty
        )

        # 6. Anti-adjacence stricte : repère les images déjà posées sur les 4 bords
        gx, gy = x // MIN_BLOCK_SIZE, y // MIN_BLOCK_SIZE
        gsize = size // MIN_BLOCK_SIZE
        neighbors = set()
        if gx > 0:
            neighbors.update(placed_grid[gy:gy + gsize, gx - 1])     # Gauche
        if gx + gsize < placed_grid.shape[1]:
            neighbors.update(placed_grid[gy:gy + gsize, gx + gsize]) # Droite
        if gy > 0:
            neighbors.update(placed_grid[gy - 1, gx:gx + gsize])     # Haut
        if gy + gsize < placed_grid.shape[0]:
            neighbors.update(placed_grid[gy + gsize, gx:gx + gsize]) # Bas
        neighbors.discard(-1)

        # +100 empêche pratiquement de coller deux fois la même photo côte à côte
        for n_idx in neighbors:
            scores[n_idx] += 100.0

        # Sélection, mise à jour du compteur et de la grille d'occupation
        best_idx = int(np.argmin(scores))
        usage_counts[best_idx] += 1.0
        placed_grid[gy:gy + gsize, gx:gx + gsize] = best_idx

        # Conversion BGR -> RGB brute (aucune retouche couleur), redimensionnement Lanczos et collage
        tile_rgb = cv2.cvtColor(tile_bgr_cache[best_idx], cv2.COLOR_BGR2RGB)
        psize = size * OUTPUT_SCALE
        resized_tile = Image.fromarray(tile_rgb).resize((psize, psize), Image.Resampling.LANCZOS)
        canvas.paste(resized_tile, (x * OUTPUT_SCALE, y * OUTPUT_SCALE))

    # --- F. Export PNG haute définition ---
    out_path = os.path.join(OUTPUT_DIR, f"kanagawa_v2_{THEME_DIR}.png")
    canvas.save(out_path, optimize=True)
    print(f"\nSUCCÈS ! Image enregistrée : {out_path} ({final_w}x{final_h} px)")


if __name__ == "__main__":
    main()
