"""
Script 05 — Génération de la mosaïque adaptative finale (100 % Satellite Brut).

Rôle dans le pipeline :
    Lit les descripteurs des tuiles satellites (`data/features_satellite/`) ainsi que
    les trois calques de l'estampe d'Hokusai préparés par `04_prepare_target.py`,
    découpe l'image en carrés de tailles variables (Quadtree), sélectionne pour
    chaque carré la photo satellite la plus cohérente sans aucune retouche de
    couleur, puis assemble et enregistre `output/kanagawa_v2_pure_satellite.png`
    (6144 x 4096 px).

"""

# Modules standards et bibliothèques de traitement d'image / calcul numérique
import os                # Gestion des chemins et création du dossier de sortie
import json              # Lecture des métadonnées `features_meta.json`
import cv2               # Lecture des tuiles (BGR), conversion BGR -> RGB et resize 4x4/16x16
import numpy as np       # Calculs matriciels, variances, percentiles et scores de matching
from PIL import Image    # Assemblage haute résolution sur canevas RGB et redimensionnement Lanczos
from tqdm import tqdm    # Barre de progression dans le terminal (n'affecte pas le résultat)

# Import centralisé des chemins depuis config.py :
# - DATA_V2_DIR  -> `data/features_satellite/`
# - OUTPUT_DIR   -> `output/`
# - TILE_SOURCES -> [("gsi", "data/tiles/gsi"), ("esri", "data/tiles/esri")]
from config import DATA_V2_DIR, OUTPUT_DIR, TILE_SOURCES

# ---------------------------------------------------------------------------
# 1. PARAMÈTRES DE GÉNÉRATION
# ---------------------------------------------------------------------------

OUT_FILENAME = "kanagawa_v2_pure_satellite.png"

# Découpage Quadtree (sur la grille de travail 1536 x 1024 px) :
# - MIN_BLOCK_SIZE : taille minimale des carrés (détails : écume, crête, barques)
# - MAX_BLOCK_SIZE : taille maximale des carrés (zones calmes : ciel)
# - OUTPUT_SCALE   : facteur d'agrandissement final (1536x1024 * 4 = 6144x4096 px)
MIN_BLOCK_SIZE = 16
MAX_BLOCK_SIZE = 128
OUTPUT_SCALE = 4

# Seuils de variance déclenchant la subdivision d'un carré en 4 plus petits carrés
MASK_VAR_THRESH = 0.025  # Variance du masque binaire Terre/Eau
LAB_VAR_THRESH = 0.016   # Variance combinée de clarté (L) et de couleur (a, b)

# Pondérations de la fonction de score (plus le score est bas, meilleure est la tuile)
SHAPE_WEIGHT = 1.25    # Accord géométrique avec le masque 16x16
COLOR_WEIGHT = 1.45    # Proximité de luminance et chrominance CIE Lab
PATTERN_WEIGHT = 0.35  # Accord du dégradé interne clair/sombre (grille 4x4)
SMOOTH_WEIGHT = 0.25   # Préférence pour des tuiles peu bruitées dans les zones calmes
REUSE_PENALTY = 0.026  # Pénalité décourageant la répétition fréquente d'une même tuile


# ---------------------------------------------------------------------------
# 2. DÉCOUPAGE ADAPTATIF EN QUADTREE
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
    """Découpe l'estampe en carrés de tailles variables selon les contours et contrastes Lab."""
    H, W = target_mask.shape
    blocks = []

    # Normalisation des canaux Lab autour de [0, 1] (L) et [-1, 1] (a, b) pour calculer
    # des variances comparables entre clarté et teintes.
    l_chan = target_lab[:, :, 0] / 255.0
    a_chan = (target_lab[:, :, 1] - 128.0) / 128.0
    b_chan = (target_lab[:, :, 2] - 128.0) / 128.0

    def subdivide(x, y, size):
        # Sécurité : ignore tout appel hors limites ou non carré / trop petit
        if x >= W or y >= H:
            return
        w_eff = min(size, W - x)
        h_eff = min(size, H - y)
        if w_eff != h_eff or w_eff < min_size:
            return

        # Mesure l'hétérogénéité interne du carré courant :
        # - `m_var`   : mélange entre zone sombre (vague) et claire (ciel/écume)
        # - `l_var`   : variations de clarté (luminance L)
        # - `c_var`   : variations de couleur (axes vert/rouge a + bleu/jaune b)
        # - `sal_max` : pic de saillance (présence d'un contour ou détail fort)
        m_var = float(np.var(target_mask[y:y + size, x:x + size]))
        l_var = float(np.var(l_chan[y:y + size, x:x + size]))
        c_var = float(
            np.var(a_chan[y:y + size, x:x + size])
            + np.var(b_chan[y:y + size, x:x + size])
        )
        sal_max = float(np.max(target_salience[y:y + size, x:x + size]))

        # Règle de subdivision en 4 :
        # 1. obligatoire tant que la taille dépasse `max_size` (ex. 512 -> 256 -> 128)
        # 2. sinon (si encore divisible), déclenchée par :
        #    - un mélange fort sur le masque Terre/Eau
        #    - un fort contraste global (luminance + 1,4 * chrominance)
        #    - ou un grand bloc (>= 64 px) contenant un détail saillant (> 0.35)
        #      avec une variance modérée (45 % du seuil) — capte Fuji, barques, crête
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
            # Bloc suffisamment homogène (ou taille minimale atteinte) : on le conserve
            blocks.append((x, y, size))

    # Pavage initial de 1536 x 1024 en 6 carrés racines de 512 x 512 px
    step = 512
    for y in range(0, H, step):
        for x in range(0, W, step):
            subdivide(x, y, step)

    return blocks


# ---------------------------------------------------------------------------
# 3. PROGRAMME PRINCIPAL : CHARGEMENT, SÉLECTION DES TUILES ET ASSEMBLAGE
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- A. Chargement des descripteurs satellites (script 03) et cibles (script 04) ---
    print("Chargement des descripteurs et cibles v2...")
    db_masks = np.load(os.path.join(DATA_V2_DIR, "features_masks_16.npy"))
    db_lab_4x4 = np.load(os.path.join(DATA_V2_DIR, "features_lab_4x4.npy"))
    db_stats = np.load(os.path.join(DATA_V2_DIR, "features_stats.npy"))
    with open(os.path.join(DATA_V2_DIR, "features_meta.json"), "r", encoding="utf-8") as f:
        db_meta = json.load(f)

    target_mask = np.load(os.path.join(DATA_V2_DIR, "target_mask.npy"))
    target_lab = np.load(os.path.join(DATA_V2_DIR, "target_lab.npy"))
    target_salience = np.load(os.path.join(DATA_V2_DIR, "target_salience.npy"))

    # --- B. Chargement des photos satellites en mémoire vive (RAM) ---
    # Reconstruit chaque chemin dynamiquement depuis `TILE_SOURCES` + `source` + `filename`
    # au lieu de lire `m["path"]` : fonctionne même après déplacement du dossier projet
    # et même sans relancer `03_build_tile_features.py`.
    source_dirs = dict(TILE_SOURCES)
    print(f"Mise en cache RAM de {len(db_meta)} tuiles satellites...")
    tile_bgr_cache = []
    for m in tqdm(db_meta, desc="Chargement RAM"):
        tile_path = os.path.join(source_dirs[m["source"]], m["filename"])
        img = cv2.imread(tile_path)
        if img is None:
            raise FileNotFoundError(f"Tuile introuvable ou illisible : {tile_path}")
        tile_bgr_cache.append(img)

    # --- C. Découpage de l'estampe cible en blocs Quadtree ---
    H, W = target_mask.shape
    blocks = build_quadtree(
        target_mask,
        target_lab,
        target_salience,
        MIN_BLOCK_SIZE,
        MAX_BLOCK_SIZE,
        MASK_VAR_THRESH,
        LAB_VAR_THRESH,
    )
    print(f"Quadtree : {len(blocks)} tuiles adaptatives (min={MIN_BLOCK_SIZE}px, max={MAX_BLOCK_SIZE}px)")

    # --- D. Pré-calcul des vecteurs normalisés de toute la base satellite ---
    # Aplatit chaque masque 16x16 en un vecteur de 256 valeurs float32 pour la comparaison vectorisée
    db_masks_flat = db_masks.reshape(len(db_masks), -1).astype(np.float32)

    # Normalisation de la clarté moyenne par percentiles [3 %, 98,5 %] :
    # étale toute la dynamique des photos satellites entre 0 (plus sombres) et 1 (plus claires)
    # sans être faussé par quelques tuiles extrêmes isolées.
    tile_l_mean = db_stats[:, 0]
    tile_l_p03, tile_l_p98 = np.percentile(tile_l_mean, [3, 98.5])
    tile_l_norm = np.clip((tile_l_mean - tile_l_p03) / (tile_l_p98 - tile_l_p03 + 1e-6), 0.0, 1.0)

    # Centrage des axes chromatiques (neutre = 128) et normalisation du contraste interne (L_std)
    tile_a_norm = (db_stats[:, 1] - 128.0) / 64.0
    tile_b_norm = (db_stats[:, 2] - 128.0) / 64.0
    tile_std_norm = np.clip(db_stats[:, 3] / 45.0, 0.0, 1.5)

    # Motif de luminance interne 4x4 centré sur la moyenne de chaque tuile :
    # compare la *répartition* clair/sombre (ex. haut clair / bas sombre), indépendamment du niveau global.
    tile_l_4 = db_lab_4x4[:, :, :, 0].reshape(len(db_meta), -1)
    tile_l_4_centered = (tile_l_4 - tile_l_4.mean(axis=1, keepdims=True)) / 64.0

    # Percentiles [2 %, 98 %] de la luminance de l'estampe cible pour aligner son contraste sur [0, 1]
    tgt_l_p02, tgt_l_p98 = np.percentile(target_lab[:, :, 0], [2, 98])

    # Identifiant unique par coordonnée géographique "z_x_y" (indépendant de la source GSI/Esri)
    # afin d'éviter de coller côte à côte deux vues du même endroit issues des deux sources.
    # `dict.fromkeys` préserve l'ordre de première apparition (numérotation déterministe).
    coord_keys = [f"{m['z']}_{m['x']}_{m['y']}" for m in db_meta]
    unique_coords = {k: i for i, k in enumerate(dict.fromkeys(coord_keys))}
    tile_coord_id = np.array([unique_coords[k] for k in coord_keys], dtype=np.int32)

    # Compteurs d'usage et grille d'occupation (en pas de MIN_BLOCK_SIZE) pour l'anti-adjacence
    usage_counts = np.zeros(len(db_meta), dtype=np.float32)
    coord_usage_counts = np.zeros(len(unique_coords), dtype=np.float32)
    placed_grid = np.full((H // MIN_BLOCK_SIZE, W // MIN_BLOCK_SIZE), -1, dtype=np.int32)

    # Canevas final haute résolution (1536*4 x 1024*4 = 6144 x 4096 px)
    final_w, final_h = W * OUTPUT_SCALE, H * OUTPUT_SCALE
    canvas = Image.new("RGB", (final_w, final_h), (0, 0, 0))

    # --- E. Boucle de sélection et d'assemblage bloc par bloc ---
    for (x, y, size) in tqdm(blocks, desc="100% Satellite Brut"):
        # Masque cible réduit à 16x16 pour correspondre au format de `db_masks_flat`
        m_block = target_mask[y:y + size, x:x + size].astype(np.float32)
        m_16 = cv2.resize(m_block, (16, 16), interpolation=cv2.INTER_AREA) if size != 16 else m_block
        m_flat = m_16.flatten()

        # Statistiques Lab et motif interne 4x4 du bloc cible courant
        lab_block = target_lab[y:y + size, x:x + size]
        lab_4 = cv2.resize(lab_block, (4, 4), interpolation=cv2.INTER_AREA)
        tgt_lab_mean = lab_block.mean(axis=(0, 1))

        tgt_l_norm = float(np.clip((tgt_lab_mean[0] - tgt_l_p02) / (tgt_l_p98 - tgt_l_p02 + 1e-6), 0.0, 1.0))
        tgt_a_norm = float((tgt_lab_mean[1] - 128.0) / 64.0)
        tgt_b_norm = float((tgt_lab_mean[2] - 128.0) / 64.0)
        tgt_l_std = float(np.std(lab_block[:, :, 0]))

        tgt_l_4 = lab_4[:, :, 0].flatten()
        tgt_l_4_centered = (tgt_l_4 - tgt_l_4.mean()) / 64.0

        # 1. Distance géométrique Terre/Eau (écart absolu moyen sur les 256 cases du masque)
        shape_diffs = np.mean(np.abs(db_masks_flat - m_flat), axis=1)
        if float(np.mean(m_flat)) > 0.94:
            # Si le bloc cible est quasi totalement clair (> 94 %), pénalise les tuiles trop marines
            shape_diffs = shape_diffs + np.clip(0.94 - db_masks_flat.mean(axis=1), 0.0, 1.0) * 0.85

        # 2. Distance perceptuelle Lab (privilégie la clarté : 1.20 contre 0.40 pour la teinte)
        lum_diffs = np.abs(tile_l_norm - tgt_l_norm)
        chroma_diffs = np.sqrt((tile_a_norm - tgt_a_norm) ** 2 + (tile_b_norm - tgt_b_norm) ** 2)
        color_diffs = 1.20 * lum_diffs + 0.40 * chroma_diffs

        # 3. Distance du motif interne 4x4 (orientation des zones claires et sombres)
        pattern_diffs = np.mean(np.abs(tile_l_4_centered - tgt_l_4_centered), axis=1)

        # 4. Pénalité de bruit interne dans les zones calmes (ex. grands carrés du ciel)
        is_calm = max(0.0, 1.0 - (tgt_l_std / 22.0))
        calm_factor = is_calm * (1.6 if size >= 64 else 0.5)
        smooth_diffs = calm_factor * tile_std_norm

        # 5. Pénalité de réutilisation (renforcée sur les grands carrés très visibles à l'œil)
        size_mult = 3.2 if size >= 64 else (1.5 if size >= 32 else 1.0)
        rep_penalty = (
            (usage_counts * 0.75 + coord_usage_counts[tile_coord_id] * 0.25)
            * REUSE_PENALTY
            * size_mult
        )

        # Score total combinant les 5 critères (la tuile gagnante minimise ce score)
        scores = (
            SHAPE_WEIGHT * shape_diffs
            + COLOR_WEIGHT * color_diffs
            + PATTERN_WEIGHT * pattern_diffs
            + SMOOTH_WEIGHT * smooth_diffs
            + rep_penalty
        )

        # 6. Anti-adjacence stricte : relève les tuiles déjà posées sur les 4 côtés
        gx, gy = x // MIN_BLOCK_SIZE, y // MIN_BLOCK_SIZE
        gsize = size // MIN_BLOCK_SIZE
        neighbors = set()
        if gx > 0:
            neighbors.update(placed_grid[gy:gy + gsize, gx - 1])               # Bord gauche
        if gx + gsize < placed_grid.shape[1]:
            neighbors.update(placed_grid[gy:gy + gsize, gx + gsize])           # Bord droit
        if gy > 0:
            neighbors.update(placed_grid[gy - 1, gx:gx + gsize])               # Bord haut
        if gy + gsize < placed_grid.shape[0]:
            neighbors.update(placed_grid[gy + gsize, gx:gx + gsize])           # Bord bas
        neighbors.discard(-1)  # Ignore les cases encore vides

        if neighbors:
            # +100 interdit pratiquement de coller deux fois exactement la même image
            for n_idx in neighbors:
                scores[n_idx] += 100.0
            # +25 évite de coller le même lieu géographique vu par les deux sources (GSI/Esri)
            for c_id in {tile_coord_id[n] for n in neighbors}:
                scores[tile_coord_id == c_id] += 25.0

        # Sélection de la meilleure tuile et mise à jour des compteurs et de la grille
        best_idx = int(np.argmin(scores))
        usage_counts[best_idx] += 1.0
        coord_usage_counts[tile_coord_id[best_idx]] += 1.0
        placed_grid[gy:gy + gsize, gx:gx + gsize] = best_idx

        # Conversion BGR (OpenCV) -> RGB (Pillow) sans aucune retouche colorimétrique (rendu brut),
        # puis redimensionnement haute qualité (LANCZOS) et collage à sa position finale.
        tile_rgb = cv2.cvtColor(tile_bgr_cache[best_idx], cv2.COLOR_BGR2RGB)
        psize = size * OUTPUT_SCALE
        resized_tile = Image.fromarray(tile_rgb).resize((psize, psize), Image.Resampling.LANCZOS)
        canvas.paste(resized_tile, (x * OUTPUT_SCALE, y * OUTPUT_SCALE))

    # --- F. Export PNG haute définition ---
    out_path = os.path.join(OUTPUT_DIR, OUT_FILENAME)
    canvas.save(out_path, optimize=True)
    print(f"\nImage finale enregistrée : {out_path} ({final_w}x{final_h} px)")


if __name__ == "__main__":
    main()
