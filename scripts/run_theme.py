import os
import sys
import shutil
import argparse
import subprocess

from config import BASE_DIR, CORPUS_DIR, SCRIPTS_DIR


def main():
    parser = argparse.ArgumentParser(
        description="Télécharge (optionnel), nettoie, indexe et génère une mosaïque thématique."
    )
    parser.add_argument("theme", help="Nom du thème (ex. db_bts2)")
    parser.add_argument("url", nargs="?", help="Lien Pinterest optionnel")
    parser.add_argument("--range", dest="dl_range", default="1-80", help="Plage gallery-dl (défaut : 1-80)")
    parser.add_argument(
        "--cookies",
        default=os.path.join(BASE_DIR, "cookies.txt"),
        help="Chemin vers cookies.txt (défaut : cookies.txt à la racine)",
    )
    args = parser.parse_args()

    raw_dir = os.path.join(CORPUS_DIR, args.theme, "raw")

    if args.url:
        if not os.path.isfile(args.cookies):
            raise FileNotFoundError(f"Fichier cookies introuvable : {args.cookies}")

        gdl = shutil.which("gallery-dl")
        cmd = [gdl] if gdl else [sys.executable, "-m", "gallery_dl"]
        cmd += ["--cookies", args.cookies, "--range", args.dl_range, "-d", raw_dir, args.url]

        print(f"=== 1/4 - Téléchargement ({args.theme}, plage {args.dl_range}) ===")
        res = subprocess.run(cmd)
        if res.returncode != 0:
            print(f"Attention : gallery-dl a renvoyé le code {res.returncode} (échec partiel possible).")
            has_files = os.path.isdir(raw_dir) and any(files for _, _, files in os.walk(raw_dir))
            if not has_files:
                sys.exit(res.returncode)
    else:
        print(f"=== 1/4 - Sans URL : réutilisation de '{raw_dir}' ===")

    steps = [
        ("2/4 - Normalisation", "normalize_raw_images.py"),
        ("3/4 - Extraction des features", "build_theme_features_v2.py"),
        ("4/4 - Génération de la mosaïque", "generate_theme_v2.py"),
    ]
    for label, script_name in steps:
        print(f"\n=== {label} ({script_name}) ===")
        subprocess.run([sys.executable, os.path.join(SCRIPTS_DIR, script_name), args.theme], check=True)


if __name__ == "__main__":
    main()
