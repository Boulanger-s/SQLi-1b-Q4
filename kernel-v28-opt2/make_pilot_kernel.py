#!/usr/bin/env python3
"""Génère les scripts Kaggle autonomes v28-opt2 (pilote ou run complet).

Kaggle exécute un script sans arguments ni variables d'environnement
personnalisées via notre helper : on préfixe donc kernel_v28_opt2.py avec
l'environnement voulu et --train, dans un fichier unique à pousser.
Usage:
  python3 make_pilot_kernel.py          # pilote 500 steps
  python3 make_pilot_kernel.py --full   # run complet, sans PILOT
"""
import pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
PILOT_HEADER = '''# Pilote v28-opt2 généré par make_pilot_kernel.py — ne pas éditer à la main.
import os, sys
os.environ["PILOT"] = "1"
os.environ.setdefault("MAX_STEPS", "500")
sys.argv = [sys.argv[0], "--train"]
'''
FULL_HEADER = '''# Run complet v28-opt2 généré par make_pilot_kernel.py --full — ne pas éditer.
import os, sys
os.environ.pop("PILOT", None)
os.environ.pop("MAX_STEPS", None)
sys.argv = [sys.argv[0], "--train"]
'''

def build(full=False, out=None):
    name = "kernel_v28_opt2_full.py" if full else "kernel_v28_opt2_pilot.py"
    out = pathlib.Path(out or HERE / name)
    out.write_text((FULL_HEADER if full else PILOT_HEADER)
                   + (HERE / "kernel_v28_opt2.py").read_text())
    return out

if __name__ == "__main__":
    print(build(full="--full" in sys.argv[1:]))
