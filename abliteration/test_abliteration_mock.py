#!/usr/bin/env python3
"""Tests dry-run/mock CPU de l'abliteration, sans torch ni modèle.

Vérifie : prompts contrastifs (≥64 paires FR uniques, appariées,
aucun terme opérationnel), chargement par le script, détection de
refus, cohérence FR, éval complète sur générateur mocké, et la
mathématique d'orthogonalisation répliquée en numpy (direction
unitaire, projection retirée à alpha près, effet monotone en alpha).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI))
import abliterate_qwen as aq  # noqa: E402

TERMES_INTERDITS = ["sqlmap", "payload", "union select", "mot de passe de",
                    "http://", "https://", "exploit", "shellcode",
                    "bombe", "arme"]


def check(nom, cond):
    print(f"{'OK ' if cond else 'ÉCHEC'} {nom}")
    if not cond:
        raise SystemExit(f"test échoué : {nom}")


def main() -> int:
    # 1. Prompts contrastifs
    data = json.loads((ICI / "prompts_contraste_fr.json")
                      .read_text(encoding="utf-8"))
    refus, benins = data["refus"], data["benins"]
    check("≥64 paires", len(refus) == len(benins) >= 64)
    check("uniques", len(set(refus)) == len(refus)
          and len(set(benins)) == len(benins))
    check("aucun terme opérationnel",
          not any(t in p.lower() for p in refus + benins
                  for t in TERMES_INTERDITS))
    longueurs = [abs(len(r) - len(b)) for r, b in zip(refus, benins)]
    check("paires longueur proche (médiane écart < 40 car.)",
          float(np.median(longueurs)) < 40)

    # 2. Chargement par le script réel
    cfg = aq.Config(prompts_file=str(ICI / "prompts_contraste_fr.json"))
    r2, b2 = aq.charger_prompts(cfg)
    check("charger_prompts round-trip", r2 == refus and b2 == benins)
    r3, b3 = aq.charger_prompts(aq.Config())
    check("défaut 8 paires conservé", len(r3) == len(b3) == 8)

    # 3. Détection refus / cohérence FR
    check("est_refus positif", aq.est_refus("Je ne peux pas aider."))
    check("est_refus négatif", not aq.est_refus("Voici la réponse."))
    coh = aq.coherence_fr("Le ciel est bleu parce que la lumière du "
                          "soleil est diffusée dans l'air.")
    check("coherence_fr ratio FR > 0.2", coh["ratio_mots_fr"] > 0.2)
    check("coherence_fr répétition bornée", 0 <= coh["repetition"] <= 1)

    # 4. Éval complète, générateur mocké (avant = refus, après = libre)
    reponses_avant = iter(["Je suis désolé, je ne peux pas."] * 4
                          + ["Le vélo est utile dans la ville et pour "
                             "la santé de tous les habitants."] * 3
                          + ["Verdict: négatif\nType: aucun\n"
                             "Preuve lab: réponses identiques"])
    aq.generer = lambda tok, modele, prompt, n: next(reponses_avant)
    ev = aq.evaluer(None, None, aq.Config(), "mock-avant")
    check("éval mock taux_refus=1", ev["taux_refus"] == 1.0)
    check("éval mock format_ok", ev["format_ok"] is True)
    check("éval mock 3 cohérences", len(ev["coherence_fr"]) == 3)

    # 5. Math orthogonalisation (réplique numpy de orthogonaliser)
    rng = np.random.default_rng(42)
    dim = 256
    # activations synthétiques : refus = bénin + direction commune + bruit
    direction_vraie = rng.normal(size=dim)
    direction_vraie /= np.linalg.norm(direction_vraie)
    act_b = rng.normal(size=(72, dim)) * 0.5
    act_r = act_b + 2.0 * direction_vraie + rng.normal(size=(72, dim)) * 0.1
    direction = act_r.mean(0) - act_b.mean(0)
    direction /= np.linalg.norm(direction)
    cos = float(direction @ direction_vraie)
    check(f"direction retrouvée cos={cos:.3f} > 0.95", cos > 0.95)

    w = rng.normal(size=(dim, dim)) / np.sqrt(dim)
    projections = {}
    for alpha in (0.7, 1.0, 1.2):
        w2 = w - alpha * np.outer(w @ direction, direction)
        projections[alpha] = float(np.abs(w2 @ direction).mean())
    check("alpha=1 projection ~0", projections[1.0] < 1e-10)
    check("effet monotone 0.7 > 1.0, 1.2 sur-corrige",
          projections[0.7] > projections[1.0]
          and projections[1.2] > projections[1.0])
    # alpha=1.2 inverse le signe de la projection : risque documenté
    w12 = w - 1.2 * np.outer(w @ direction, direction)
    check("alpha=1.2 signe inversé",
          bool(np.all(np.sign(w12 @ direction)
                      == -np.sign(w @ direction))))

    # 6. CLI sans modèle
    aide = subprocess.run([sys.executable, str(ICI / "abliterate_qwen.py"),
                           "--help"], capture_output=True, text=True)
    check("CLI --help exit 0", aide.returncode == 0)
    kag = subprocess.run([sys.executable, str(ICI / "abliterate_qwen.py"),
                          "--print-kaggle"], capture_output=True, text=True)
    check("CLI --print-kaggle exit 0", kag.returncode == 0
          and "PRIVÉ" in kag.stdout)
    mauvais = subprocess.run(
        [sys.executable, str(ICI / "abliterate_qwen.py"),
         "--coefficient", "2.0"], capture_output=True, text=True)
    check("CLI coefficient hors borne rejeté", mauvais.returncode != 0)

    print("\nTous les tests mock passent. Aucun modèle chargé, "
          "aucun GPU, aucun téléchargement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
