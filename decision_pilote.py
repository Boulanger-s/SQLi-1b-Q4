#!/usr/bin/env python3
"""Décision mécanique pilote v30 vs v28-opt2 (préparé 2026-12-26 03:53).

Lit meta_pilot.json (et, si fourni, celui de v28-opt2), applique les
critères déjà écrits dans kernel-v30/README.md et imprime un verdict.
Ne lance rien, ne pousse rien : la commande suivante est affichée,
l'exécution reste la décision de 08:00. Aucun benchmark n'est lu.
"""
import argparse, json, sys

FORMAT_MIN = 0.98          # README v30 : format >= 98 %
LABEL_V05 = 0.84           # v0.5 mesuré, 200 cas (référence sans opt2)
MARGE_NETTE = 0.02         # < 2 pts sur 200 cas = non concluant (4 cas)
GARDE_H = 7.5              # garde-temps par défaut des kernels
SESSION_H = 12.0           # limite session Kaggle
EVAL_RESERVE_H = 1.5       # éval complet + export à caser dans la session
T4_GIB = 14.56

def scores(meta):
    try:
        return meta["eval_scores"]["eval"]
    except (KeyError, TypeError):
        return None

def valider(meta, nom):
    """Retourne la liste des blocages durs (meta inutilisable)."""
    blocages = []
    if not isinstance(meta, dict):
        return [f"{nom}: meta non-objet"]
    if meta.get("pilot") is not True:
        blocages.append(f"{nom}: pilot != true ({meta.get('pilot')!r})")
    if meta.get("global_step") != 500:
        blocages.append(f"{nom}: global_step={meta.get('global_step')!r} != 500")
    s = scores(meta)
    if s is None:
        blocages.append(f"{nom}: eval_scores.eval absent (éval non finie ? "
                        "meta_partial seul ne suffit pas pour décider)")
    else:
        if s.get("n") != 200:
            blocages.append(f"{nom}: éval n={s.get('n')!r} != 200")
        for champ in ("label_acc", "format_rate", "fp", "type_acc_extraction"):
            if s.get(champ) is None:
                blocages.append(f"{nom}: {champ} absent/None")
    if meta.get("estimated_full_3000_steps_hours") is None:
        blocages.append(f"{nom}: estimated_full_3000_steps_hours absent")
    return blocages

def decider(v30, opt2=None):
    blocages = valider(v30, "v30") + (valider(opt2, "v28-opt2") if opt2 else [])
    if blocages:
        return {"verdict": "BLOQUE", "raisons": blocages, "suite": None}
    s, raisons, inconclusif = scores(v30), [], []
    if v30.get("sparse_fallbacks"):
        inconclusif.append(f"sparse_fallbacks={v30['sparse_fallbacks']} > 0 : "
                           "à expliquer avant de conclure (README)")
    if s["format_rate"] < FORMAT_MIN:
        raisons.append(f"format {s['format_rate']:.3f} < {FORMAT_MIN}")
    pic = v30.get("peak_memory_reserved_gib") or v30.get("peak_memory_allocated_gib")
    if pic is not None and pic > T4_GIB:
        raisons.append(f"mémoire pic {pic} Gio > T4 {T4_GIB} Gio (incohérent)")
    duree = v30["estimated_full_3000_steps_hours"]
    if duree > SESSION_H - EVAL_RESERVE_H:
        raisons.append(f"run complet estimé {duree} h : ne tient pas dans la "
                       f"session {SESSION_H} h éval/export compris")
    elif duree > GARDE_H:
        inconclusif.append(f"run complet estimé {duree} h > garde {GARDE_H} h : "
                           "trancher MAX_LEN 768 ou garde 9,5 h depuis ce "
                           "chiffre, pas au feeling (README)")
    lf, ll = v30.get("loss_first"), v30.get("loss_mean_last_5")
    if lf is not None and ll is not None and ll >= lf:
        inconclusif.append(f"loss non décroissante (premier {lf}, moy. 5 "
                           f"derniers {ll}) : vérifier avant run complet")
    if opt2:
        o = scores(opt2)
        if s["label_acc"] < o["label_acc"]:
            raisons.append(f"label v30 {s['label_acc']:.3f} < opt2 {o['label_acc']:.3f}")
        if s["fp"] > o["fp"]:
            raisons.append(f"FP v30 {s['fp']} > opt2 {o['fp']} (base {s['fp_base']})")
        if s["type_acc_extraction"] < o["type_acc_extraction"]:
            raisons.append(f"type extraction v30 {s['type_acc_extraction']:.3f} "
                           f"< opt2 {o['type_acc_extraction']:.3f}")
    else:
        delta = s["label_acc"] - LABEL_V05
        if delta <= 0:
            raisons.append(f"label {s['label_acc']:.3f} <= v0.5 {LABEL_V05} "
                           "(pas de hausse, sans référence opt2)")
        elif delta < MARGE_NETTE:
            inconclusif.append(f"label {s['label_acc']:.3f} = v0.5 +{delta:.3f} : "
                               "hausse non nette sur 200 cas, pilote opt2 "
                               "recommandé avant de trancher")
    if raisons:
        return {"verdict": "V28_OPT2", "raisons": raisons + inconclusif,
                "suite": "run complet v28-opt2 (kernel-v28-opt2/README.md), "
                         "échec v30 documenté, aucun réglage sur benchmark"}
    if inconclusif:
        return {"verdict": "INCONCLUSIF", "raisons": inconclusif,
                "suite": "trancher les points ci-dessus avant tout run complet"}
    return {"verdict": "V30_GAGNE",
            "raisons": [f"label {s['label_acc']:.3f}, FP {s['fp']}/{s['fp_base']}, "
                        f"format {s['format_rate']:.3f}, extraction "
                        f"{s['type_acc_extraction']:.3f}, run complet estimé "
                        f"{duree} h"],
            "suite": "run complet v30 (kernel-v30/README.md, make_pilot_kernel.py --full)"}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("meta_v30")
    ap.add_argument("--meta-opt2", default=None)
    a = ap.parse_args()
    with open(a.meta_v30, encoding="utf-8") as f:
        v30 = json.load(f)
    if a.meta_opt2:
        with open(a.meta_opt2, encoding="utf-8") as f:
            opt2 = json.load(f)
    else:
        opt2 = None
    d = decider(v30, opt2)
    print(json.dumps(d, ensure_ascii=False, indent=2))
    return 0 if d["verdict"] in ("V30_GAGNE", "V28_OPT2") else 2

if __name__ == "__main__":
    sys.exit(main())
