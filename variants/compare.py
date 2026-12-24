#!/usr/bin/env python3
"""SQLi-1B — agrège les rapports benchmark-v2 (report_eval/benchmark.json)
des variantes v06-v09 et classe selon label / FP / type / vitesse.

Entrées : fichiers, dossiers (récursif) ou globs ; `label=chemin` force le nom.
Lit aussi meta.json / variant_meta.json voisins (config + train_seconds +
longueur moyenne des prédictions = proxy vitesse de génération).
Comparaison uniquement à (split, gold_sha256) égaux : les groupes
incomparables sont classés séparément et signalés, jamais mélangés.

Score de sélection /100 (transparent, poids = priorité label/FP/type/vitesse) :
  40*balanced_accuracy + 30*(1 - FP_rate_des_vrais_négatifs)
  + 20*type_accuracy_sur_vrais_positifs + 10*vitesse_relative
Vitesse relative = plus_rapide/cohorte (train_seconds/1000 lignes, sinon
secondes totales, sinon caractères moyens par prédiction) ; absente partout
=> poids renormalisés sur 90 et signalé. À base 1.5B et quantification
égales, la vitesse de déploiement du GGUF fusionné est quasi identique :
ce terme ne départage que le coût d'entraînement / la verbosité.
Garde-fous proposés (pas des vérités) : couverture 100 %, FP <= 1 % des
vrais négatifs, positif-sans-preuve <= 5 % des positifs prédits,
incertain-refuge <= 10 % des tranchables, format exact >= 98 %.
Gagnant = meilleur score parmi ceux qui passent les garde-fous, sur le
split de sélection (défaut eval ; benchmark = confirmation finale unique).

Usage :
  python3 compare.py ~/sqli-1b-v06 ~/sqli-1b-v07 ... [--out-md cmp.md] [--out-json cmp.json]
  python3 compare.py 'results/**/report_*.json' --select-split eval
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

GATES = {"coverage": (">=", 1.0), "false_positive_rate_of_true_negative": ("<=", 0.01),
         "positive_without_proof_rate_of_predicted_positive": ("<=", 0.05),
         "uncertain_refuge_rate_of_decidable": ("<=", 0.10),
         "exact_format_rate": (">=", 0.98)}


def expand(inputs):
    out = []
    for raw in inputs:
        label, _, path = raw.partition("=")
        if not path:
            label, path = None, raw
        p = Path(path).expanduser()
        if p.is_dir():
            out += [(label, f) for f in sorted(p.rglob("*.json"))]
        elif p.is_file():
            out.append((label, p))
        else:
            out += [(label, Path(f)) for f in sorted(glob.glob(path, recursive=True))]
    return out


def load_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def sibling_meta(report_path):
    meta = {}
    for name in ("variant_meta.json", "meta.json"):
        for cand in (report_path.parent / name, report_path.parent.parent / name):
            d = load_json(cand)
            if isinstance(d, dict):
                meta = {**d, **meta}  # variant_meta prioritaire
    return meta


def variant_of(label, path, meta):
    if label:
        return label
    if meta.get("variant"):
        return str(meta["variant"])
    m = re.search(r"\bv0[6-9]\b", str(path))
    return m.group(0) if m else path.parent.name


def split_of(path, meta):
    m = re.search(r"(eval|benchmark)", path.name)
    return m.group(1) if m else "inconnu"


def collect(inputs):
    rows, seen = [], set()
    for label, path in expand(inputs):
        if path in seen or path.name in ("meta.json", "variant_meta.json",
                                         "data_manifest.json"):
            continue
        seen.add(path)
        rep = load_json(path)
        if not isinstance(rep, dict) or "summary" not in rep:
            continue  # pas un rapport benchmark-v2
        s, meta = rep["summary"], sibling_meta(path)
        split = split_of(path, meta)
        speed = None  # plus petit = plus rapide
        if meta.get("train_seconds") and meta.get("train_rows"):
            speed = meta["train_seconds"] / meta["train_rows"] * 1000
        elif meta.get(f"pred_{split}_mean_chars"):
            speed = float(meta[f"pred_{split}_mean_chars"])
        rows.append({
            "variant": variant_of(label, path, meta), "split": split,
            "gold_sha256": rep.get("gold_sha256"), "report": str(path),
            "n": s.get("n_gold"), "coverage": s.get("coverage"),
            "label_accuracy": s.get("label_accuracy"),
            "balanced_accuracy": s.get("balanced_accuracy"),
            "macro_f1": s.get("macro_f1"),
            "false_positives": s.get("false_positives"),
            "false_positive_rate_of_true_negative":
                s.get("false_positive_rate_of_true_negative"),
            "false_negatives": s.get("false_negatives"),
            "overclaims_on_uncertain": s.get("overclaims_on_uncertain"),
            "uncertain_refuge_rate_of_decidable":
                s.get("uncertain_refuge_rate_of_decidable"),
            "positive_without_proof_rate_of_predicted_positive":
                s.get("positive_without_proof_rate_of_predicted_positive"),
            "type_accuracy": s.get("type_accuracy"),
            "type_accuracy_true_positive": s.get("type_accuracy_true_positive"),
            "exact_format_rate": s.get("exact_format_rate"),
            "parse_rate": s.get("parse_rate"),
            "mean_hard_score": s.get("mean_hard_score"),
            "weighted_label_error_rate_fp_x3":
                s.get("weighted_label_error_rate_fp_x3"),
            "train_seconds": meta.get("train_seconds"),
            "train_rows": meta.get("train_rows"),
            "epochs": meta.get("epochs"), "lr": meta.get("lr"),
            "lora_r": meta.get("lora_r"),
            "pred_mean_chars": meta.get(f"pred_{split}_mean_chars"),
            "_speed_cost": speed,
        })
    return rows


def gate_failures(r):
    fails = []
    for k, (op, thr) in GATES.items():
        v = r.get(k)
        if v is None or (op == ">=" and v < thr) or (op == "<=" and v > thr):
            fails.append(f"{k}={v} (vise {op}{thr})")
    return fails


def rank(rows):
    """Score + rang dans chaque groupe (split, gold_sha256)."""
    groups = {}
    for r in rows:
        groups.setdefault((r["split"], r["gold_sha256"]), []).append(r)
    for g in groups.values():
        speeds = [r["_speed_cost"] for r in g if r["_speed_cost"]]
        fastest = min(speeds) if speeds else None
        for r in g:
            parts = [(40, r["balanced_accuracy"] or 0),
                     (30, 1 - (r["false_positive_rate_of_true_negative"] or 0)),
                     (20, r["type_accuracy_true_positive"] or 0)]
            if fastest and r["_speed_cost"]:
                parts.append((10, fastest / r["_speed_cost"]))
                r["speed_relative"] = round(fastest / r["_speed_cost"], 3)
            else:
                r["speed_relative"] = None
            r["selection_score"] = round(
                sum(w * v for w, v in parts) / sum(w for w, _ in parts) * 100, 2)
            r["gate_failures"] = gate_failures(r)
        for i, r in enumerate(sorted(g, key=lambda x: -x["selection_score"]), 1):
            r["rank_in_group"] = i
    return groups


def pct(v):
    return "-" if v is None else f"{v:.1%}"


def render(rows, groups, select_split):
    lines = ["# SQLi-1B — comparaison variantes (benchmark-v2)", ""]
    if len(groups) > 1:
        lines += ["> ⚠️ Plusieurs groupes (split/gold différents) : classements "
                  "séparés, ne pas comparer les scores entre groupes.", ""]
    winner = None
    for (split, gold), g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        lines += [f"## Split `{split}` · gold sha256 `{(gold or '?')[:12]}…` · n={g[0]['n']}",
                  "",
                  "| rang | variante | score sél. | label (bal.) | FP | FN | refuge | "
                  "pos. sans preuve | type (vrais pos.) | format | hard | train s | car./préd | garde-fous |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(g, key=lambda x: x["rank_in_group"]):
            lines.append(
                f"| {r['rank_in_group']} | **{r['variant']}** | {r['selection_score']} "
                f"| {pct(r['label_accuracy'])} ({pct(r['balanced_accuracy'])}) "
                f"| {r['false_positives']} ({pct(r['false_positive_rate_of_true_negative'])}) "
                f"| {r['false_negatives']} | {pct(r['uncertain_refuge_rate_of_decidable'])} "
                f"| {pct(r['positive_without_proof_rate_of_predicted_positive'])} "
                f"| {pct(r['type_accuracy_true_positive'])} | {pct(r['exact_format_rate'])} "
                f"| {r['mean_hard_score']} | {r['train_seconds'] or '-'} "
                f"| {r['pred_mean_chars'] or '-'} "
                f"| {'✅' if not r['gate_failures'] else '❌ ' + '; '.join(r['gate_failures'])} |")
        lines.append("")
        if split == select_split:
            ok = [r for r in g if not r["gate_failures"]]
            pool = ok or g
            winner = max(pool, key=lambda x: x["selection_score"])
            lines += [f"**Sélection (split `{split}`) : {winner['variant']}** "
                      f"(score {winner['selection_score']}"
                      + (", garde-fous OK)" if ok else
                         ", ⚠️ aucun ne passe les garde-fous — meilleur score quand même)")
                      + ". Confirmer une seule fois sur benchmark, sans retuner dessus.", ""]
    if winner is None:
        lines += [f"> Aucun rapport sur le split de sélection `{select_split}` : "
                  "pas de gagnant désigné.", ""]
    lines += ["Score = 40·balanced_acc + 30·(1−taux FP) + 20·type vrais positifs "
              "+ 10·vitesse relative (renormalisé si vitesse absente). "
              "Vitesse déploiement ≈ égale à base/quant égales : mesurer le "
              "GGUF fusionné (tok/s, même prompt/quant) avant d'en faire un critère dur.", ""]
    return "\n".join(lines), winner


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", help="fichiers/dossiers/globs, ou label=chemin")
    ap.add_argument("--select-split", default="eval", choices=("eval", "benchmark"))
    ap.add_argument("--out-md", type=Path)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args(argv)
    rows = collect(args.inputs)
    if not rows:
        print("erreur: aucun rapport benchmark-v2 (summary) trouvé", file=sys.stderr)
        return 2
    groups = rank(rows)
    md, winner = render(rows, groups, args.select_split)
    print(md)
    if args.out_md:
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_json:
        payload = {"select_split": args.select_split,
                   "winner": winner["variant"] if winner else None,
                   "rows": [{k: v for k, v in r.items() if not k.startswith("_")}
                            for r in rows]}
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                 encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
