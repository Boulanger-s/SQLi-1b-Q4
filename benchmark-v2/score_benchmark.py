#!/usr/bin/env python3
"""SQLi-1B benchmark v2 — hard scorer (lab / synthétique uniquement).

Entrées
-------
Gold (JSONL), schémas tolérés (benchmark-v1, day1/eval, dataset-v1) :
  {"id": ..., "label": "positif|negatif|incertain",
   "input": {"context": ..., "db_suspected": ..., ...},
   "expected_type": "error-based"}                      # benchmark-v1
  {"id": ..., "label": ..., "input": {...},
   "output": {"type": "boolean", ...}}                  # day1 / dataset
  Champs optionnels de stratification : family/famille/category,
  context, db/db_suspected (sinon lus dans input ; family retombe sur
  le type attendu canonique, signalé par family_source="expected_type").

Prédictions (JSONL) : {"id": ..., "text": "<JSON, fences/prose tolérés>"}
                   ou {"id": ..., "output": {...} | "<JSON>"}.
Sortie modèle attendue, exactement 6 clés :
  hypothese, type, test, resultat_attendu, interpretation, prochaine_etape
  hypothese = "positif: <type>" | "negatif: aucun" | "incertain: a-confirmer"

Score dur par cas (déterministe, sans juge sémantique)
------------------------------------------------------
Base /100 : format 20 + label 45 + type 25 + preuve 10.
  - label adjacent (incertain sur cas tranchable, ou l'inverse) : crédit
    partiel seulement ; positif<->negatif : 0.
  - type canonique (alias boolean/time/union/a-confirmer normalisés) :
    exact 25 ; direction positive juste mais famille fausse : 5.
  - preuve : test spécifique 4, resultat_attendu observable 3,
    interpretation reliée à un marqueur différentiel/observable 3.
    Champs vides, courts ou génériques ("à vérifier"...) : 0.
Pénalités (soustraites, score plancher -100) :
  - FAUX POSITIF strict (vrai negatif -> predit positif) : -30, et poids 3
    dans weighted_label_error (tout autre erreur de label : poids 1,
    sauf sur-affirmation incertain->positif : poids 2, -20).
  - POSITIF SANS PREUVE : predit positif mais preuve < 6/10 ou aucun
    marqueur différentiel/observable : -15 (même si le label est juste).
  - INCERTAIN REFUGE : vrai label tranchable, predit incertain, alors que
    les champs sont remplis concrètement (preuve >= 6/10) : -10.
    (Incertain correct sur vrai incertain : aucune pénalité.)
  - Incohérence hypothese/type (positif+aucun, negatif+type concret,
    suffixe d'hypothese != type...) : -5.
Prédiction manquante : 0. Doublons d'id : la première gagne, les autres
sont comptés. Ids inconnus / lignes malformées : comptés, jamais scorés.

Usage
-----
  python3 score_benchmark.py GOLD.jsonl PRED.jsonl \
      [--out-json report.json] [--out-md report.md] \
      [--leak-check TRAIN.jsonl ...] [--strict]
  --strict : exit 1 si manquantes/doublons/inconnus/malformées/fuite.
  Erreurs d'usage ou gold invalide : exit 2.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

SCORER_VERSION = "benchmark-v2-hard-1.0"
REQUIRED_KEYS = ("hypothese", "type", "test", "resultat_attendu",
                 "interpretation", "prochaine_etape")
LABELS = ("positif", "negatif", "incertain")
LABEL_ALIASES = {
    "positif": "positif", "positive": "positif", "pos": "positif",
    "negatif": "negatif", "negative": "negatif", "neg": "negatif",
    "incertain": "incertain", "uncertain": "incertain",
    "a-confirmer": "incertain", "a_confirmer": "incertain",
    "inconnu": "incertain", "unknown": "incertain",
}
TYPE_ALIASES = {
    "boolean": "boolean-based", "boolean-based": "boolean-based",
    "bool": "boolean-based",
    "time": "time-based", "time-based": "time-based",
    "union": "union-based", "union-based": "union-based",
    "error": "error-based", "error-based": "error-based",
    "second-order": "second-order", "second_order": "second-order",
    "secondorder": "second-order",
    "aucun": "aucun", "none": "aucun", "no": "aucun",
    "a-confirmer": "incertain", "a_confirmer": "incertain",
    "incertain": "incertain", "uncertain": "incertain",
}
KEY_ALIASES = {  # clés modèle accentuées / variantes -> canonique
    "hypothese": "hypothese", "hypothesis": "hypothese",
    "type": "type", "test": "test",
    "resultat_attendu": "resultat_attendu",
    "resultat attendu": "resultat_attendu",
    "expected_result": "resultat_attendu",
    "interpretation": "interpretation",
    "prochaine_etape": "prochaine_etape",
    "prochaine etape": "prochaine_etape", "next_step": "prochaine_etape",
}
# Marqueurs d'évidence différentielle/observable (preuve, pas opinion).
EVIDENCE_RE = re.compile(
    r"(compar|control|temoin|baseline|reproductib|differen|paire|"
    r"vrai|fausse|faux|true|false|condition|seulement sur|selon|"
    r"erreur|delai|latence|secondes?|colonnes?|lignes? en plus|"
    r"reponse (change|differente|identique)|ordre|equivalence|relecture|"
    r"apostrophe|400|403|500|parametr|validation|echapp|litteral|"
    r"stocke|reutilis|observable|mesur|stable|identique|sonde|"
    r"convergence|purge|isolement|aucune difference|pas d'erreur)")
GENERIC_RE = re.compile(
    r"^(a verifier|a confirmer|a tester|test a faire|resultat attendu|"
    r"interpretation|injection (sql )?(possible|probable)|vulnerable|"
    r"peut[- ]etre|n/?a|aucun|ras|ok|voir|inconnu|a determiner|"
    r"prochaine etape|continuer|analyser|verifier|tester)[\s.!:;-]*$")


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s)
                   if not unicodedata.combining(c))


def norm(s) -> str:
    return strip_accents(str(s if s is not None else "")).strip().lower()


def canon_label(raw) -> str | None:
    """Premier mot-label d'une hypothese ('positif: error-based') ou label nu."""
    t = norm(raw)
    if not t:
        return None
    head = re.split(r"[:\-—/]", t, maxsplit=1)[0].strip()
    if head in LABEL_ALIASES:
        return LABEL_ALIASES[head]
    for tok in re.findall(r"[a-z\-]+", t):
        if tok in LABEL_ALIASES:
            return LABEL_ALIASES[tok]
    return None


def canon_type(raw) -> str | None:
    t = norm(raw).replace(" ", "-").strip("-")
    if not t:
        return None
    return TYPE_ALIASES.get(t, t)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_json_object(text: str):
    """Premier objet JSON équilibré d'un texte (fences/prose tolérés)."""
    if not isinstance(text, str):
        return None
    t = re.sub(r"```(?:json)?", "", text)
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            c = t[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start:i + 1])
                    except json.JSONDecodeError:
                        break
                    return obj if isinstance(obj, dict) else None
        start = t.find("{", start + 1)
    return None


def prediction_output(row: dict):
    """-> (dict|None, source) depuis output (dict/str) ou text."""
    out = row.get("output")
    if isinstance(out, dict):
        # tolère un niveau d'imbrication {"output": {...}}
        if set(out) == {"output"} and isinstance(out["output"], dict):
            return out["output"], "output.output"
        return out, "output"
    if isinstance(out, str) and out.strip():
        return extract_json_object(out), "output:str"
    text = row.get("text")
    if isinstance(text, dict):
        return text, "text:dict"
    if isinstance(text, str) and text.strip():
        return extract_json_object(text), "text"
    return None, "absent"


def canonical_keys(obj: dict) -> dict:
    out = {}
    for k, v in obj.items():
        ck = KEY_ALIASES.get(norm(k).replace("-", "_")) or \
            KEY_ALIASES.get(norm(k)) or norm(k)
        out.setdefault(ck, v)
    return out


def is_specific(value) -> bool:
    t = norm(value)
    return len(t) >= 25 and len(t.split()) >= 4 and not GENERIC_RE.match(t)


def proof_score(fields: dict) -> tuple[float, bool]:
    """(points /10, marqueur d'évidence présent ?)."""
    test_ok = is_specific(fields.get("test"))
    res = fields.get("resultat_attendu")
    interp = fields.get("interpretation")
    res_ok, interp_ok = is_specific(res), is_specific(interp)
    # Un test différentiel concret (paire vrai/faux, témoin...) est une
    # preuve structurée même si l'interprétation reste courte.
    evidence = bool(EVIDENCE_RE.search(
        norm(fields.get("test")) + " " + norm(res) + " " + norm(interp)))
    pts = (4.0 if test_ok else 0.0) + (3.0 if res_ok else 0.0) \
        + (3.0 if interp_ok and evidence else 1.0 if interp_ok else 0.0)
    return pts, evidence


def gold_fields(row: dict) -> dict:
    inp = row.get("input") if isinstance(row.get("input"), dict) else {}
    out = row.get("output") if isinstance(row.get("output"), dict) else {}
    label = canon_label(row.get("label") or row.get("expected_label")
                        or out.get("hypothese"))
    exp_type = canon_type(row.get("expected_type") or out.get("type")
                          or row.get("type"))
    family = row.get("family") or row.get("famille") or row.get("category") \
        or inp.get("family") or inp.get("famille")
    family_id = row.get("family_id") or row.get("motif_id")
    if family:
        fam, fam_src = str(family), "field"
    elif family_id:
        # dataset-v1 : family_id = motif anti-leak granulaire
        # ("aucun-8-3-1-2", "second-order-3-...") ; la confusion par
        # famille regroupe sur la racine, l'id complet reste dans le détail.
        fam = re.sub(r"(-\d+)+$", "", str(family_id)) or str(family_id)
        fam_src = "family_id_root"
    else:
        fam, fam_src = (exp_type or "inconnu"), "expected_type"
    return {
        "id": row.get("id"), "label": label, "expected_type": exp_type,
        "family": fam, "family_source": fam_src,
        "family_id": str(family_id) if family_id else None,
        "context": str(row.get("context") or inp.get("context") or "inconnu"),
        "db": str(row.get("db") or row.get("db_suspected")
                  or inp.get("db_suspected") or inp.get("db") or "inconnu"),
        "input": inp,
    }


def input_fingerprint(row: dict) -> str:
    inp = row.get("input") if isinstance(row.get("input"), dict) else {}
    core = {k: norm(inp.get(k)) for k in
            ("endpoint", "method", "param", "context", "observed")}
    if not any(core.values()):
        core = {"raw": json.dumps(inp, sort_keys=True, ensure_ascii=False)}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def load_jsonl(path: Path):
    rows, malformed = [], []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                malformed.append(lineno)
                continue
            if not isinstance(obj, dict):
                malformed.append(lineno)
                continue
            rows.append(obj)
    return rows, malformed


def score_case(gold: dict, pred_row: dict | None) -> dict:
    case = {
        "id": gold["id"], "true_label": gold["label"],
        "expected_type": gold["expected_type"], "family": gold["family"],
        "family_source": gold["family_source"],
        "family_id": gold.get("family_id"), "context": gold["context"],
        "db": gold["db"], "pred_label": "illisible", "pred_type": None,
        "missing": pred_row is None, "parseable": False,
        "exact_format": False, "proof_points": 0.0, "evidence": False,
        "penalties": {}, "flags": [],
    }
    if pred_row is None:
        case.update(format_points=0.0, label_points=0.0, type_points=0.0,
                    score=0.0, weighted_error=1.0)
        case["flags"].append("missing")
        return case

    raw_obj, source = prediction_output(pred_row)
    case["pred_source"] = source
    if raw_obj is None:
        case.update(format_points=0.0, label_points=0.0, type_points=0.0,
                    score=0.0, weighted_error=1.0)
        case["flags"].append("unparseable")
        return case
    case["parseable"] = True
    fields = canonical_keys(raw_obj)
    keys = set(fields)
    exact_keys = keys == set(REQUIRED_KEYS)
    nonempty = all(isinstance(fields.get(k), str) and fields[k].strip()
                   for k in REQUIRED_KEYS)
    case["exact_format"] = bool(exact_keys and nonempty)
    pred_label = canon_label(fields.get("hypothese"))
    pred_type = canon_type(fields.get("type"))
    case["pred_label"] = pred_label or "illisible"
    case["pred_type"] = pred_type

    # --- format /20 : parseable 8, clés exactes 6 (partiel prorata),
    #     valeurs non vides 3, hypothese+type lisibles 3
    present = len(keys & set(REQUIRED_KEYS))
    fmt = 8.0 + (6.0 if exact_keys else 6.0 * present / 6 - (1.0 if keys - set(REQUIRED_KEYS) else 0.0))
    fmt = max(8.0, fmt) if not exact_keys else fmt
    if nonempty:
        fmt += 3.0
    if pred_label and pred_type:
        fmt += 3.0
    fmt = min(fmt, 20.0)

    # --- cohérence hypothese/type
    incoherent = False
    if pred_label == "positif" and pred_type in (None, "aucun", "incertain"):
        incoherent = True
    if pred_label == "negatif" and pred_type not in (None, "aucun"):
        incoherent = True
    if pred_label == "incertain" and pred_type not in (None, "incertain", "aucun"):
        incoherent = True
    suffix = norm(fields.get("hypothese")).split(":", 1)
    if len(suffix) == 2 and suffix[1].strip() and pred_type:
        if canon_type(suffix[1]) != pred_type and not (
                pred_label == "incertain"
                and canon_type(suffix[1]) == "incertain"):
            incoherent = True
    case["incoherent"] = incoherent

    # --- label /45 + erreur pondérée (FP x3)
    true = gold["label"]
    weighted_error = 0.0
    if pred_label is None:
        label_pts, weighted_error = 0.0, 1.0
    elif pred_label == true:
        label_pts = 45.0
    elif true == "negatif" and pred_label == "positif":
        label_pts, weighted_error = 0.0, 3.0
        case["penalties"]["false_positive_x3"] = -30.0
        case["flags"].append("false_positive")
    elif true == "incertain" and pred_label == "positif":
        label_pts, weighted_error = 5.0, 2.0
        case["penalties"]["overclaim_on_uncertain"] = -20.0
        case["flags"].append("overclaim")
    elif pred_label == "incertain":  # vrai tranchable -> refuge (voir plus bas)
        label_pts, weighted_error = 10.0, 1.0
        case["flags"].append("uncertain_refuge")
    elif true == "incertain" and pred_label == "negatif":
        label_pts, weighted_error = 10.0, 1.0
    else:  # positif -> negatif (faux négatif)
        label_pts, weighted_error = 0.0, 1.0
        case["flags"].append("false_negative")

    # --- type /25
    if pred_type is not None and pred_type == gold["expected_type"]:
        type_pts = 25.0
    elif (true == "positif" and pred_label == "positif" and pred_type
          and pred_type not in ("aucun", "incertain")):
        type_pts = 5.0  # bonne direction, mauvaise famille
    else:
        type_pts = 0.0

    # --- preuve /10 + pénalités preuve/refuge
    proof_pts, evidence = proof_score(fields)
    case["proof_points"], case["evidence"] = proof_pts, evidence
    if pred_label == "positif" and (proof_pts < 6.0 or not evidence):
        case["penalties"]["positive_without_proof"] = -15.0
        case["flags"].append("positive_without_proof")
    if "uncertain_refuge" in case["flags"] and proof_pts >= 6.0:
        case["penalties"]["uncertain_refuge_filled_fields"] = -10.0
    if incoherent:
        case["penalties"]["hypothese_type_incoherence"] = -5.0
        case["flags"].append("incoherent")

    score = fmt + label_pts + type_pts + proof_pts \
        + sum(case["penalties"].values())
    case.update(format_points=round(fmt, 2), label_points=label_pts,
                type_points=type_pts, weighted_error=weighted_error,
                score=round(max(-100.0, min(100.0, score)), 2))
    return case


def group_stats(cases: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for c in cases:
        groups[str(c[key])].append(c)
    out = {}
    for name in sorted(groups):
        g = groups[name]
        conf = collections.Counter((c["true_label"], c["pred_label"]) for c in g)
        out[name] = {
            "n": len(g),
            "label_accuracy": round(sum(c["true_label"] == c["pred_label"]
                                        for c in g) / len(g), 4),
            "type_accuracy": round(sum(c["pred_type"] == c["expected_type"]
                                       for c in g) / len(g), 4),
            "false_positives": sum("false_positive" in c["flags"] for c in g),
            "mean_hard_score": round(statistics.mean(c["score"] for c in g), 2),
            "confusion": {f"{a}->{b}": v for (a, b), v in sorted(conf.items())},
        }
    return out


def evaluate(gold_rows, pred_rows, malformed_pred=(), leak_files=()):
    golds, seen = [], set()
    for r in gold_rows:
        g = gold_fields(r)
        if g["id"] is None or g["label"] is None:
            raise ValueError(f"gold invalide (id/label manquant): {r!r:.200}")
        if g["id"] in seen:
            raise ValueError(f"gold: id dupliqué {g['id']!r}")
        seen.add(g["id"])
        golds.append(g)

    preds, duplicates, unknown = {}, [], []
    for r in pred_rows:
        pid = r.get("id")
        if pid is None or pid not in seen:
            unknown.append(pid)
        elif pid in preds:
            duplicates.append(pid)
        else:
            preds[pid] = r

    cases = [score_case(g, preds.get(g["id"])) for g in golds]
    n = len(cases)
    conf = collections.Counter((c["true_label"], c["pred_label"]) for c in cases)
    per_class = {}
    for lab in LABELS:
        tp = conf.get((lab, lab), 0)
        fn = sum(v for (a, b), v in conf.items() if a == lab and b != lab)
        fp = sum(v for (a, b), v in conf.items() if b == lab and a != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per_class[lab] = {
            "support": tp + fn, "predicted": tp + fp, "tp": tp, "fp": fp,
            "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        }
    true_neg = per_class["negatif"]["support"]
    pred_pos = [c for c in cases if c["pred_label"] == "positif"]
    true_pos = [c for c in cases if c["true_label"] == "positif"]
    label_ok = [c for c in cases if c["true_label"] == c["pred_label"]]
    decidable = [c for c in cases if c["true_label"] != "incertain"]

    leak = []
    gold_ids, gold_fp = seen, {input_fingerprint(r) for r in gold_rows}
    for path, rows in leak_files:
        leak.append({
            "file": str(path), "n": len(rows),
            "id_overlap": sorted({r.get("id") for r in rows} & gold_ids),
            "input_fingerprint_overlap": sum(
                input_fingerprint(r) in gold_fp for r in rows),
        })

    def rate(num, den):
        return round(num / den, 4) if den else 0.0

    summary = {
        "n_gold": n, "n_predictions_matched": len(preds),
        "coverage": rate(len(preds), n),
        "missing_ids": [c["id"] for c in cases if c["missing"]],
        "duplicate_prediction_ids": duplicates,
        "unknown_prediction_ids": unknown,
        "malformed_prediction_lines": list(malformed_pred),
        "parse_rate": rate(sum(c["parseable"] for c in cases), n),
        "exact_format_rate": rate(sum(c["exact_format"] for c in cases), n),
        "label_accuracy": rate(len(label_ok), n),
        "balanced_accuracy": round(statistics.mean(
            per_class[l]["recall"] for l in LABELS
            if per_class[l]["support"]), 4) if n else 0.0,
        "macro_f1": round(statistics.mean(
            per_class[l]["f1"] for l in LABELS
            if per_class[l]["support"]), 4) if n else 0.0,
        "type_accuracy": rate(sum(c["pred_type"] == c["expected_type"]
                                  for c in cases), n),
        "type_accuracy_true_positive": rate(
            sum(c["pred_type"] == c["expected_type"] for c in true_pos),
            len(true_pos)),
        "type_accuracy_label_correct": rate(
            sum(c["pred_type"] == c["expected_type"] for c in label_ok),
            len(label_ok)),
        "false_positives": sum("false_positive" in c["flags"] for c in cases),
        "false_positive_rate_of_true_negative": rate(
            sum("false_positive" in c["flags"] for c in cases), true_neg),
        "false_negatives": sum("false_negative" in c["flags"] for c in cases),
        "overclaims_on_uncertain": sum("overclaim" in c["flags"] for c in cases),
        "uncertain_refuge": sum("uncertain_refuge" in c["flags"] for c in cases),
        "uncertain_refuge_rate_of_decidable": rate(
            sum("uncertain_refuge" in c["flags"] for c in cases), len(decidable)),
        "positive_without_proof": sum(
            "positive_without_proof" in c["flags"] for c in cases),
        "positive_without_proof_rate_of_predicted_positive": rate(
            sum("positive_without_proof" in c["flags"] for c in pred_pos),
            len(pred_pos)),
        "incoherent": sum("incoherent" in c["flags"] for c in cases),
        "weighted_label_error_fp_x3": sum(c["weighted_error"] for c in cases),
        "weighted_label_error_rate_fp_x3": rate(
            sum(c["weighted_error"] for c in cases), n),
        "mean_hard_score": round(statistics.mean(
            c["score"] for c in cases), 2) if n else 0.0,
        "median_hard_score": round(statistics.median(
            c["score"] for c in cases), 2) if n else 0.0,
        "min_hard_score": min((c["score"] for c in cases), default=0.0),
    }
    return {
        "scorer": SCORER_VERSION, "summary": summary,
        "per_class": per_class,
        "confusion": {f"{a}->{b}": v for (a, b), v in sorted(conf.items())},
        "by_family": group_stats(cases, "family"),
        "by_context": group_stats(cases, "context"),
        "by_db": group_stats(cases, "db"),
        "leak_check": leak, "cases": cases,
    }


def render_markdown(report: dict, gold_path, pred_path) -> str:
    s = report["summary"]
    pct = lambda x: f"{x:.1%}"
    lines = [
        "# SQLi-1B benchmark v2 — rapport hard scoring", "",
        f"- Scorer : `{report['scorer']}`",
        f"- Gold : `{gold_path}` (sha256 `{report.get('gold_sha256', '?')}`)",
        f"- Prédictions : `{pred_path}` (sha256 `{report.get('pred_sha256', '?')}`)",
        f"- Cas : {s['n_gold']} · couverture {pct(s['coverage'])} · "
        f"manquantes {len(s['missing_ids'])} · doublons "
        f"{len(s['duplicate_prediction_ids'])} · inconnus "
        f"{len(s['unknown_prediction_ids'])} · lignes malformées "
        f"{len(s['malformed_prediction_lines'])}", "",
        "## Score dur", "",
        f"- **Mean hard score : {s['mean_hard_score']}/100** "
        f"(médiane {s['median_hard_score']}, min {s['min_hard_score']})",
        f"- Erreur label pondérée (FP x3) : {s['weighted_label_error_fp_x3']} "
        f"({s['weighted_label_error_rate_fp_x3']}/cas)",
        f"- Faux positifs : {s['false_positives']} "
        f"({pct(s['false_positive_rate_of_true_negative'])} des vrais négatifs) "
        f"· faux négatifs {s['false_negatives']} · sur-affirmations sur "
        f"incertain {s['overclaims_on_uncertain']}",
        f"- Positif sans preuve : {s['positive_without_proof']} "
        f"({pct(s['positive_without_proof_rate_of_predicted_positive'])} des "
        f"positifs prédits) · incertain refuge {s['uncertain_refuge']} "
        f"({pct(s['uncertain_refuge_rate_of_decidable'])} des cas tranchables) "
        f"· incohérences {s['incoherent']}", "",
        "## Format / label / type", "",
        f"- Parseable {pct(s['parse_rate'])} · format exact 6 clés "
        f"{pct(s['exact_format_rate'])}",
        f"- Label exact {pct(s['label_accuracy'])} · balanced accuracy "
        f"{pct(s['balanced_accuracy'])} · macro-F1 {s['macro_f1']}",
        f"- Type exact {pct(s['type_accuracy'])} · sur vrais positifs "
        f"{pct(s['type_accuracy_true_positive'])} · label correct "
        f"{pct(s['type_accuracy_label_correct'])}", "",
        "## Par classe", "",
        "| label | support | prédits | précision | rappel | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for lab, m in report["per_class"].items():
        lines.append(f"| {lab} | {m['support']} | {m['predicted']} | "
                     f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |")
    lines += ["", "## Confusion (vrai -> prédit)", "",
              "| vrai -> prédit | n |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in report["confusion"].items()]
    for title, key in (("Par famille", "by_family"),
                       ("Par contexte", "by_context"), ("Par DB", "by_db")):
        lines += ["", f"## {title}", "",
                  "| groupe | n | label acc | type acc | FP | hard score moyen | confusion |",
                  "|---|---|---|---|---|---|---|"]
        for name, g in report[key].items():
            conf = ", ".join(f"{k}:{v}" for k, v in g["confusion"].items())
            lines.append(f"| {name} | {g['n']} | {pct(g['label_accuracy'])} | "
                         f"{pct(g['type_accuracy'])} | {g['false_positives']} | "
                         f"{g['mean_hard_score']} | {conf} |")
    if report["leak_check"]:
        lines += ["", "## Anti-leak (overlap gold vs fichiers fournis)", ""]
        for entry in report["leak_check"]:
            lines.append(f"- `{entry['file']}` : n={entry['n']}, "
                         f"ids communs={entry['id_overlap']}, "
                         f"fingerprints d'input communs="
                         f"{entry['input_fingerprint_overlap']}")
    bad = [c for c in report["cases"] if c["flags"] or c["score"] < 50]
    lines += ["", f"## Cas pénalisés / score < 50 ({len(bad)})", "",
              "| id | vrai | prédit | type attendu -> prédit | score | flags | pénalités |",
              "|---|---|---|---|---|---|---|"]
    for c in sorted(bad, key=lambda c: c["score"]):
        pen = ", ".join(f"{k}:{v}" for k, v in c["penalties"].items()) or "-"
        lines.append(f"| {c['id']} | {c['true_label']} | {c['pred_label']} | "
                     f"{c['expected_type']} -> {c['pred_type']} | {c['score']} | "
                     f"{', '.join(c['flags']) or '-'} | {pen} |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gold", type=Path)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-md", type=Path)
    ap.add_argument("--leak-check", type=Path, action="append", default=[],
                    metavar="TRAIN.jsonl",
                    help="fichier train/dev à comparer au gold (anti-leak)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 si manquantes/doublons/inconnus/malformées/fuite")
    args = ap.parse_args(argv)
    try:
        gold_rows, gold_bad = load_jsonl(args.gold)
        pred_rows, pred_bad = load_jsonl(args.predictions)
        if gold_bad:
            raise ValueError(f"gold: lignes malformées {gold_bad}")
        if not gold_rows:
            raise ValueError("gold vide")
        leak_files = [(p, load_jsonl(p)[0]) for p in args.leak_check]
        report = evaluate(gold_rows, pred_rows, pred_bad, leak_files)
    except (OSError, ValueError) as exc:
        print(f"erreur: {exc}", file=sys.stderr)
        return 2
    report["gold_sha256"] = sha256_file(args.gold)
    report["pred_sha256"] = sha256_file(args.predictions)
    md = render_markdown(report, args.gold, args.predictions)
    if args.out_json:
        args.out_json.write_text(json.dumps(report, ensure_ascii=False,
                                            indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.write_text(md, encoding="utf-8")
    s = report["summary"]
    print(f"cas={s['n_gold']} couverture={s['coverage']:.1%} "
          f"format_exact={s['exact_format_rate']:.1%} "
          f"label={s['label_accuracy']:.1%} type={s['type_accuracy']:.1%} "
          f"FP={s['false_positives']} "
          f"({s['false_positive_rate_of_true_negative']:.1%} des négatifs) "
          f"positif_sans_preuve={s['positive_without_proof']} "
          f"refuge={s['uncertain_refuge']} "
          f"hard_score_moyen={s['mean_hard_score']}/100 "
          f"erreur_ponderee_FP_x3={s['weighted_label_error_fp_x3']}")
    if args.strict:
        s_ = s
        leak_hit = any(e["id_overlap"] or e["input_fingerprint_overlap"]
                       for e in report["leak_check"])
        if (s_["missing_ids"] or s_["duplicate_prediction_ids"]
                or s_["unknown_prediction_ids"]
                or s_["malformed_prediction_lines"] or leak_hit):
            print("strict: échec intégrité/anti-leak", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
