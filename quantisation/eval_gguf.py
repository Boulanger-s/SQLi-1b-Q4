#!/usr/bin/env python3
"""Mesure d'un GGUF SQLi-1B : perplexité (llama-perplexity) + scores éval interne.

Scores frtext : parse Verdict/Type de la réponse structurée française,
label exact, type exact (positifs), format, faux positifs, refuge incertain.
Éval interne uniquement (dataset-v16/eval_sft_frtext.jsonl), jamais benchmark.
Sans llama-cli, --score-only note un fichier de prédictions existant (testable CPU).

Usage :
  python3 eval_gguf.py --gguf modele-q5.gguf --limit 120 --out rapport.json
  python3 eval_gguf.py --score-only preds.jsonl --limit 120
  python3 eval_gguf.py --gguf modele.gguf --perplexity calibration_lab.txt
"""
from __future__ import annotations
import argparse, collections, json, re, shutil, subprocess, sys, time
from pathlib import Path

EVAL = Path(__file__).parent.parent / "dataset-v16" / "eval_sft_frtext.jsonl"
LABELS = {"positif", "negatif", "négatif", "incertain"}
TYPES = {"union", "boolean", "error", "time", "second-order", "aucun", "incertain"}


def parse_verdict(text: str) -> tuple[str | None, str | None, bool]:
    """Retourne (label, type, format_ok) depuis une réponse frtext."""
    low = text.lower()
    lab = typ = None
    m = re.search(r"verdict\s*[:\-]\s*([a-zé]+)", low)
    if m and m.group(1) in LABELS:
        lab = "negatif" if m.group(1) == "négatif" else m.group(1)
    m = re.search(r"type\s*[:\-]\s*([a-z\-]+)", low)
    if m and m.group(1) in TYPES:
        typ = m.group(1)
    sections = ("verdict", "type", "lecture", "test", "interpretation",
                "interprétation", "prochaine")
    fmt = lab is not None and sum(s in low for s in sections) >= 4
    return lab, typ, fmt


def score(gold: list[dict], preds: dict[str, str]) -> dict:
    n = fmt = lab_ok = typ_ok = typ_n = fp = refuge = missing = 0
    confusion = collections.Counter()
    for g in gold:
        n += 1
        text = preds.get(g["id"])
        if text is None:
            missing += 1
            continue
        lab, typ, f = parse_verdict(text)
        fmt += f
        confusion[f"{g['label']}->{lab}"] += 1
        lab_ok += lab == g["label"]
        fp += g["label"] == "negatif" and lab == "positif"
        refuge += g["label"] in ("positif", "negatif") and lab == "incertain"
        if g["label"] == "positif":
            typ_n += 1
            typ_ok += typ == g.get("type")
    r = lambda x: round(x / n, 4) if n else 0
    return {"n": n, "manquantes": missing, "format_rate": r(fmt),
            "label_acc": r(lab_ok),
            "type_acc_positifs": round(typ_ok / typ_n, 4) if typ_n else None,
            "faux_positifs": fp, "refuge_incertain": refuge,
            "confusion": dict(confusion)}


def load_eval(limit: int) -> list[dict]:
    rows = []
    with EVAL.open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def generate(cli: str, gguf: Path, gold: list[dict], ctx: int) -> tuple[dict, float]:
    preds, t0 = {}, time.time()
    for g in gold:
        msgs = g["messages"]
        prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                         for m in msgs if m["role"] != "assistant")
        prompt += "<|im_start|>assistant\n"
        r = subprocess.run(
            [cli, "-m", str(gguf), "-p", prompt, "-n", "320", "-c", str(ctx),
             "--temp", "0", "-no-cnv", "--log-disable"],
            capture_output=True, text=True, timeout=900)
        preds[g["id"]] = r.stdout
    return preds, time.time() - t0


def perplexity(bin_path: str, gguf: Path, corpus: Path, chunks: int) -> dict:
    r = subprocess.run([bin_path, "-m", str(gguf), "-f", str(corpus),
                        "--chunks", str(chunks)],
                       capture_output=True, text=True, timeout=7200)
    m = re.search(r"Final estimate: PPL = ([\d.]+)", r.stdout + r.stderr)
    return {"ppl": float(m.group(1)) if m else None,
            "chunks": chunks, "corpus": str(corpus),
            "note": "corpus train uniquement, comparaison relative entre quants"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--score-only", help="preds.jsonl {id, text}")
    ap.add_argument("--perplexity", help="corpus texte pour llama-perplexity")
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--out")
    a = ap.parse_args()
    gold = load_eval(a.limit)
    report: dict = {"eval": str(EVAL), "limit": a.limit}
    if a.score_only:
        preds = {}
        for line in Path(a.score_only).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                preds[d["id"]] = d.get("text", "")
        report["scores"] = score(gold, preds)
    elif a.gguf:
        cli = shutil.which("llama-cli")
        if not cli:
            print("llama-cli absent du PATH : génération impossible ici, "
                  "utiliser --score-only ou installer llama.cpp", file=sys.stderr)
            return 2
        preds, dt = generate(cli, Path(a.gguf), gold, a.ctx)
        report["scores"] = score(gold, preds)
        report["generation_secondes"] = round(dt, 1)
        if a.perplexity:
            ppl_bin = shutil.which("llama-perplexity")
            report["perplexite"] = (perplexity(ppl_bin, Path(a.gguf),
                                               Path(a.perplexity), a.chunks)
                                    if ppl_bin else {"erreur": "llama-perplexity absent"})
    else:
        ap.error("--gguf ou --score-only requis")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2, ensure_ascii=False),
                               encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
