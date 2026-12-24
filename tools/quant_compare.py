#!/usr/bin/env python3
"""SQLi-1B comparaison quantification llama.cpp Q4/Q5/Q6/Q8 (≤1.5B).

Pour chaque quant: taille, sha256, vitesse (llama-bench si présent, sinon
llama-cli chronométré), score template sur N cas gold (format/label/type/FP,
même logique que benchmark-v2 en version courte; --scorer pour le scorer dur
complet sur les prédictions générées).

Entrées (au choix):
  --f16 model-f16.gguf     quantifie Q4_K_M/Q5_K_M/Q6_K/Q8_0 via llama-quantize
  --gguf-dir DIR           réutilise les *.gguf présents (nom contenant q4/q5/q6/q8)
Binaires cherchés: --llama-dir, $LLAMA_DIR, PATH (llama-quantize/llama-cli/llama-bench).
Aucun téléchargement, aucun signup: llama.cpp se compile ou se récupère en
release binaire une fois, hors de ce script.

Usage:
  python3 quant_compare.py --dry-run --gguf-dir .. --gold ../dataset-v2/eval.jsonl
  python3 quant_compare.py --f16 merged-f16.gguf --gold ../dataset-v2/eval.jsonl \
      --limit 120 --out quant_report.json
Attention vitesse: llama-cli par cas = lent; --limit 60 par défaut suffit pour
comparer les quants entre eux (même machine, même N). Score final = scorer
benchmark-v2 sur eval complet via le modèle retenu, pas ce script.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

QUANTS = {"Q4": "Q4_K_M", "Q5": "Q5_K_M", "Q6": "Q6_K", "Q8": "Q8_0"}
# bits/poids effectifs approx. (llama.cpp) -> taille estimée pour 1.5B
BPW = {"Q4_K_M": 4.85, "Q5_K_M": 5.69, "Q6_K": 6.56, "Q8_0": 8.5}
SYSTEM = ("Tu es SQLi-1B, micro-modele lab/autorise. Reponds uniquement au format "
          "fixe JSON a 6 cles: hypothese, type, test, resultat_attendu, "
          "interpretation, prochaine_etape. Tests non destructifs en paires, "
          "preuve minimale, arret des le signal confirme.")
KEYS = ("hypothese", "type", "test", "resultat_attendu", "interpretation", "prochaine_etape")


def find_bin(name: str, llama_dir: str | None) -> str | None:
    for d in [llama_dir, os.environ.get("LLAMA_DIR")]:
        if d:
            for cand in (Path(d) / name, Path(d) / "build" / "bin" / name):
                if cand.exists():
                    return str(cand)
    return shutil.which(name)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def existing_ggufs(gguf_dir: str) -> dict[str, Path]:
    found = {}
    for f in sorted(Path(gguf_dir).glob("*.gguf")):
        m = re.search(r"q([4568])", f.name.lower())
        if m:
            found.setdefault(f"Q{m.group(1)}", f)
    return found


def score_template(gold: list[dict], preds: list[dict]) -> dict:
    """Score court: format 6 clés / label / type (positifs) / FP / refuge."""
    by_id = {p["id"]: p.get("text", "") for p in preds}
    n = fmt = lab_ok = typ_ok = typ_n = fp = refuge = 0
    for g in gold:
        n += 1
        m = re.search(r"\{.*\}", by_id.get(g["id"], ""), re.S)
        try:
            out = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            out = None
        if not isinstance(out, dict) or tuple(out.keys()) != KEYS:
            continue
        fmt += 1
        pl = str(out["hypothese"]).lower().split(":")[0].strip()
        if pl == g["label"]:
            lab_ok += 1
        if g["label"] == "negatif" and pl == "positif":
            fp += 1
        if g["label"] in ("positif", "negatif") and pl == "incertain":
            refuge += 1
        if g["label"] == "positif":
            typ_n += 1
            typ_ok += str(out.get("type", "")).lower() == str(g.get("type", "")).lower()
    r = lambda x: round(x / n, 4) if n else 0
    return {"n": n, "format_rate": r(fmt), "label_acc": r(lab_ok),
            "type_acc_positifs": round(typ_ok / typ_n, 4) if typ_n else None,
            "fp": fp, "refuge": refuge}


def bench_tok_s(cli: str, gguf: Path, prompt: str, n_predict: int = 96) -> dict:
    """llama-cli chronométré; parse 'eval time ... tokens per second' si présent."""
    cmd = [cli, "-m", str(gguf), "-p", prompt, "-n", str(n_predict),
           "--temp", "0", "-no-cnv", "--log-disable"]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except (subprocess.TimeoutExpired, OSError) as e:
        return {"error": str(e)}
    dt = time.time() - t0
    m = re.search(r"([\d.]+)\s*tokens per second", r.stderr + r.stdout)
    gen = r.stdout.strip()
    return {"wall_s": round(dt, 2),
            "tok_s": float(m.group(1)) if m else None,
            "tok_s_wall_est": round(max(1, len(gen) // 4) / dt, 2) if dt else None,
            "output_chars": len(gen)}


def generate_preds(cli: str, gguf: Path, gold: list[dict]) -> tuple[list[dict], float]:
    preds, t0 = [], time.time()
    for g in gold:  # prompt ChatML Qwen (template du SFT)
        user = json.dumps(g["input"], ensure_ascii=False)
        prompt = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                  f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
        r = subprocess.run([cli, "-m", str(gguf), "-p", prompt, "-n", "140",
                            "--temp", "0", "-no-cnv", "--log-disable"],
                           capture_output=True, text=True, timeout=300)
        preds.append({"id": g["id"], "text": r.stdout.strip()})
    return preds, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--f16", help="GGUF f16/bf16 source à quantifier")
    ap.add_argument("--gguf-dir", help="dossier de GGUF déjà quantifiés")
    ap.add_argument("--llama-dir"); ap.add_argument("--gold")
    ap.add_argument("--quants", default="Q4,Q5,Q6,Q8")
    ap.add_argument("--limit", type=int, default=60, help="cas gold scorés par quant")
    ap.add_argument("--out", default="quant_report.json")
    ap.add_argument("--work-dir", default="quant_out")
    ap.add_argument("--scorer", help="chemin score_benchmark.py (optionnel, score dur)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--runs", default=os.environ.get("RUNS_JSONL", "runs.jsonl"))
    a = ap.parse_args()
    quants = [q.strip().upper() for q in a.quants.split(",") if q.strip().upper() in QUANTS]
    bins = {n: find_bin(n, a.llama_dir) for n in ("llama-quantize", "llama-cli", "llama-bench")}
    found = existing_ggufs(a.gguf_dir) if a.gguf_dir else {}
    gold = []
    if a.gold and Path(a.gold).exists():
        gold = [json.loads(l) for l in Path(a.gold).read_text(encoding="utf-8").splitlines() if l.strip()]
    plan = {"tool": "quant_compare", "quants": {q: QUANTS[q] for q in quants},
            "bins": bins, "f16": a.f16, "gguf_found": {k: str(v) for k, v in found.items()},
            "gold": a.gold, "gold_n": len(gold), "score_limit": min(a.limit, len(gold)),
            "est_size_mb_1.5B": {QUANTS[q]: round(1.5e9 * BPW[QUANTS[q]] / 8 / 1e6) for q in quants},
            "existing_sizes_mb": {k: round(v.stat().st_size / 1e6, 1) for k, v in found.items()}}
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    if a.dry_run:
        print("# dry-run: aucune quantification/inférence lancée")
        return 0
    if not bins["llama-cli"]:
        sys.exit("llama-cli introuvable (--llama-dir/$LLAMA_DIR/PATH); rien téléchargé automatiquement")
    work = Path(a.work_dir); work.mkdir(parents=True, exist_ok=True)
    results = {}
    for q in quants:
        gguf = found.get(q)
        if gguf is None:
            if not (a.f16 and bins["llama-quantize"]):
                print(f"[skip] {q}: ni GGUF existant ni --f16+llama-quantize"); continue
            gguf = work / f"sqli-1b-{QUANTS[q].lower()}.gguf"
            if not gguf.exists():
                subprocess.check_call([bins["llama-quantize"], a.f16, str(gguf), QUANTS[q]])
        entry = {"quant": QUANTS[q], "file": str(gguf),
                 "size_mb": round(gguf.stat().st_size / 1e6, 1), "sha256": sha256_file(gguf)}
        sample = gold[:a.limit]
        entry["bench"] = bench_tok_s(bins["llama-cli"], gguf,
                                     f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
                                     + (json.dumps(sample[0]["input"], ensure_ascii=False) if sample else "{}")
                                     + "<|im_end|>\n<|im_start|>assistant\n")
        if sample:
            preds, dt = generate_preds(bins["llama-cli"], gguf, sample)
            pf = work / f"predictions_{q.lower()}.jsonl"
            pf.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in preds), encoding="utf-8")
            entry["score_template"] = score_template(sample, preds)
            entry["gen_seconds"] = round(dt, 1)
            entry["cases_per_min"] = round(len(sample) / dt * 60, 2) if dt else None
            if a.scorer and Path(a.scorer).exists():
                rep = work / f"report_{q.lower()}.json"
                r = subprocess.run([sys.executable, a.scorer, a.gold, str(pf),
                                    "--out-json", str(rep)], capture_output=True, text=True)
                entry["scorer_exit"] = r.returncode
                if rep.exists():
                    entry["scorer_report"] = str(rep)
        results[q] = entry
        print(q, json.dumps(entry, ensure_ascii=False)[:300])
    report = {"plan": plan, "results": results}
    Path(a.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = ["# Quant compare SQLi-1B", "", "| quant | taille Mo | tok/s | label | format | FP | refuge |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for q, e in results.items():
        s, b = e.get("score_template", {}), e.get("bench", {})
        md.append(f"| {e['quant']} | {e['size_mb']} | {b.get('tok_s') or b.get('tok_s_wall_est') or '?'} "
                  f"| {s.get('label_acc','?')} | {s.get('format_rate','?')} | {s.get('fp','?')} | {s.get('refuge','?')} |")
    Path(a.out).with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from tracking import log_run
        log_run("quant_compare", "", "", {"quants": quants, "limit": a.limit},
                {q: e.get("score_template", {}).get("label_acc") for q, e in results.items()},
                [a.gold] if a.gold else [], [a.out], runs_path=a.runs)
    except Exception as e:
        print(f"[warn] tracking: {e}", file=sys.stderr)
    print("DONE", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
