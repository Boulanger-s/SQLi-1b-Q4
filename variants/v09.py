#!/usr/bin/env python3
"""SQLi-1B v09 — kernel Kaggle / Colab, lab/synthetique uniquement.

Config: train=mix v1+v2 shuffle seed42 (9600), 2 ep, lr 6e-5, LoRA r=16, base <=1.5B.
Reutilise train_v1.py (completion-only loss). Eval+benchmark COMMUNS = dataset-v2
(600+600, disjoints de tous les trains v1/v2) pour comparer v06-v09 a gold egal.
Selection sur eval ; benchmark = confirmation finale, pas de tuning dessus.
Entrees trouvees recursivement: dataset-v1.zip / dataset-v2.zip OU dossiers
dataset-v1/ dataset-v2/ + train_v1.py (+ benchmark-v2/score_benchmark.py),
sous SQLI_ROOT, cwd, dossier du script/.., /kaggle/input, /kaggle/working, /content.
Usage: python3 v09.py [--dry-run]   # dry-run: plan+validation, aucun GPU/pip
"""
import argparse, hashlib, json, os, random, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path

CONFIG = {"variant": "v09", "train_sources": [1, 2],
          "epochs": "2", "lr": "6e-5", "lora_r": "16"}
BASE = os.environ.get("BASE", "Qwen/Qwen2.5-1.5B-Instruct")
_size = re.search(r"(\d+(?:\.\d+)?)B", BASE)
if not _size or float(_size.group(1)) > 1.5:
    sys.exit(f"BASE refusee (>1.5B max): {BASE}")
WORK = Path(os.environ.get("WORK_DIR") or
            ("/kaggle/working" if Path("/kaggle/working").exists() else
             "/content" if Path("/content").exists() else "."))
OUT = Path(os.environ.get("OUT_DIR", WORK / f"sqli-1b-{CONFIG['variant']}"))

def roots():
    seen, out = set(), []
    for c in [os.environ.get("SQLI_ROOT"), ".", str(Path(__file__).resolve().parent),
              str(Path(__file__).resolve().parent.parent),
              "/kaggle/input", "/kaggle/working", "/content",
              str(Path.home() / "workspace/sqli-1b")]:
        if c and c not in seen and Path(c).exists():
            seen.add(c); out.append(Path(c))
    return out

def find_file(name):
    for r in roots():
        for p in sorted(r.rglob(name)):
            if p.is_file(): return p
    return None

def dataset_dir(v):
    """Dossier dataset-v<v> (train_sft.jsonl present), direct ou via zip extrait."""
    for r in roots():
        for p in sorted(r.rglob(f"dataset-v{v}")):
            if (p / "train_sft.jsonl").exists(): return p
    z = find_file(f"dataset-v{v}.zip")
    if z:
        dest = WORK / "pkg" / f"v{v}"; dest.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(z).extractall(dest)
        for p in sorted(dest.rglob(f"dataset-v{v}")):
            if (p / "train_sft.jsonl").exists(): return p
    sys.exit(f"dataset-v{v} introuvable (zip ou dossier) sous {[str(r) for r in roots()]}")

def lines(p): return [l for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build_data():
    srcs = {v: dataset_dir(v) for v in sorted(set(CONFIG["train_sources"] + [2]))}
    data = WORK / f"data-{CONFIG['variant']}"; data.mkdir(parents=True, exist_ok=True)
    sft, raw, manifest = [], [], {"variant": CONFIG["variant"], "sources": {}}
    for v in CONFIG["train_sources"]:
        s, r = lines(srcs[v] / "train_sft.jsonl"), lines(srcs[v] / "train.jsonl")
        assert len(s) == len(r), f"v{v}: train_sft {len(s)} != train {len(r)}"
        sft += s; raw += r
        manifest["sources"][f"v{v}"] = {"dir": str(srcs[v]), "train_rows": len(s),
                                        "train_sft_sha256": sha(srcs[v] / "train_sft.jsonl")}
    if len(CONFIG["train_sources"]) > 1:  # mix: interleaver, sinon curriculum v1->v2 biaise
        pairs = list(zip(sft, raw)); random.Random(42).shuffle(pairs)
        sft, raw = [p[0] for p in pairs], [p[1] for p in pairs]
    (data / "train_sft.jsonl").write_text("\n".join(sft) + "\n", encoding="utf-8")
    (data / "train.jsonl").write_text("\n".join(raw) + "\n", encoding="utf-8")  # leak-check
    train_ids = {json.loads(l)["id"] for l in raw}
    for split in ("eval", "benchmark"):  # communs v2, jamais entraines
        rows = lines(srcs[2] / f"{split}.jsonl")
        overlap = train_ids & {json.loads(l)["id"] for l in rows}
        assert not overlap, f"LEAK train/{split}: {sorted(overlap)[:5]}"
        (data / f"{split}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
        manifest[split] = {"source": "dataset-v2", "rows": len(rows),
                           "sha256": sha(srcs[2] / f"{split}.jsonl")}
    manifest["train_rows"] = len(sft)
    manifest["steps_approx"] = round(len(sft) * float(CONFIG["epochs"]) / 16)  # batch eff. 8x2
    (data / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return data, manifest

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(); t0 = time.time()
    data, manifest = build_data()
    train_py = find_file("train_v1.py") or sys.exit("train_v1.py introuvable")
    plan = {**CONFIG, "base": BASE, "data_dir": str(data), "out_dir": str(OUT),
            "train_py": str(train_py), **manifest}
    print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
    if args.dry_run:
        print("DRY_RUN_OK aucun entrainement lance"); return
    env = {**os.environ, "VARIANT": CONFIG["variant"], "BASE": BASE,
           "EPOCHS": CONFIG["epochs"], "LR": CONFIG["lr"], "LORA_R": CONFIG["lora_r"],
           "DATA_DIR": str(data), "OUT_DIR": str(OUT)}
    subprocess.check_call([sys.executable, str(train_py)], env=env)
    # Scoring benchmark-v2 (eval = selection, benchmark = confirmation) + leak-check
    scorer = find_file("score_benchmark.py"); reports = {}
    for split in ("eval", "benchmark"):
        pred = OUT / f"predictions_{split}.jsonl"
        if scorer and pred.exists():
            cmd = [sys.executable, str(scorer), str(data / f"{split}.jsonl"), str(pred),
                   "--out-json", str(OUT / f"report_{split}.json"),
                   "--out-md", str(OUT / f"report_{split}.md"),
                   "--leak-check", str(data / "train.jsonl"), "--strict"]
            reports[split] = subprocess.run(cmd, capture_output=True, text=True)
            print(split, reports[split].stdout.strip(), reports[split].stderr.strip(), flush=True)
        else:
            print(f"scoring {split} saute (scorer={scorer}, pred={pred.exists()})")
    meta = json.loads((OUT / "meta.json").read_text()) if (OUT / "meta.json").exists() else {}
    vmeta = {**CONFIG, "base": BASE, "train_rows": manifest["train_rows"],
             "train_seconds": meta.get("train_seconds"),
             "total_seconds": round(time.time() - t0, 1),
             "score_exit": {k: v.returncode for k, v in reports.items()}}
    for split in ("eval", "benchmark"):  # longueur moyenne = proxy vitesse de generation
        pred = OUT / f"predictions_{split}.jsonl"
        if pred.exists():
            texts = [json.loads(l).get("text", "") for l in lines(pred)]
            vmeta[f"pred_{split}_n"] = len(texts)
            vmeta[f"pred_{split}_mean_chars"] = round(sum(map(len, texts)) / max(len(texts), 1), 1)
    shutil.copy(data / "data_manifest.json", OUT / "data_manifest.json")
    (OUT / "variant_meta.json").write_text(json.dumps(vmeta, indent=2), encoding="utf-8")
    print(json.dumps(vmeta, indent=2))
    if str(WORK) in ("/kaggle/working", "/content"):  # artefact telechargeable
        print("ZIP", shutil.make_archive(str(OUT), "zip", OUT.parent, OUT.name))
    print("KERNEL_DONE", CONFIG["variant"])

if __name__ == "__main__":
    main()
