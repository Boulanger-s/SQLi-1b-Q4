#!/usr/bin/env python3
"""Corpus de calibration imatrix depuis le train frtext uniquement.

Anti-leak : refuse tout fichier dont le nom contient eval/benchmark/test,
échantillonne de façon stratifiée par label dans train_sft_frtext.jsonl,
rend chaque cas en ChatML exactement comme le SFT (system+user+assistant),
et écrit un manifeste avec hash du corpus et des ids utilisés.
llama-imatrix découpe ensuite le fichier en chunks (--chunks N).

Usage :
  python3 make_imatrix_corpus.py --n 600 --out calibration_lab.txt
  python3 make_imatrix_corpus.py --n 12 --out /tmp/calib_test.txt   # dry-run
"""
from __future__ import annotations
import argparse, collections, hashlib, json, random, sys
from pathlib import Path

DEFAULT_TRAIN = Path(__file__).parent.parent / "dataset-v16" / "train_sft_frtext.jsonl"
FORBIDDEN = ("eval", "benchmark", "test", "gold")


def render_chatml(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
    return "\n".join(parts) + "\n"


def load_stratified(path: Path, n: int, seed: int) -> list[dict]:
    name = path.name.lower()
    if any(w in name for w in FORBIDDEN) or "train" not in name:
        raise SystemExit(f"REFUS anti-leak : {path} n'est pas un fichier train "
                         f"(interdits : {FORBIDDEN})")
    by_label: dict[str, list[dict]] = collections.defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") not in (None, "train"):
                continue
            by_label[row.get("label", "?")].append(row)
    rng = random.Random(seed)
    labels = sorted(by_label)
    per = max(1, n // len(labels))
    picked = []
    for lab in labels:
        pool = by_label[lab][:]
        rng.shuffle(pool)
        picked.extend(pool[:per])
    rng.shuffle(picked)
    return picked[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(DEFAULT_TRAIN))
    ap.add_argument("--n", type=int, default=600,
                    help="cas de calibration (600 ≈ 200+ chunks de 512 tokens)")
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--out", default=str(Path(__file__).parent / "calibration_lab.txt"))
    a = ap.parse_args()
    rows = load_stratified(Path(a.train), a.n, a.seed)
    text = "\n".join(render_chatml(r["messages"]) for r in rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    manifest = {
        "source": str(a.train), "n_cas": len(rows),
        "labels": dict(collections.Counter(r.get("label") for r in rows)),
        "types": dict(collections.Counter(r.get("type") for r in rows)),
        "caracteres": len(text),
        "tokens_estimes": len(text) // 3,  # FR technique, ~3 car/token Qwen
        "chunks_512_estimes": len(text) // 3 // 512,
        "sha256_corpus": hashlib.sha256(text.encode()).hexdigest(),
        "ids_sha256": hashlib.sha256(
            "\n".join(sorted(r.get("id", "") for r in rows)).encode()).hexdigest(),
        "anti_leak": "train uniquement, aucun eval/benchmark",
    }
    out.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
