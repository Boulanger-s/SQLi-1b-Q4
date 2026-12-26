#!/usr/bin/env python3
"""Pipeline GGUF SQLi-1B : merge -> convert bf16 -> imatrix -> quantize -> gates.

Dry-run par défaut : affiche les commandes exactes et l'état des outils,
n'exécute rien. --run exécute, en refusant si un binaire manque.
Candidats (tailles calibrées, voir estimate_sizes.py) :
  1. Q5_K_M + imatrix            ~1,125 Go  candidat principal
  2. Q6 mixte embeddings Q4_K + attn_v/ffn_down Q5_K, reste Q6_K
                                  ~1,160 Go  seulement si score > Q5
  3. Q4_K_M + imatrix            ~0,986 Go  repli vitesse
Q6_K plein (~1,273 Go) et embeddings Q5 (~1,242 Go) dépassent 1,2 Go : écartés.
Gates : taille réelle ≤1 200 000 000 octets, label éval ≥ bf16-0,5 pt,
FP = 0 sur éval interne, format ≥98 %, tok/s mesuré même machine.

Usage :
  python3 pipeline.py --merged ./merged-bf16            # dry-run
  python3 pipeline.py --merged ./merged-bf16 --run --llama-dir ~/llama.cpp
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).parent
LIMIT = 1_200_000_000
CANDIDATES = [
    ("sqli-1b-q5_k_m-imatrix.gguf", "Q5_K_M", []),
    ("sqli-1b-q6mix-imatrix.gguf", "Q6_K",
     ["--token-embedding-type", "q4_k",
      "--tensor-type", "attn_v=q5_k", "--tensor-type", "ffn_down=q5_k"]),
    ("sqli-1b-q4_k_m-imatrix.gguf", "Q4_K_M", []),
]
TOOLS = ("llama-quantize", "llama-imatrix", "llama-cli",
         "llama-perplexity", "llama-bench")


def find_tool(name: str, llama_dir: str | None) -> str | None:
    for d in (llama_dir, os.environ.get("LLAMA_DIR")):
        if d:
            for cand in (Path(d) / name, Path(d) / "build" / "bin" / name,
                         Path(d) / "bin" / name):
                if cand.exists():
                    return str(cand)
    return shutil.which(name)


def find_converter(llama_dir: str | None) -> str | None:
    for d in (llama_dir, os.environ.get("LLAMA_DIR")):
        if d and (Path(d) / "convert_hf_to_gguf.py").exists():
            return str(Path(d) / "convert_hf_to_gguf.py")
    return shutil.which("convert_hf_to_gguf.py")


def build_commands(a) -> tuple[list[list[str]], dict]:
    tools = {t: find_tool(t, a.llama_dir) for t in TOOLS}
    conv = find_converter(a.llama_dir)
    q = tools["llama-quantize"] or "llama-quantize"
    im = tools["llama-imatrix"] or "llama-imatrix"
    bf16 = str(Path(a.workdir) / "sqli-1b-bf16.gguf")
    imatrix = str(Path(a.workdir) / "imatrix.gguf")
    cmds = [
        [sys.executable, conv or "convert_hf_to_gguf.py", a.merged,
         "--outtype", "bf16", "--outfile", bf16],
        [im, "-m", bf16, "-f", a.corpus, "-o", imatrix,
         "--chunks", str(a.chunks), "-t", str(a.threads)],
    ]
    for fname, qtype, extra in CANDIDATES:
        cmds.append([q, "--imatrix", imatrix, *extra, bf16,
                     str(Path(a.workdir) / fname), qtype, str(a.threads)])
    return cmds, {"outils": tools, "convertisseur": conv}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default="./merged-bf16",
                    help="dossier HF bf16 fusionné (merge_adapter.py)")
    ap.add_argument("--workdir", default=str(HERE / "sorties"))
    ap.add_argument("--corpus", default=str(HERE / "calibration_lab.txt"))
    ap.add_argument("--chunks", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--llama-dir")
    ap.add_argument("--run", action="store_true", help="exécuter (sinon dry-run)")
    a = ap.parse_args()
    cmds, state = build_commands(a)
    print(json.dumps(state, indent=2, ensure_ascii=False))
    print("\nCommandes :")
    for c in cmds:
        print("  " + " ".join(c))
    if not a.run:
        print("\nDRY-RUN : rien exécuté. Ajouter --run là où llama.cpp existe.")
        return 0
    missing = [t for t, p in state["outils"].items()
               if p is None and t in ("llama-quantize", "llama-imatrix")]
    if missing or not state["convertisseur"]:
        print(f"REFUS : outils manquants {missing}, convertisseur "
              f"{state['convertisseur']}. Compiler llama.cpp d'abord.",
              file=sys.stderr)
        return 2
    Path(a.workdir).mkdir(parents=True, exist_ok=True)
    for c in cmds:
        print("+", " ".join(c), flush=True)
        subprocess.run(c, check=True)
    for fname, _, _ in CANDIDATES:
        p = Path(a.workdir) / fname
        if p.exists():
            s = p.stat().st_size
            print(f"{fname} : {s:,} octets ({s/1e9:.3f} Go) "
                  f"{'OK ≤1,2 Go' if s <= LIMIT else 'DÉPASSE 1,2 Go'}")
    print("Ensuite : eval_gguf.py sur chaque candidat + llama-bench, gates README.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
