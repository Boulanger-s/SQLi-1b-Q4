#!/usr/bin/env python3
"""Kernel Kaggle CPU : adapter LoRA SQLi-1B -> GGUF Q5_K_M + imatrix.

Autonome, sans arguments (Kaggle script). Entrées attendues dans un dataset
privé attaché (monté sous /kaggle/input) :
  - adapter PEFT : adapter_model.safetensors + adapter_config.json
    (dossier adapter-pilot/ ou adapter/, découverte automatique)
  - calibration_lab.txt : corpus imatrix train uniquement (600 cas,
    sha256 attendu ci-dessous ; aucun eval, aucun benchmark)

Étapes, chacune sauvegardée dans /kaggle/working dès produite, avec
SHA256 + taille dans manifest_gguf.json (réécrit après chaque artefact) :
  0. copie de l'adapter + hash (sécurise l'entrée)
  1. fusion LoRA dans Qwen/Qwen2.5-1.5B-Instruct bf16 (CPU)
  2. conversion GGUF bf16 (convert_hf_to_gguf.py de llama.cpp)
  3. Q5_K_M sans imatrix (filet de sécurité rapide, déjà ≤1,2 Go)
  4. imatrix 256 chunks sur le corpus de calibration
  5. Q5_K_M + imatrix (candidat principal ~1,125 Go)
  6. Q6 mixte + imatrix si le temps le permet (~1,160 Go)
  7. Q4_K_M + imatrix si le temps le permet (repli vitesse)
Aucun benchmark n'est lu ni utilisé pour choisir le quant : seuls la
taille réelle et le temps restant décident ici. Le choix Q5 vs Q6mix se
fera ensuite sur éval interne (gates quantisation/README.md).

Garde de temps : session Kaggle 12 h ; MAX_HOURS borne le travail
utile, chaque étape optionnelle n'est lancée que si son estimation
tient dans le budget restant moins une réserve d'export.

Config par variables d'environnement (toutes optionnelles) :
  MAX_HOURS (défaut 10.5), IMATRIX_CHUNKS (256), THREADS (4),
  BASE_MODEL, INPUT_ROOT (/kaggle/input), WORK_ROOT (/kaggle/working)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK_ROOT = Path(os.environ.get("WORK_ROOT", "/kaggle/working"))
MAX_HOURS = float(os.environ.get("MAX_HOURS", "10.5"))
IMATRIX_CHUNKS = int(os.environ.get("IMATRIX_CHUNKS", "256"))
THREADS = int(os.environ.get("THREADS", "4"))
LIMIT_BYTES = 1_200_000_000
CORPUS_SHA256 = "0f26ff9bda4a7b481714fc570386dc0897a95cde5c79c85a0111e21e4c2176d4"
# Tailles calibrées au octet près sur le Q4 réel (quantisation/README.md).
ESTIMATED_BYTES = {
    "bf16": 3_093_000_000,
    "q5_k_m": 1_125_000_000,
    "q6mix": 1_160_000_000,
    "q4_k_m": 986_054_688,
}
# Estimations prudentes en secondes sur 4 cœurs (non mesurées, README).
ESTIMATED_SECONDS = {
    "install": 900,        # pip peft/gguf + clone/build llama.cpp
    "merge": 1800,         # chargement base bf16 + fusion + save
    "convert": 900,
    "quantize": 900,       # par candidat
    "imatrix_256": 10_800, # 1 à 3 h annoncées ; borne haute
}
RESERVE_SECONDS = 900      # export final + manifest + marge session

START = time.monotonic()
MANIFEST: dict = {"base": BASE_MODEL, "etapes": {}, "artefacts": {}}


def elapsed() -> float:
    return time.monotonic() - START


def remaining() -> float:
    return MAX_HOURS * 3600 - elapsed()


def fits(estimated_seconds: float, reserve: float = RESERVE_SECONDS) -> bool:
    """Vrai si l'étape tient dans le budget restant, réserve incluse."""
    return estimated_seconds + reserve <= remaining()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record_artifact(name: str, path: Path) -> dict:
    info = {
        "fichier": path.name,
        "octets": path.stat().st_size,
        "sha256": sha256_of(path),
        "sous_limite_1_2_go": path.stat().st_size <= LIMIT_BYTES,
        "a_elapsed_s": round(elapsed(), 1),
    }
    MANIFEST["artefacts"][name] = info
    write_manifest()
    print(f"[artefact] {name}: {info['octets']:,} octets "
          f"sha256={info['sha256'][:16]}…", flush=True)
    return info


def write_manifest() -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = WORK_ROOT / "manifest_gguf.json.tmp"
    tmp.write_text(json.dumps(MANIFEST, indent=2, ensure_ascii=False))
    tmp.replace(WORK_ROOT / "manifest_gguf.json")


def step(name: str):
    """Context manager minimal : durée journalisée même en cas d'échec."""
    class _Step:
        def __enter__(self):
            self.t0 = time.monotonic()
            print(f"[{name}] début (elapsed {elapsed():.0f}s, "
                  f"restant {remaining():.0f}s)", flush=True)
            return self

        def __exit__(self, exc_type, exc, tb):
            dur = time.monotonic() - self.t0
            MANIFEST["etapes"][name] = {
                "duree_s": round(dur, 1),
                "statut": "echec" if exc_type else "ok",
                **({"erreur": repr(exc)} if exc_type else {}),
            }
            write_manifest()
            print(f"[{name}] {'ÉCHEC' if exc_type else 'ok'} en {dur:.0f}s",
                  flush=True)
            return False
    return _Step()


def run(cmd: list[str], **kw) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def find_adapter(root: Path) -> Path:
    """Dossier contenant adapter_model.safetensors, le plus proche d'abord."""
    candidates = sorted(root.rglob("adapter_model.safetensors"),
                        key=lambda p: len(p.parts))
    if not candidates:
        raise FileNotFoundError(
            f"adapter_model.safetensors introuvable sous {root} ; "
            "attacher le dataset privé contenant l'adapter pilote")
    return candidates[0].parent


def find_corpus(root: Path) -> Path:
    candidates = sorted(root.rglob("calibration_lab.txt"),
                        key=lambda p: len(p.parts))
    if not candidates:
        raise FileNotFoundError(
            f"calibration_lab.txt introuvable sous {root} ; l'ajouter au "
            "dataset d'entrée (quantisation/calibration_lab.txt)")
    return candidates[0]


def install_deps() -> Path:
    """Installe peft/gguf si absents, clone et compile llama.cpp (CPU)."""
    import importlib.util
    missing = [m for m in ("peft", "gguf", "sentencepiece")
               if importlib.util.find_spec(m) is None]
    if missing:
        run([sys.executable, "-m", "pip", "install", "-q", *missing])
    llama = WORK_ROOT / "llama.cpp"
    if not (llama / "convert_hf_to_gguf.py").exists():
        run(["git", "clone", "--depth", "1",
             "https://github.com/ggml-org/llama.cpp", str(llama)])
    bindir = llama / "build" / "bin"
    if not (bindir / "llama-quantize").exists():
        run(["cmake", "-S", str(llama), "-B", str(llama / "build"),
             "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF",
             "-DGGML_NATIVE=ON"])
        run(["cmake", "--build", str(llama / "build"), "-j", str(THREADS),
             "--target", "llama-quantize", "llama-imatrix", "llama-cli"])
    return llama


def merge(adapter: Path, out: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, str(adapter))
    model = model.merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)


def quantize(llama: Path, bf16: Path, out: Path, qtype: str,
             imatrix: Path | None = None, extra: list[str] | None = None):
    cmd = [str(llama / "build" / "bin" / "llama-quantize")]
    if imatrix is not None:
        cmd += ["--imatrix", str(imatrix)]
    cmd += extra or []
    cmd += [str(bf16), str(out), qtype, str(THREADS)]
    run(cmd)


Q6MIX_EXTRA = ["--token-embedding-type", "q4_k",
               "--tensor-type", "attn_v=q5_k",
               "--tensor-type", "ffn_down=q5_k"]


def main() -> int:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST["config"] = {
        "max_hours": MAX_HOURS, "imatrix_chunks": IMATRIX_CHUNKS,
        "threads": THREADS, "limite_octets": LIMIT_BYTES,
        "estimations_octets": ESTIMATED_BYTES,
    }
    write_manifest()

    adapter_src = find_adapter(INPUT_ROOT)
    corpus = find_corpus(INPUT_ROOT)
    corpus_hash = sha256_of(corpus)
    MANIFEST["corpus"] = {"sha256": corpus_hash,
                          "conforme_attendu": corpus_hash == CORPUS_SHA256}
    if corpus_hash != CORPUS_SHA256:
        print("ATTENTION : corpus différent du calibration_lab.txt "
              "attendu (train uniquement). Vérifier avant de faire "
              "confiance à l'imatrix.", flush=True)

    # 0. Sécuriser l'entrée avant tout le reste.
    with step("copie_adapter"):
        adapter_copy = WORK_ROOT / "adapter-entree"
        if adapter_copy.exists():
            shutil.rmtree(adapter_copy)
        shutil.copytree(adapter_src, adapter_copy)
        for f in sorted(adapter_copy.iterdir()):
            if f.is_file():
                record_artifact(f"adapter/{f.name}", f)

    with step("install"):
        llama = install_deps()

    merged = WORK_ROOT / "merged-bf16"
    with step("merge"):
        merge(adapter_copy, merged)
    for f in sorted(merged.iterdir()):
        if f.is_file() and f.suffix in (".safetensors", ".json"):
            record_artifact(f"merged/{f.name}", f)

    bf16 = WORK_ROOT / "sqli-1b-bf16.gguf"
    with step("convert_bf16"):
        run([sys.executable, str(llama / "convert_hf_to_gguf.py"),
             str(merged), "--outtype", "bf16", "--outfile", str(bf16)])
    record_artifact("gguf_bf16", bf16)
    # Le dossier HF fusionné ne sert plus ; libérer le disque de session.
    shutil.rmtree(merged, ignore_errors=True)

    # 3. Filet de sécurité : un GGUF utilisable avant la longue imatrix.
    q5_plain = WORK_ROOT / "sqli-1b-q5_k_m.gguf"
    with step("quantize_q5_sans_imatrix"):
        quantize(llama, bf16, q5_plain, "Q5_K_M")
    record_artifact("gguf_q5_k_m_sans_imatrix", q5_plain)

    # 4. Imatrix, seulement si elle tient dans le budget.
    imatrix_est = ESTIMATED_SECONDS["imatrix_256"] * IMATRIX_CHUNKS / 256
    if not fits(imatrix_est + ESTIMATED_SECONDS["quantize"]):
        print(f"imatrix sautée : estimation {imatrix_est:.0f}s + quantize "
              f"> restant {remaining():.0f}s - réserve. Le Q5 sans "
              "imatrix reste le livrable.", flush=True)
        MANIFEST["etapes"]["imatrix"] = {"statut": "sautee_temps"}
        write_manifest()
        return 0

    imatrix = WORK_ROOT / "imatrix.gguf"
    with step("imatrix"):
        run([str(llama / "build" / "bin" / "llama-imatrix"),
             "-m", str(bf16), "-f", str(corpus), "-o", str(imatrix),
             "--chunks", str(IMATRIX_CHUNKS), "-t", str(THREADS)])
    record_artifact("imatrix", imatrix)

    q5 = WORK_ROOT / "sqli-1b-q5_k_m-imatrix.gguf"
    with step("quantize_q5_imatrix"):
        quantize(llama, bf16, q5, "Q5_K_M", imatrix)
    record_artifact("gguf_q5_k_m_imatrix", q5)

    # 6-7. Candidats optionnels selon le temps restant.
    optional = [
        ("quantize_q6mix_imatrix", "gguf_q6mix_imatrix",
         WORK_ROOT / "sqli-1b-q6mix-imatrix.gguf", "Q6_K", Q6MIX_EXTRA),
        ("quantize_q4_imatrix", "gguf_q4_k_m_imatrix",
         WORK_ROOT / "sqli-1b-q4_k_m-imatrix.gguf", "Q4_K_M", []),
    ]
    for step_name, art_name, out, qtype, extra in optional:
        if not fits(ESTIMATED_SECONDS["quantize"]):
            print(f"{step_name} sauté : restant {remaining():.0f}s",
                  flush=True)
            MANIFEST["etapes"][step_name] = {"statut": "saute_temps"}
            write_manifest()
            continue
        with step(step_name):
            quantize(llama, bf16, out, qtype, imatrix, extra)
        record_artifact(art_name, out)

    MANIFEST["duree_totale_s"] = round(elapsed(), 1)
    write_manifest()
    print("Terminé. Choix du quant ensuite sur éval interne uniquement "
          "(gates quantisation/README.md), jamais sur benchmark.",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
