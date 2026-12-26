#!/usr/bin/env python3
"""Tests à sec du kernel GGUF CPU : aucun torch, aucun réseau, aucun GPU.

Vérifie syntaxe, garde de temps, découverte des entrées, manifest/hash,
estimations de taille sous la limite, et absence de référence benchmark.
"""
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
os.environ.setdefault("WORK_ROOT", tempfile.mkdtemp(prefix="gguf-test-"))
spec = importlib.util.spec_from_file_location(
    "kernel_gguf_cpu", HERE / "kernel_gguf_cpu.py")
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)

checks = []


def check(name, cond):
    checks.append((name, bool(cond)))
    print(("OK  " if cond else "FAIL"), name)


# 1. Garde de temps : fits() respecte budget et réserve.
k.MAX_HOURS = 1.0  # 3600 s ; elapsed ~0
check("fits petit tient", k.fits(600))
check("fits avec réserve dépasse", not k.fits(3000))  # 3000+900 > 3600
check("fits sans réserve tient", k.fits(3000, reserve=0))
check("fits énorme refusé", not k.fits(10_800))
k.MAX_HOURS = 10.5
check("imatrix 256 + quantize tient en 10,5 h",
      k.fits(k.ESTIMATED_SECONDS["imatrix_256"]
             + k.ESTIMATED_SECONDS["quantize"]))
# Budget total prudent : install+merge+convert+2 quantize+imatrix < 10,5 h
total = (k.ESTIMATED_SECONDS["install"] + k.ESTIMATED_SECONDS["merge"]
         + k.ESTIMATED_SECONDS["convert"]
         + 2 * k.ESTIMATED_SECONDS["quantize"]
         + k.ESTIMATED_SECONDS["imatrix_256"] + k.RESERVE_SECONDS)
check(f"budget prudent total {total/3600:.2f} h ≤ 10,5 h",
      total <= 10.5 * 3600)

# 2. Tailles estimées : candidats sous la limite, bf16 au-dessus (normal).
for name in ("q5_k_m", "q6mix", "q4_k_m"):
    check(f"{name} estimé ≤1,2 Go",
          k.ESTIMATED_BYTES[name] <= k.LIMIT_BYTES)
check("bf16 estimé > limite (source, pas livrable)",
      k.ESTIMATED_BYTES["bf16"] > k.LIMIT_BYTES)
check("Q5 marge ≥ 50 Mo",
      k.LIMIT_BYTES - k.ESTIMATED_BYTES["q5_k_m"] >= 50_000_000)

# 3. Découverte des entrées sur fausse arborescence Kaggle.
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    deep = root / "sqli-1b-gguf-inputs" / "adapter-pilot"
    deep.mkdir(parents=True)
    (deep / "adapter_model.safetensors").write_bytes(b"fake")
    (deep / "adapter_config.json").write_text("{}")
    (root / "sqli-1b-gguf-inputs" / "calibration_lab.txt").write_text("x")
    check("find_adapter trouve le dossier",
          k.find_adapter(root) == deep)
    check("find_corpus trouve le corpus",
          k.find_corpus(root).name == "calibration_lab.txt")
    try:
        k.find_adapter(root / "vide")
        check("find_adapter vide lève", False)
    except FileNotFoundError:
        check("find_adapter vide lève", True)

# 4. Manifest + hash incrémental.
with tempfile.TemporaryDirectory() as td:
    k.WORK_ROOT = Path(td)
    f = Path(td) / "sqli-1b-q5_k_m-imatrix.gguf"
    f.write_bytes(b"GGUF" + b"\0" * 1000)
    info = k.record_artifact("gguf_q5_k_m_imatrix", f)
    check("record_artifact taille", info["octets"] == 1004)
    check("record_artifact sha256 64 hex", len(info["sha256"]) == 64)
    check("record_artifact sous limite", info["sous_limite_1_2_go"])
    manifest = json.loads((Path(td) / "manifest_gguf.json").read_text())
    check("manifest écrit sur disque",
          manifest["artefacts"]["gguf_q5_k_m_imatrix"]["octets"] == 1004)
    check("sha256_of stable", k.sha256_of(f) == info["sha256"])

# 5. Étape journalisée même en échec.
k.MANIFEST["etapes"] = {}
try:
    with k.step("etape_test"):
        raise RuntimeError("boom")
except RuntimeError:
    pass
check("étape en échec journalisée",
      k.MANIFEST["etapes"]["etape_test"]["statut"] == "echec")

# 6. Aucune référence benchmark/eval dans le kernel (anti-leak choix quant).
src = (HERE / "kernel_gguf_cpu.py").read_text()
for forbidden in ("benchmark-v17", "benchmark-v18", "eval_sft", "gold"):
    check(f"aucune référence {forbidden}", forbidden not in src)
check("base 1,5B max", "Qwen2.5-1.5B" in k.BASE_MODEL)
check("corpus sha256 attendu renseigné", len(k.CORPUS_SHA256) == 64)
check("Q6 mixte = embeddings q4_k + attn_v/ffn_down q5_k",
      k.Q6MIX_EXTRA == ["--token-embedding-type", "q4_k",
                        "--tensor-type", "attn_v=q5_k",
                        "--tensor-type", "ffn_down=q5_k"])

failed = [n for n, ok in checks if not ok]
print(f"\n{len(checks) - len(failed)}/{len(checks)} checks OK")
sys.exit(1 if failed else 0)
