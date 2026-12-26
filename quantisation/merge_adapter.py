#!/usr/bin/env python3
"""Fusionne l'adapter LoRA SQLi-1B dans la base Qwen2.5-1.5B -> dossier HF bf16.

À lancer là où torch+peft+transformers existent (Kaggle/Colab/Codespaces),
PAS ici : aucun de ces paquets n'est installé localement (vérifié 2026-12-25).
Le bf16 fusionné (~3,09 Go) est la source de convert_hf_to_gguf.py.
Ne jamais quantifier depuis un GGUF déjà quantifié (requantisation = perte).

Usage :
  python3 merge_adapter.py --adapter ./adapter --out ./merged-bf16
  python3 merge_adapter.py --check        # vérifie seulement les dépendances
"""
from __future__ import annotations
import argparse, importlib.util, sys

BASE = "Qwen/Qwen2.5-1.5B-Instruct"  # 1,5B max, spec ferme


def check() -> dict:
    return {m: importlib.util.find_spec(m) is not None
            for m in ("torch", "peft", "transformers", "accelerate")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", help="dossier adapter PEFT (adapter_model.safetensors)")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="./merged-bf16")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    deps = check()
    print("dépendances :", deps)
    if a.check:
        return 0 if all(deps.values()) else 1
    if not all(deps.values()):
        print("MANQUANT : installer torch peft transformers accelerate "
              "sur la machine GPU/CPU choisie, pas de téléchargement ici.",
              file=sys.stderr)
        return 2
    if not a.adapter:
        print("--adapter requis", file=sys.stderr)
        return 2
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(
        a.base, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, a.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print(f"fusionné -> {a.out} (bf16, ~3,09 Go attendus)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
