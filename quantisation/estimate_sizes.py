#!/usr/bin/env python3
"""Estimation calibrée des tailles GGUF Q4/Q5/Q6 pour SQLi-1B (Qwen2.5-1.5B).

Calibrée sur le Q4_K_M réel local : 1 543 714 304 params, en-tête/tokenizer
5 957 152 octets, embeddings liés (token_embd = sortie, pas d'output.weight).
Les recettes K_M mettent les tenseurs sensibles (attn_v, ffn_down, embeddings)
un cran au-dessus ; on réutilise la répartition exacte observée dans le Q4 :
Q6_K = 431 554 560 params, Q4_K = 1 112 014 848, F32 = 144 896 (normes).

Usage : python3 estimate_sizes.py [--gguf ../sqli-1b-q4_k_m.gguf] [--limit 1200000000]
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from gguf_inspect import inspect, GGML_TYPES

LIMIT = 1_200_000_000  # 1,2 Go décimal, contrainte spec

# octets par élément par type (bloc ggml)
BPE = {name: nbytes / block for name, block, nbytes in GGML_TYPES.values()}


def size_for(assignment: dict[str, int], header: int) -> int:
    """assignment : type -> nombre de params. Ajoute en-tête + alignement."""
    total = header + sum(int(n * BPE[t]) for t, n in assignment.items())
    return (total + 31) // 32 * 32


def candidates(info: dict, limit: int = LIMIT) -> dict:
    tensors = info["tensors"]
    header = info["data_start"]
    emb = sum(t["params"] for t in tensors if t["name"] == "token_embd.weight")
    norms = sum(t["params"] for t in tensors if t["type"] == "F32")
    body = info["total_params"] - emb - norms
    # sensibles hors embeddings, déduits du Q4_K_M réel (attn_v + ffn_down en Q6)
    sens = info["params_by_type"].get("Q6_K", 0) - emb
    rest = body - sens
    # catégories fines pour les mixes Q6
    def cat(substr):
        return sum(t["params"] for t in tensors if substr in t["name"])
    ffn_down, attn_v = cat("ffn_down"), cat("attn_v")
    ffn_up_gate = cat("ffn_up") + cat("ffn_gate")
    attn_qk = cat("attn_q") + cat("attn_k") + cat("attn_output")
    out = {}
    def add(name, assignment, note):
        s = size_for(assignment, header)
        out[name] = {"bytes_est": s, "go": round(s / 1e9, 3),
                     "sous_limite": s <= limit, "marge_octets": limit - s,
                     "note": note}
    add("Q4_K_M (réel, contrôle)", {"Q4_K": rest, "Q6_K": sens + emb, "F32": norms},
        "doit retomber sur 986 054 688 octets")
    add("Q4_K_M + imatrix", {"Q4_K": rest, "Q6_K": sens + emb, "F32": norms},
        "imatrix ne change pas la taille")
    add("Q5_K_M + imatrix", {"Q5_K": rest, "Q6_K": sens + emb, "F32": norms},
        "candidat principal : tient avec marge")
    add("Q6_K plein + imatrix", {"Q6_K": body + emb, "F32": norms},
        "dépasse la limite")
    add("Q6_K, embeddings Q5_K", {"Q6_K": body, "Q5_K": emb, "F32": norms},
        "embeddings liés = tête de sortie aussi dégradée")
    add("Q6_K, embeddings Q4_K", {"Q6_K": body, "Q4_K": emb, "F32": norms},
        "encore au-dessus, de peu")
    add("Q6_K, embeddings Q4_K + ffn_down/attn_v Q5_K",
        {"Q6_K": body - ffn_down - attn_v, "Q5_K": ffn_down + attn_v,
         "Q4_K": emb, "F32": norms},
        "mixte ciblé : tient, à valider par score")
    add("Q6_K, embeddings Q3_K", {"Q6_K": body, "Q3_K": emb, "F32": norms},
        "tient mais embeddings/sortie très dégradés, déconseillé")
    add("Mixte 64% Q6 / 36% Q5 (cible bpw)",
        {"Q6_K": int((body + emb) * 0.64), "Q5_K": (body + emb) - int((body + emb) * 0.64),
         "F32": norms},
        "si llama-quantize récent : --target-size / --target-bpw")
    add("Q8_0", {"Q8_0": body + emb, "F32": norms}, "référence qualité, hors limite")
    add("F16/BF16 source", {"F16": body + emb, "F32": norms}, "source de quantification")
    out["_params"] = {"total": info["total_params"], "embeddings_lies": emb,
                      "sensibles_attn_v_ffn_down": sens, "reste": rest,
                      "normes_f32": norms, "header_octets": header,
                      "ffn_up_gate": ffn_up_gate, "attn_qk_output": attn_qk}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=str(Path(__file__).parent.parent / "sqli-1b-q4_k_m.gguf"))
    ap.add_argument("--limit", type=int, default=LIMIT)
    a = ap.parse_args()
    info = inspect(Path(a.gguf))
    res = candidates(info, a.limit)
    print(json.dumps({"limite_octets": a.limit, "candidats": res}, indent=2, ensure_ascii=False))
    reel = info["file_bytes"]
    est = res["Q4_K_M (réel, contrôle)"]["bytes_est"]
    print(f"\nContrôle calibration : estimé {est:,} vs réel {reel:,} "
          f"(écart {est - reel:+,} octets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
