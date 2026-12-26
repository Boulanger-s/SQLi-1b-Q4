#!/usr/bin/env python3
"""Tests à sec decision_pilote.py — metas synthétiques, aucun GPU/benchmark."""
import copy
from decision_pilote import decider

def meta(label=0.90, fp=0, fmt=0.99, extr=0.80, duree=6.0, fallbacks=0):
    return {"variant": "v30-pilot", "pilot": True, "global_step": 500,
            "estimated_full_3000_steps_hours": duree,
            "sparse_fallbacks": fallbacks, "peak_memory_reserved_gib": 9.0,
            "loss_first": 2.0, "loss_mean_last_5": 0.5,
            "eval_scores": {"eval": {"n": 200, "label_acc": label, "fp": fp,
                                     "fp_base": 134, "format_rate": fmt,
                                     "type_acc_extraction": extr}}}

checks = []
def check(nom, cond):
    checks.append(cond); print(("ok  " if cond else "FAIL"), nom)

check("v30 gagne sans opt2 (label 0,90 > v0.5+2pts)", decider(meta())["verdict"] == "V30_GAGNE")
check("label = v0.5 -> opt2", decider(meta(label=0.84))["verdict"] == "V28_OPT2")
check("label v0.5+1pt -> inconclusif", decider(meta(label=0.85))["verdict"] == "INCONCLUSIF")
check("format 0,97 -> opt2", decider(meta(fmt=0.97))["verdict"] == "V28_OPT2")
check("fallback sparse -> inconclusif", decider(meta(fallbacks=3))["verdict"] == "INCONCLUSIF")
check("durée 8,5 h -> inconclusif (garde)", decider(meta(duree=8.5))["verdict"] == "INCONCLUSIF")
check("durée 11 h -> opt2 (session)", decider(meta(duree=11.0))["verdict"] == "V28_OPT2")
check("v30 bat opt2", decider(meta(), meta(label=0.88, fp=1))["verdict"] == "V30_GAGNE")
check("opt2 meilleur label -> opt2", decider(meta(label=0.88), meta(label=0.90))["verdict"] == "V28_OPT2")
check("opt2 moins de FP -> opt2", decider(meta(fp=2), meta(fp=0))["verdict"] == "V28_OPT2")
m = meta(); del m["eval_scores"]
check("meta_partial sans éval -> bloqué", decider(m)["verdict"] == "BLOQUE")
m = meta(); m["global_step"] = 320
check("pilote interrompu 320 steps -> bloqué", decider(m)["verdict"] == "BLOQUE")
m = meta(); m["loss_mean_last_5"] = 2.5
check("loss croissante -> inconclusif", decider(m)["verdict"] == "INCONCLUSIF")

print(f"\n{sum(checks)}/{len(checks)} checks OK")
assert all(checks)
