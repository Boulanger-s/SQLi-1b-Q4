#!/usr/bin/env python3
"""Tests CPU du volet quantification : aucun GPU, aucun gros fichier lu en entier
sauf l'en-tête du Q4 réel. Lancer : python3 test_quantisation.py"""
import json, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from gguf_inspect import inspect, tensor_bytes
from estimate_sizes import candidates, LIMIT
from make_imatrix_corpus import render_chatml, load_stratified
from eval_gguf import parse_verdict, score

ok = 0
def check(name, cond):
    global ok
    assert cond, f"ÉCHEC {name}"
    ok += 1
    print(f"  ok {name}")

# 1. arithmétique des blocs ggml
check("Q6_K 256 él = 210 o", tensor_bytes(256, 14) == 210)
check("Q5_K 256 él = 176 o", tensor_bytes(256, 13) == 176)
check("Q4_K 256 él = 144 o", tensor_bytes(256, 12) == 144)

# 2. inspection du Q4 réel + calibration exacte
# Disponible seulement avec l'artéfact privé ou après publication du GGUF.
real_gguf = HERE.parent / "sqli-1b-q4_k_m.gguf"
if real_gguf.exists():
    info = inspect(real_gguf)
    check("params 1,5437B", info["total_params"] == 1_543_714_304)
    check("embeddings liés, pas output.weight",
          not any(t["name"] == "output.weight" for t in info["tensors"]))
    res = candidates(info)
    check("calibration Q4 exacte au octet",
          res["Q4_K_M (réel, contrôle)"]["bytes_est"] == info["file_bytes"])
    check("Q5_K_M tient", res["Q5_K_M + imatrix"]["sous_limite"]
          and res["Q5_K_M + imatrix"]["bytes_est"] == 1_125_056_544)
    check("Q6 plein dépasse", not res["Q6_K plein + imatrix"]["sous_limite"])
    check("Q6 emb Q4 dépasse de peu",
          not res["Q6_K, embeddings Q4_K"]["sous_limite"])
    check("Q6 mixte ciblé tient",
          res["Q6_K, embeddings Q4_K + ffn_down/attn_v Q5_K"]["sous_limite"])

# 3. corpus imatrix : rendu + anti-leak
txt = render_chatml([{"role": "system", "content": "S"},
                     {"role": "user", "content": "U"},
                     {"role": "assistant", "content": "A"}])
check("chatml", txt.startswith("<|im_start|>system\nS<|im_end|>"))
try:
    load_stratified(HERE.parent / "dataset-v16" / "eval_sft_frtext.jsonl", 3, 1)
    check("anti-leak eval refusé", False)
except SystemExit:
    check("anti-leak eval refusé", True)
train_v16 = HERE.parent / "dataset-v16" / "train_sft_frtext.jsonl"
if train_v16.exists():
    rows = load_stratified(train_v16, 30, 1)
    check("stratifié 30 cas", len(rows) == 30)

# 4. scorer frtext sur prédictions factices
lab, typ, fmt = parse_verdict(
    "Verdict: positif\nType: union\nLecture: x\nTest en paire: y\n"
    "Interpretation: z\nProchaine etape: w")
check("parse verdict", (lab, typ, fmt) == ("positif", "union", True))
gold = [{"id": "1", "label": "positif", "type": "union"},
        {"id": "2", "label": "negatif", "type": "aucun"},
        {"id": "3", "label": "incertain", "type": "incertain"}]
preds = {"1": "Verdict: positif\nType: union\nLecture\nTest\nInterpretation\nProchaine",
         "2": "Verdict: positif\nType: union\nLecture\nTest\nInterpretation\nProchaine",
         "3": "Verdict: incertain\nType: incertain\nLecture\nTest\nInterpretation\nProchaine"}
s = score(gold, preds)
check("score label 2/3", s["label_acc"] == round(2 / 3, 4))
check("score FP=1", s["faux_positifs"] == 1)

# 5. pipeline dry-run + merge --check (dépendances absentes attendues ici)
r = subprocess.run([sys.executable, str(HERE / "pipeline.py")],
                   capture_output=True, text=True)
check("pipeline dry-run", r.returncode == 0 and "DRY-RUN" in r.stdout
      and "Q5_K_M" in r.stdout)
r = subprocess.run([sys.executable, str(HERE / "merge_adapter.py"), "--check"],
                   capture_output=True, text=True)
check("merge --check répond", "dépendances" in r.stdout)

# 6. eval --score-only bout en bout sur petit échantillon
eval_v16 = HERE.parent / "dataset-v16" / "eval_sft_frtext.jsonl"
if eval_v16.exists():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "preds.jsonl"
        p.write_text("\n".join(json.dumps({"id": g["id"], "text": preds[g["id"]]})
                               for g in gold), encoding="utf-8")
        r = subprocess.run([sys.executable, str(HERE / "eval_gguf.py"),
                            "--score-only", str(p), "--limit", "3"],
                           capture_output=True, text=True)
        check("eval score-only tourne", r.returncode == 0 and "label_acc" in r.stdout)

print(f"\n{ok} checks OK")
