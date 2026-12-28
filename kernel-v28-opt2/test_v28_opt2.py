#!/usr/bin/env python3
"""Tests a sec kernel_v28_opt2 (aucun GPU). Audit 2026-12-26 02:53."""
import importlib.util, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

k = load("k_opt2", HERE / "kernel_v28_opt2.py")
v30 = load("k_v30", HERE.parent / "kernel-v30" / "kernel_v30.py")
n = 0
def check(cond, msg):
    global n; n += 1
    assert cond, msg
    print("OK", msg)

check((k.MAX_LEN, k.BATCH, k.ACCUM) == (512, 8, 2), "seq512 batch8x2 effectif 16")
check(k.steps_estimate(48000) == 3000, "3000 steps run complet")

# Reponse garantie supervisee a seq512 (le bug v28 : full[:512], 0 supervise)
e = k.encode_ids(list(range(1400)), list(range(5000, 5160)))
check(len(e["input_ids"]) == 512 and e["supervised"] == 160
      and e["labels"][-160:] == list(range(5000, 5160))
      and all(x == -100 for x in e["labels"][:-160]),
      "encode seq512 : reponse entiere supervisee, prompt tronque")
e2 = k.encode_ids(list(range(100)), list(range(50)))
check(len(e2["input_ids"]) == 150 and e2["supervised"] == 50,
      "encode court inchange")

# Shuffle seed42 : permutation deterministe, pas de curriculum
rows = [{"id": i, "label": "positif", "type": "union"} for i in range(1000)]
a, b = k.shuffle_order(rows), k.shuffle_order(rows)
check([r["id"] for r in a] == [r["id"] for r in b]
      and sorted(r["id"] for r in a) == list(range(1000))
      and [r["id"] for r in a] != list(range(1000)),
      "shuffle seed42 deterministe, permutation complete")

# TrainingArguments : batch8x2, warmup converti, sequentiel
sig = {"output_dir", "per_device_train_batch_size",
       "gradient_accumulation_steps", "num_train_epochs", "max_steps",
       "learning_rate", "lr_scheduler_type", "warmup_steps",
       "logging_steps", "save_strategy", "save_steps", "save_total_limit",
       "report_to", "fp16", "optim", "seed", "dataloader_num_workers",
       "remove_unused_columns", "gradient_checkpointing",
       "train_sampling_strategy"}
kw, dropped = k.training_args_kwargs(500, sig, "/tmp/out", max_steps=500)
check(kw["per_device_train_batch_size"] == 8
      and kw["gradient_accumulation_steps"] == 2
      and kw["warmup_steps"] == 15 and kw["learning_rate"] == 2e-5
      and kw["train_sampling_strategy"] == "sequential" and dropped == [],
      "kwargs pilote : 8x2, warmup 15, lr 2e-5, sequentiel")
kw2, _ = k.training_args_kwargs(3000, sig, "/tmp/out")
check(kw2["warmup_steps"] == 90 and kw2["max_steps"] == -1,
      "kwargs complet : warmup 90, illimite")

# Pilote identique v30
check(k.run_config({"PILOT": "1"}) == v30.run_config({"PILOT": "1"}),
      "config pilote identique v30 (500 steps, eval 200)")

# Meme sous-ensemble d'eval 200 que v30 sur les donnees reelles v16 :
# l'A/B compare les memes cas, pas deux tirages.
dataset_eval = HERE.parent / "dataset-v16" / "eval.jsonl"
if dataset_eval.exists():
    with dataset_eval.open(encoding="utf-8") as f:
        gold = [json.loads(l) for l in f if l.strip()]
    ids_opt2 = [r["id"] for r in k.select_eval_subset(gold, 200)]
    ids_v30 = [r["id"] for r in v30.select_eval_subset(gold, 200)]
    check(ids_opt2 == ids_v30 and len(ids_opt2) == 200,
          "eval pilote 200 : ids identiques v30/opt2 sur v16 reel")
    from collections import Counter
    check(Counter(r["label"] for r in k.select_eval_subset(gold, 200))
          == {"positif": 66, "negatif": 67, "incertain": 67},
          "eval pilote stratifie 66/67/67")

# Scoring identique v30 (meme parseur, memes sections)
txt = "\n".join(f"{s} : x" for s in k.EVAL_SECTIONS)
txt = txt.replace("Verdict : x", "Verdict : positif").replace("Type : x", "Type : union")
check(k.score_predictions([{"id": "a", "label": "positif", "type": "union"}],
                          [{"id": "a", "text": txt}])["label_acc"] == 1.0,
      "scoring format 9/9 label/type")

print(f"\n{n} checks OK, aucun GPU touche")
