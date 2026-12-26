#!/usr/bin/env python3
"""Tests locaux v30, données factices, aucun GPU/torch requis."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kernel_v30 import (encode_ids, curriculum_order, memory_estimate,
                        memory_report, steps_estimate, run_config,
                        select_eval_subset, select_stratified_subset,
                        score_predictions, truncate_prompt_ids, MAX_LEN,
                        training_args_kwargs, ce_normalization,
                        collapse_guard_decision)

def check(name, cond):
    print(("OK " if cond else "FAIL ") + name)
    assert cond, name

# 1. Réponse jamais tronquée, prompt tronqué au milieu
prompt = list(range(5000)); resp = list(range(9000, 9160))
e = encode_ids(prompt, resp)
check("longueur <= MAX_LEN", e["length"] <= MAX_LEN)
check("réponse intacte en queue", e["input_ids"][-160:] == resp)
check("labels réponse = réponse", e["labels"][-160:] == resp)
check("labels prompt masqués", all(x == -100 for x in e["labels"][:-160]))
check("supervisés = 160", e["supervised"] == 160)
check("tête du prompt gardée", e["input_ids"][:10] == list(range(10)))
check("queue du prompt gardée", e["input_ids"][-161] == 4999)

# 2. Prompt court inchangé
e2 = encode_ids([1, 2, 3], [4, 5])
check("prompt court intact", e2["input_ids"] == [1, 2, 3, 4, 5]
      and e2["labels"] == [-100, -100, -100, 4, 5])

# 3. Réponse trop longue rejetée
try:
    encode_ids([1], list(range(MAX_LEN)))
    check("réponse >= max_len rejetée", False)
except ValueError:
    check("réponse >= max_len rejetée", True)

# 4. Curriculum : bloc 1 riche en extraction/négatifs, aucun exemple perdu
rows = ([{"id": i, "label": "positif", "type": "union", "length": 900}
         for i in range(200)]
        + [{"id": 200 + i, "label": "negatif", "type": "aucun", "length": 800}
           for i in range(200)]
        + [{"id": 400 + i, "label": "incertain", "type": "incertain", "length": 700}
           for i in range(600)])
ordered = curriculum_order(rows)
check("curriculum conserve tout", sorted(r["id"] for r in ordered) == list(range(1000)))
first = ordered[:200]
from collections import Counter as _C
_fc = _C(r["label"] for r in first)
check(f"v30.1 phase A entrelacee, 3 labels presents {_fc}",
      all(_fc[l] >= 30 for l in ("positif", "negatif", "incertain")))
check("v30.1 phase A enrichie positif (45 % cible)",
      _fc["positif"] >= 80)
check("curriculum déterministe",
      [r["id"] for r in curriculum_order(rows)] == [r["id"] for r in ordered])

# 5. Mémoire : sparse << dense, crash v28 reproduit par le calcul
rep = memory_report()
for k, v in rep.items():
    print(k, v)
check("v30 sparse logits < 1 Gio",
      rep["v30 batch4 seq1024 sparse"]["logits_total_gib"] < 1.0)
check("v30 dense seq1024 > 5 Gio (interdit)",
      rep["v30 batch4 seq1024 dense (interdit)"]["logits_total_gib"] > 5.0)
check("crash batch16 seq512 logits fp32 ~4,6 Gio (log OOM: 4,64)",
      abs(rep["v28-crash batch16 seq512 dense"]["logits_fp32_gib"] - 4.64) < 0.15)

# 6. Steps
check("steps 48000 = 3000", steps_estimate(48000) == 3000)

# 7. Mode pilote : défaut inchangé, PILOT plafonne à 500
full = run_config({})
check("défaut run complet illimité", full["pilot"] is False
      and full["max_steps"] == 0 and full["eval_limit"] == 0
      and full["eval_splits"] == ["eval", "benchmark"]
      and full["adapter_name"] == "adapter")
pilot = run_config({"PILOT": "1"})
check("PILOT=1 -> 500 steps, éval 200, eval seul",
      pilot["pilot"] is True and pilot["max_steps"] == 500
      and pilot["eval_limit"] == 200 and pilot["eval_splits"] == ["eval"]
      and pilot["adapter_name"] == "adapter-pilot")
check("PILOT + MAX_STEPS=3000 plafonné 500",
      run_config({"PILOT": "1", "MAX_STEPS": "3000"})["max_steps"] == 500)
check("PILOT + MAX_STEPS=250 respecté",
      run_config({"PILOT": "1", "MAX_STEPS": "250"})["max_steps"] == 250)
check("MAX_STEPS seul sans PILOT respecté",
      run_config({"MAX_STEPS": "700"})["max_steps"] == 700)
for bad in ({"PILOT": "oui"}, {"MAX_STEPS": "-1"}, {"MAX_STEPS": "abc"}):
    try:
        run_config(bad); check(f"config invalide rejetée {bad}", False)
    except ValueError:
        check(f"config invalide rejetée {bad}", True)

# 8. Sous-échantillon éval stratifié et déterministe
gold = ([{"id": f"p{i}", "label": "positif", "type": "union"}
         for i in range(100)]
        + [{"id": f"n{i}", "label": "negatif", "type": "aucun"}
           for i in range(100)]
        + [{"id": f"u{i}", "label": "incertain", "type": "incertain"}
           for i in range(100)])
sub = select_eval_subset(gold, 30)
from collections import Counter
check("subset 30 équilibré labels",
      Counter(r["label"] for r in sub) == Counter(
          {"positif": 10, "negatif": 10, "incertain": 10}))
check("subset déterministe",
      [r["id"] for r in select_eval_subset(gold, 30)]
      == [r["id"] for r in sub])
check("subset limit 0 = tout", len(select_eval_subset(gold, 0)) == 300)

# 9. Scoring pilote : label/type/extraction/FP/format
def txt(label, typ):
    return (f"Verdict : {label}\nType : {typ}\nLecture : x\n"
            "Test en paire : x\nResultat attendu : x\nInterpretation : x\n"
            "Extraction lab : x\nPreuve lab : x\nProchaine etape : x")
gold2 = [{"id": "a", "label": "positif", "type": "union"},
         {"id": "b", "label": "negatif", "type": "aucun"},
         {"id": "c", "label": "incertain", "type": "incertain"},
         {"id": "d", "label": "positif", "type": "error"}]
preds = [{"id": "a", "text": txt("positif", "union")},
         {"id": "b", "text": txt("positif", "union")},
         {"id": "c", "text": "illisible"},
         {"id": "d", "text": txt("incertain", "incertain")}]
sc = score_predictions(gold2, preds)
check("score label 1/4", sc["label_acc"] == 0.25)
check("score type positifs 1/2", sc["type_acc_positifs"] == 0.5)
check("score extraction 1/2 (union+error réels)", sc["extraction_n"] == 2 and sc["type_acc_extraction"] == 0.5)
check("score FP 1/2", sc["fp"] == 1 and sc["fp_rate"] == 0.5)
check("score format 3/4", sc["format_rate"] == 0.75)
check("score refuge 1", sc["refuge_incertain"] == 1)
print("TOUS LES TESTS PASSENT")

# 10. Types réels + pilote plafonné : aucun label absent (bug 2026-12-25)
real = ([{"id": f"p{t}{i}", "label": "positif", "type": t, "length": 900}
         for t in ("union", "boolean", "error", "time", "second-order")
         for i in range(200)]
        + [{"id": f"n{i}", "label": "negatif", "type": "aucun", "length": 800}
           for i in range(1000)]
        + [{"id": f"u{i}", "label": "incertain", "type": "incertain", "length": 700}
           for i in range(1000)])
sub = select_stratified_subset(real, 600)
check("subset train 600 équilibré labels réels",
      Counter(r["label"] for r in sub) == Counter(
          {"positif": 200, "negatif": 200, "incertain": 200}))
pilot_order = curriculum_order(sub)
check("pilote: les 3 labels vus avant la fin",
      Counter(r["label"] for r in pilot_order) == Counter(
          {"positif": 200, "negatif": 200, "incertain": 200}))
check("v30.1 pilote: incertain present des le debut",
      any(r["label"] == "incertain" for r in pilot_order[:60]))
# Regression effondrement pilote 2026-12-26 : aucune fenetre mono-label
for _w in range(0, len(pilot_order) - 159, 160):
    _wc = Counter(r["label"] for r in pilot_order[_w:_w + 160])
    assert all(_wc[l] >= 20 for l in ("positif", "negatif", "incertain")), (_w, _wc)
check("v30.1 aucune fenetre 160 mono-label (pilote reel simule)", True)
sc2 = score_predictions(
    [{"id": "a", "label": "positif", "type": "union"},
     {"id": "b", "label": "positif", "type": "boolean"}],
    [{"id": "a", "text": txt("positif", "union")},
     {"id": "b", "text": txt("positif", "error")}])
check("score extraction types réels 1/2, n=2",
      sc2["extraction_n"] == 2 and sc2["type_acc_extraction"] == 0.5)
check("format exige Extraction lab (9 sections)",
      sc2["format_rate"] == 1.0 and score_predictions(
          [{"id": "a", "label": "positif", "type": "union"}],
          [{"id": "a", "text": txt("positif", "union").replace(
              "Extraction lab : x\n", "")}])["format_rate"] == 0.0)
tr = truncate_prompt_ids(list(range(5000)), 864)
check("truncate uniforme longueur = budget", len(tr) == 864)
check("truncate uniforme ordre + sans doublon",
      tr == sorted(set(tr)))
check("truncate uniforme tête system intacte", tr[:160] == list(range(160)))
check("truncate uniforme queue intacte", tr[-16:] == list(range(4984, 5000)))
check("truncate uniforme couverture: chaque bloc de 500 a des tokens gardés",
      all(any(b * 500 <= x < (b + 1) * 500 for x in tr) for b in range(10)))
check("truncate uniforme prompt court intact",
      truncate_prompt_ids(list(range(100)), 864) == list(range(100)))
check("truncate uniforme petit budget",
      len(truncate_prompt_ids(list(range(100)), 40)) == 40)
# Régression éval 2026-12-25 22:53 : cache KV réactivé après train
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "kernel_v30.py")).read()
check("éval réactive use_cache + désactive gradient checkpointing",
      "model.config.use_cache = True" in _src
      and "gradient_checkpointing_disable" in _src)
# Régression 2026-12-25 23:53 : transformers Kaggle rejette warmup_ratio
# (log v28-opt : kwargs retenus contiennent warmup_steps, pas warmup_ratio)
_kaggle_sig = {"output_dir", "per_device_train_batch_size",
               "gradient_accumulation_steps", "num_train_epochs", "max_steps",
               "learning_rate", "lr_scheduler_type", "warmup_steps",
               "logging_steps", "save_strategy", "save_steps",
               "save_total_limit", "report_to", "fp16", "optim", "seed",
               "dataloader_num_workers", "remove_unused_columns",
               "gradient_checkpointing", "train_sampling_strategy"}
_kw, _dropped = training_args_kwargs(500, _kaggle_sig, "/tmp/out",
                                     max_steps=500)
check("signature Kaggle: warmup_ratio converti, pilote 500 -> 15 steps",
      "warmup_ratio" not in _kw and _kw.get("warmup_steps") == 15
      and _dropped == [])
_kw2, _ = training_args_kwargs(3000, _kaggle_sig, "/tmp/out")
check("signature Kaggle: run complet 3000 -> warmup 90, max_steps -1",
      _kw2.get("warmup_steps") == 90 and _kw2.get("max_steps") == -1)
_kw3, _d3 = training_args_kwargs(500, _kaggle_sig | {"warmup_ratio"},
                                 "/tmp/out", max_steps=500)
check("signature avec warmup_ratio: ratio gardé, pas de warmup_steps",
      _kw3.get("warmup_ratio") == 0.03 and "warmup_steps" not in _kw3)
check("meta_partial écrit avant éval (régression session 12 h)",
      "meta_partial.json" in _src
      and _src.index("meta_partial.json") < _src.index("def predict"))

# Regression 2026-12-26 00:53 : num_items_in_batch ignore = gradient xACCUM
check("CE avec num_items: sum/num_items (batch effectif)",
      ce_normalization(2560, 640) == ("sum", 2560.0))
check("CE sans num_items: moyenne micro-batch (Trainer divise)",
      ce_normalization(None, 640) == ("mean", 640.0)
      and ce_normalization(0, 640)[0] == "mean")
check("compute_loss transmet num_items_in_batch (sparse + repli dense)",
      _src.count("num_items_in_batch") >= 5)
check("pilote: subset stratifie avant tokenisation",
      _src.index("selectionnes avant tokenisation")
      < _src.index("AutoTokenizer.from_pretrained"))
# Audit 2026-12-26 01:53 : compat transformers 5.27.1 (wheel lu, pas devine)
check("curriculum verrouille: train_sampling_strategy sequential",
      _kw.get("train_sampling_strategy") == "sequential")
_kw_old, _d_old = training_args_kwargs(
    500, _kaggle_sig - {"train_sampling_strategy"}, "/tmp/out", max_steps=500)
check("vieille signature sans la strategie: filtre+journalise, override couvre",
      "train_sampling_strategy" not in _kw_old
      and _d_old == ["train_sampling_strategy"]
      and "_get_train_sampler" in _src)
check("loss_is_scaled_for_ga jamais force (invariant 2 branches CE)",
      "loss_is_scaled_for_ga =" not in _src
      and "loss_is_scaled_for_ga=True" not in _src)
check("versions transformers/peft/torch journalisees dans meta",
      '"versions": VERSIONS' in _src and _src.count('"versions"') >= 2)
print("TESTS REELS OK")

# v30.1 garde anti-effondrement (decision pure)
_stop, _info = collapse_guard_decision(["positif"] * 30,
                                       ["positif", "negatif", "incertain"] * 10, 300)
check("garde: mono-label step300 -> arret", _stop and _info["part_max"] == 1.0)
_stop2, _ = collapse_guard_decision(["positif"] * 30,
                                    ["positif", "negatif", "incertain"] * 10, 100)
check("garde: trop tot (step100) -> pas d'arret", not _stop2)
_stop3, _info3 = collapse_guard_decision(
    ["positif", "negatif", "incertain"] * 10,
    ["positif", "negatif", "incertain"] * 10, 300)
check("garde: distribution saine -> continue", not _stop3 and _info3["label_acc"] == 1.0)
check("v30.1 mono-GPU epingle avant torch + device_map mono",
      'os.environ["CUDA_VISIBLE_DEVICES"]' in _src
      and 'device_map={"": 0}' in _src
      and 'quantization_config=bnb, device_map="auto"' not in _src)
check("v30.1 sparse: labels/mask sur hidden.device, cibles sur logits.device",
      "labels[:, 1:].to(hidden.device)" in _src
      and "shift_labels[mask].to(logits.device)" in _src)
check("v30.1 fallback sparse persistant = arret quota",
      "SPARSE_FALLBACK_MAX" in _src)
check("v30.1 garde branchee dans les callbacks",
      "CollapseGuard()" in _src and "guard_history" in _src)
print("TESTS V30.1 OK")
