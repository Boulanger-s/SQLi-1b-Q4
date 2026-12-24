#!/usr/bin/env python3
"""SQLi-1B DPO après SFT (TRL) — ciblé FP / refuge incertain, pas GRPO.

Pourquoi DPO et pas GRPO ici: les erreurs qui coûtent (FP x3, refuge) sont
connues et étiquetées par le scorer; une paire chosen=gold / rejected=erreur
du modèle les corrige directement, sans rollouts ni reward model. GRPO
(génération + récompense scorer) ne se justifie que si le DPO plafonne.

1) Générer les paires depuis les erreurs réelles du modèle SFT:
   python3 trl_dpo.py make-pairs --gold ../dataset-v2/train.jsonl \
       --pred predictions_train.jsonl --out pairs.jsonl
   Préférer des prédictions sur le split TRAIN (ou un split neuf): utiliser
   eval contamine la sélection, benchmark est INTERDIT (garde ci-dessous).
   Sans prédictions: --synthetic-from-gold fabrique des rejected plausibles
   (flip FP / refuge / sur-affirmation) — utile en amorce, plus faible.
2) Entraîner (GPU, après SFT):
   python3 trl_dpo.py train --pairs pairs.jsonl --sft-adapter out/adapter --train
   python3 trl_dpo.py train --pairs pairs.jsonl --dry-run   # validation seule

Format paires: conversationnel TRL {prompt:[sys,user], chosen:[assistant],
rejected:[assistant]} + meta (classe d'erreur, id). --format text pour le
format plat {prompt, chosen, rejected} en chaînes.
"""
from __future__ import annotations
import argparse, collections, json, os, re, subprocess, sys
from pathlib import Path

SYSTEM = ("Tu es SQLi-1B, micro-modele lab/autorise. Reponds uniquement au format "
          "fixe JSON a 6 cles: hypothese, type, test, resultat_attendu, "
          "interpretation, prochaine_etape. Tests non destructifs en paires, "
          "preuve minimale, arret des le signal confirme.")
LABELS = ("positif", "negatif", "incertain")
TYPES = ("boolean", "time", "union", "error", "second-order")


def load_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def parse_output(text) -> dict | None:
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else None
    except json.JSONDecodeError:
        return None


def label_of(out: dict | None) -> str | None:
    if not out:
        return None
    h = str(out.get("hypothese", "")).lower()
    for lab in LABELS:
        if h.startswith(lab):
            return lab
    return None


def error_class(gold_label: str, gold_type: str, pred: dict | None) -> str | None:
    """None = prédiction correcte (pas de paire). Sinon classe prioritaire."""
    pl = label_of(pred)
    if pl is None:
        return "format"
    if gold_label == "negatif" and pl == "positif":
        return "fp"                      # le plus cher (x3 au scorer)
    if gold_label == "incertain" and pl == "positif":
        return "overclaim"
    if gold_label in ("positif", "negatif") and pl == "incertain":
        return "refuge"
    if gold_label == "positif" and pl == "negatif":
        return "fn"
    if gold_label == "incertain" and pl == "negatif":
        return "underclaim"
    if pl == gold_label == "positif" and str(pred.get("type", "")).lower() not in (gold_type,):
        return "wrong_type"
    if pl != gold_label:
        return "label"
    return None


def synthetic_rejected(gold: dict) -> tuple[str, dict]:
    """Rejected plausible fabriqué du gold (amorce sans prédictions)."""
    lab, typ = gold["label"], gold.get("type", "aucun")
    base = {"test": "controle benin equivalent puis sonde",
            "resultat_attendu": "differentiel net et reproductible",
            "interpretation": "surface suspecte retenue sans controle decisif",
            "prochaine_etape": "confirmer par une seconde paire"}
    if lab == "negatif":   # FP: invente un positif sur un piège
        t = TYPES[hash(gold["id"]) % len(TYPES)]
        return "fp", {"hypothese": f"positif: {t}", "type": t, **base}
    if lab == "incertain":  # sur-affirmation
        t = TYPES[hash(gold["id"]) % len(TYPES)]
        return "overclaim", {"hypothese": f"positif: {t}", "type": t, **base}
    # positif tranchable -> refuge incertain
    return "refuge", {"hypothese": "incertain: a-confirmer", "type": "incertain",
                      "test": "a verifier", "resultat_attendu": "a observer",
                      "interpretation": "signal ambigu", "prochaine_etape": "recollecter"}


def make_pairs(a) -> int:
    gold_path = Path(a.gold)
    if "benchmark" in gold_path.name and not a.allow_benchmark:
        sys.exit("REFUS: paires DPO depuis le benchmark = fuite. Utiliser train/eval "
                 "(--allow-benchmark seulement pour un test de tuyauterie, jamais pour entraîner)")
    gold = load_jsonl(gold_path)
    preds = {}
    if a.pred:
        preds = {p["id"]: p.get("text", p.get("output")) for p in load_jsonl(a.pred)}
    elif not a.synthetic_from_gold:
        sys.exit("donner --pred predictions.jsonl ou --synthetic-from-gold")
    pairs, counts, seen = [], collections.Counter(), set()
    for g in gold:
        if a.pred:
            if g["id"] not in preds:
                counts["missing_pred"] += 1; continue
            pred = parse_output(preds[g["id"]])
            cls = error_class(g["label"], str(g.get("type", "")), pred)
            if cls is None:
                counts["correct"] += 1; continue
            rejected = json.dumps(pred, ensure_ascii=False) if pred else str(preds[g["id"]])[:600]
        else:
            cls, rej = synthetic_rejected(g)
            rejected = json.dumps(rej, ensure_ascii=False)
        if counts[cls] >= a.cap_per_class:
            counts[f"{cls}_capped"] += 1; continue
        chosen = json.dumps(g["output"], ensure_ascii=False)
        if chosen == rejected or g["id"] in seen:
            continue
        seen.add(g["id"]); counts[cls] += 1
        user = json.dumps(g["input"], ensure_ascii=False)
        if a.format == "text":
            pairs.append({"prompt": f"{SYSTEM}\n\n{user}", "chosen": chosen,
                          "rejected": rejected, "meta": {"id": g["id"], "error_class": cls,
                                                          "gold_label": g["label"]}})
        else:
            pairs.append({"prompt": [{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": user}],
                          "chosen": [{"role": "assistant", "content": chosen}],
                          "rejected": [{"role": "assistant", "content": rejected}],
                          "meta": {"id": g["id"], "error_class": cls, "gold_label": g["label"]}})
    Path(a.out).write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n",
                           encoding="utf-8")
    print(json.dumps({"pairs": len(pairs), "out": a.out, "gold": str(gold_path),
                      "source": "pred" if a.pred else "synthetic",
                      "counts": dict(counts)}, indent=2, ensure_ascii=False))
    if a.pred and not pairs:
        print("# 0 erreur: modèle déjà propre sur ce split, DPO inutile (ou split trop facile)")
    return 0


def guard_base(base: str) -> None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*B\b", base, re.I)
    if not m or float(m.group(1)) > 1.5:
        sys.exit(f"BASE refusée (>1.5B max): {base}")


def train(a) -> int:
    guard_base(a.base)
    pairs = load_jsonl(a.pairs)
    classes = collections.Counter(p.get("meta", {}).get("error_class", "?") for p in pairs)
    plan = {"tool": "trl_dpo", "base": a.base, "sft_adapter": a.sft_adapter,
            "pairs": len(pairs), "error_classes": dict(classes), "beta": a.beta,
            "lr": a.lr, "epochs": a.epochs, "batch": a.batch, "accum": a.accum,
            "optimizer_steps": int(len(pairs) / max(1, a.batch * a.accum) * a.epochs),
            "out_dir": a.out_dir}
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    if not a.train:
        print("# dry-run: rien lancé (ajouter --train sur GPU après SFT)")
        return 0
    if len(pairs) < 50:
        sys.exit(f"{len(pairs)} paires < 50: DPO instable, générer plus d'erreurs d'abord")
    if a.install:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                               "trl", "transformers", "peft", "accelerate", "datasets", "unsloth"])
    import inspect, torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    if not torch.cuda.is_available():
        sys.exit("GPU CUDA absent: Kaggle/Colab seulement")
    # Modèle = base 4-bit + adapter SFT (le ref = même modèle adapter désactivé,
    # géré par TRL avec un modèle PEFT: ref_model=None).
    try:
        from unsloth import FastLanguageModel
        model, tok = FastLanguageModel.from_pretrained(
            model_name=a.sft_adapter or a.base, max_seq_length=a.max_seq, load_in_4bit=True)
        if a.sft_adapter is None:
            model = FastLanguageModel.get_peft_model(
                model, r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                "gate_proj", "up_proj", "down_proj"],
                use_gradient_checkpointing="unsloth", random_state=42)
    except ImportError:
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(a.sft_adapter or a.base)
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(a.base, quantization_config=bnb,
                                                     device_map="auto", torch_dtype=torch.float16)
        model = prepare_model_for_kbit_training(model)
        if a.sft_adapter:
            model = PeftModel.from_pretrained(model, a.sft_adapter, is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(
                r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none",
                task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                       "gate_proj", "up_proj", "down_proj"]))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = Dataset.from_list([{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in pairs])
    cfg_kw = dict(output_dir=a.out_dir, beta=a.beta, learning_rate=a.lr,
                  num_train_epochs=a.epochs, per_device_train_batch_size=a.batch,
                  gradient_accumulation_steps=a.accum, logging_steps=10,
                  save_strategy="no", report_to=[], seed=42,
                  lr_scheduler_type="cosine", warmup_ratio=0.1,
                  max_prompt_length=384, max_completion_length=192)
    fields = set(inspect.signature(DPOConfig.__init__).parameters)  # dérive d'API TRL
    cfg = DPOConfig(**{k: v for k, v in cfg_kw.items() if k in fields})
    tr_kw = dict(model=model, ref_model=None, args=cfg, train_dataset=ds)
    tr_fields = set(inspect.signature(DPOTrainer.__init__).parameters)
    tr_kw["processing_class" if "processing_class" in tr_fields else "tokenizer"] = tok
    DPOTrainer(**{k: v for k, v in tr_kw.items() if k in tr_fields}).train()
    model.save_pretrained(f"{a.out_dir}/adapter"); tok.save_pretrained(f"{a.out_dir}/adapter")
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from tracking import log_run
        log_run("trl_dpo", a.variant, a.base,
                {"beta": a.beta, "lr": a.lr, "epochs": a.epochs, "sft_adapter": a.sft_adapter},
                {"pairs": len(pairs), **{f"err_{k}": v for k, v in classes.items()}},
                [a.pairs], [f"{a.out_dir}/adapter"], runs_path=a.runs)
    except Exception as e:
        print(f"[warn] tracking: {e}", file=sys.stderr)
    print("DONE", a.out_dir)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mp = sub.add_parser("make-pairs")
    mp.add_argument("--gold", required=True); mp.add_argument("--pred")
    mp.add_argument("--synthetic-from-gold", action="store_true")
    mp.add_argument("--out", default="pairs.jsonl")
    mp.add_argument("--cap-per-class", type=int, default=800)
    mp.add_argument("--format", choices=["chat", "text"], default="chat")
    mp.add_argument("--allow-benchmark", action="store_true")
    mp.set_defaults(fn=make_pairs)
    tr = sub.add_parser("train")
    tr.add_argument("--pairs", default="pairs.jsonl")
    tr.add_argument("--base", default=os.environ.get("BASE", "Qwen/Qwen2.5-1.5B-Instruct"))
    tr.add_argument("--sft-adapter", help="adapter SFT de départ (recommandé)")
    tr.add_argument("--variant", default="dpo1"); tr.add_argument("--out-dir", default="sqli-1b-dpo1")
    tr.add_argument("--beta", type=float, default=0.1)
    tr.add_argument("--lr", type=float, default=5e-6, help="DPO LoRA: 5e-6..1e-5, pas le lr SFT")
    tr.add_argument("--epochs", type=float, default=1.0)
    tr.add_argument("--batch", type=int, default=4); tr.add_argument("--accum", type=int, default=4)
    tr.add_argument("--lora-r", type=int, default=16); tr.add_argument("--max-seq", type=int, default=640)
    tr.add_argument("--dry-run", action="store_true"); tr.add_argument("--train", action="store_true")
    tr.add_argument("--install", action="store_true")
    tr.add_argument("--runs", default=os.environ.get("RUNS_JSONL", "runs.jsonl"))
    tr.set_defaults(fn=train)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
