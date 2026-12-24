#!/usr/bin/env python3
"""SQLi-1B SFT variante Unsloth — single-GPU (Kaggle T4 / Colab), base ≤1.5B.

Variante de train_v1.py (même dataset-v2, même loss completion-only, mêmes
prédictions eval/benchmark) : Unsloth FastLanguageModel 4-bit + LoRA +
gradient checkpointing "unsloth" = plus rapide / moins de VRAM que
transformers+bitsandbytes, donc batch plus grand sur T4 16 Go.
On garde un Trainer transformers avec masque -100 fait main (pas de
SFTTrainer/TRL) : zéro dérive d'API TRL, comportement identique à v06-v09,
comparaison propre. TRL n'entre qu'au DPO (trl_dpo.py).

Usage:
  python3 train_unsloth.py --dry-run            # aucun GPU/pip, valide tout
  python3 train_unsloth.py --train [--install]  # entraînement réel (GPU)
  BASE/EPOCHS/LR/LORA_R/DATA_DIR/OUT_DIR/VARIANT en env ou en flags.

Lab/synthétique uniquement, tests non destructifs, preuve minimale.
"""
from __future__ import annotations
import argparse, collections, json, math, os, re, subprocess, sys, time
from pathlib import Path

SYSTEM = ("Tu es SQLi-1B, micro-modele lab/autorise. Reponds uniquement au format "
          "fixe JSON a 6 cles: hypothese, type, test, resultat_attendu, "
          "interpretation, prochaine_etape. Tests non destructifs en paires, "
          "preuve minimale, arret des le signal confirme.")
CANDIDATE_DATA = ["/kaggle/input/sqli-1b-dataset-v2", "dataset-v2", "../dataset-v2",
                  "/kaggle/input/sqli-1b-dataset-v1", "dataset-v1", "../dataset-v1"]


def guard_base(base: str) -> None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*B\b", base, re.I)
    if not m or float(m.group(1)) > 1.5:
        sys.exit(f"BASE refusée (>1.5B max ou taille illisible): {base}")


def find_data(explicit: str | None) -> Path:
    for c in [explicit] if explicit else CANDIDATE_DATA:
        if c and (Path(c) / "train_sft.jsonl").exists():
            return Path(c)
    sys.exit(f"train_sft.jsonl introuvable (cherché: {explicit or CANDIDATE_DATA})")


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def plan(a) -> dict:
    guard_base(a.base)
    data = find_data(a.data_dir)
    rows = load_jsonl(data / "train_sft.jsonl")
    labels, bad, char_lens = collections.Counter(), 0, []
    for r in rows:
        msgs = r.get("messages", [])
        if len(msgs) != 3 or msgs[-1].get("role") != "assistant":
            bad += 1; continue
        char_lens.append(sum(len(m.get("content", "")) for m in msgs))
        try:
            labels[json.loads(msgs[-1]["content"])["hypothese"].split(":")[0].strip()] += 1
        except Exception:
            bad += 1
    eff_batch = a.batch * a.accum
    steps = math.ceil(len(rows) / eff_batch) * a.epochs
    return {"tool": "train_unsloth", "variant": a.variant, "base": a.base,
            "data_dir": str(data), "train_rows": len(rows), "bad_rows": bad,
            "labels": dict(labels), "epochs": a.epochs, "lr": a.lr, "lora_r": a.lora_r,
            "batch": a.batch, "accum": a.accum, "eff_batch": eff_batch,
            "max_seq": a.max_seq, "optimizer_steps": int(steps),
            "approx_tokens_max_chars": max(char_lens or [0]),
            "out_dir": a.out_dir, "predict": a.predict, "save_gguf": a.save_gguf,
            "note": "dry-run: aucun GPU/pip/réseau"}


def train(a) -> int:
    p = plan(a)
    if p["bad_rows"]:
        sys.exit(f"{p['bad_rows']} lignes SFT invalides, abandon")
    if a.install:  # explicite seulement : jamais de pip surprise
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                               "unsloth", "transformers", "peft", "accelerate", "datasets"])
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments
    from unsloth import FastLanguageModel
    if not torch.cuda.is_available():
        sys.exit("GPU CUDA absent: lancer sur Kaggle/Colab, ou --dry-run ici")
    model, tok = FastLanguageModel.from_pretrained(
        model_name=a.base, max_seq_length=a.max_seq, load_in_4bit=True, dtype=None)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = FastLanguageModel.get_peft_model(
        model, r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=42)
    data = Path(p["data_dir"]); rows = load_jsonl(data / "train_sft.jsonl")

    def encode(row):  # completion-only, identique à train_v1.py
        msgs = row["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = prompt + msgs[-1]["content"] + tok.eos_token
        pi = tok(prompt, add_special_tokens=False)["input_ids"]
        fi = tok(full, add_special_tokens=False)["input_ids"][:a.max_seq]
        k = min(len(pi), len(fi)); pad = a.max_seq - len(fi)
        return {"input_ids": fi + [tok.pad_token_id] * pad,
                "labels": [-100] * k + fi[k:] + [-100] * pad,
                "attention_mask": [1] * len(fi) + [0] * pad}

    ds = Dataset.from_list([encode(r) for r in rows])
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out / "out"), per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.accum, num_train_epochs=a.epochs,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        logging_steps=20, save_strategy="no", report_to=[], seed=42,
        optim="adamw_8bit", bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported())
    t0 = time.time()
    Trainer(model=model, args=args, train_dataset=ds).train()
    train_s = time.time() - t0
    model.save_pretrained(str(out / "adapter")); tok.save_pretrained(str(out / "adapter"))
    if a.save_gguf:  # fusion + GGUF via Unsloth (quant_compare.py prend le relais)
        try:
            model.save_pretrained_gguf(str(out / "gguf"), tok, quantization_method=a.save_gguf)
        except Exception as e:
            print(f"[warn] save_pretrained_gguf échoué ({e}); fusionner puis llama.cpp", file=sys.stderr)
    if a.predict:
        FastLanguageModel.for_inference(model)
        for split in ("eval", "benchmark"):
            f = data / f"{split}.jsonl"
            if not f.exists():
                print("missing", split); continue
            preds = []
            for i, r in enumerate(load_jsonl(f)):
                msgs = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": json.dumps(r["input"], ensure_ascii=False)}]
                ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                              return_tensors="pt").to(model.device)
                with torch.no_grad():
                    gen = model.generate(ids, max_new_tokens=140, do_sample=False,
                                         pad_token_id=tok.eos_token_id)
                preds.append({"id": r["id"], "text": tok.decode(
                    gen[0][ids.shape[1]:], skip_special_tokens=True).strip()})
                if i % 100 == 0:
                    print(split, i, flush=True)
            (out / f"predictions_{split}.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in preds), encoding="utf-8")
    meta = {**p, "train_seconds": round(train_s, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from tracking import log_run
        log_run("train_unsloth", a.variant, a.base,
                {k: p[k] for k in ("epochs", "lr", "lora_r", "batch", "accum", "max_seq")},
                {"train_rows": p["train_rows"], "train_seconds": meta["train_seconds"]},
                [str(data / "train_sft.jsonl")], [str(out / "adapter")], runs_path=a.runs)
    except Exception as e:
        print(f"[warn] tracking: {e}", file=sys.stderr)
    print(json.dumps(meta)); print("DONE", out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--train", action="store_true")
    ap.add_argument("--install", action="store_true", help="pip install unsloth... (GPU seulement)")
    ap.add_argument("--base", default=os.environ.get("BASE", "Qwen/Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--variant", default=os.environ.get("VARIANT", "v07u"))
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "sqli-1b-v07u"))
    ap.add_argument("--epochs", type=float, default=float(os.environ.get("EPOCHS", 2)))
    ap.add_argument("--lr", type=float, default=float(os.environ.get("LR", 7e-5)))
    ap.add_argument("--lora-r", type=int, default=int(os.environ.get("LORA_R", 16)))
    ap.add_argument("--batch", type=int, default=16, help="Unsloth tient 16 sur T4 à seq 512")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--predict", action="store_true", help="prédictions eval+benchmark après train")
    ap.add_argument("--save-gguf", choices=["q4_k_m", "q5_k_m", "q6_k", "q8_0", "f16"])
    ap.add_argument("--runs", default=os.environ.get("RUNS_JSONL", "runs.jsonl"))
    a = ap.parse_args()
    if a.train:
        return train(a)
    print(json.dumps(plan(a), indent=2, ensure_ascii=False))
    if not a.dry_run:
        print("# rien lancé: ajouter --train sur GPU (ou --dry-run pour valider)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
