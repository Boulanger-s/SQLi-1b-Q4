# Pilote v30 généré par make_pilot_kernel.py — ne pas éditer à la main.
import os, sys
os.environ["PILOT"] = "1"
os.environ.setdefault("MAX_STEPS", "500")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # v30.1 mono-GPU
sys.argv = [sys.argv[0], "--train"]
#!/usr/bin/env python3
"""SQLi-1B v30 — entraînement innovant, lab/synthétique uniquement.

Innovations mesurables vs v28-opt2 :
1. Loss réponse seulement GARANTIE : prompt et réponse tokenisés séparément,
   troncature à couverture uniforme du PROMPT uniquement (jamais la
   réponse ; tête system + 10 tranches réparties + queue, audit
   2026-12-25 22:53), assertion tokens supervisés > 0 par exemple.
   (v28 tronquait full[:512] : avec des prompts v16 de ~4 900 caractères,
   la réponse pouvait être coupée.)
2. Logits épars supervisés : lm_head appliqué uniquement aux positions
   supervisées (~160/exemple) au lieu de batch×seq×vocab. C'est ce qui
   permet seq 1024 sur T4 14,56 Gio sans OOM logits.
3. Curriculum extraction : premier bloc = positifs extraction + négatifs
   durs, puis mélange complet ; tri par longueur dans des fenêtres de 512
   pour limiter le padding sans casser le curriculum grossier.

Sécurités héritées v28 : checkpoints 250 steps, adapter avant éval,
éval batchée 8, garde-temps, calcul mémoire explicite avant lancement.
Base <= 1.5B. Aucun lancement sans --train explicite ; --dry-run = tests
locaux sans GPU ni téléchargement.
"""
import argparse, json, os, random, re, sys, time
from collections import Counter, defaultdict

VOCAB = 151936          # Qwen2.5
T4_GIB = 14.56
MAX_LEN = 1024
BATCH, ACCUM = 4, 4     # batch effectif 16, comme v28 (8x2)
SUPERVISED_EST = 160    # tokens de réponse typiques (461 car. médians)
# Types positifs réels des datasets v16/v18 (tous extraction lab, union en tête).
# NE PAS chercher "extract" dans le type : aucun type réel ne le contient
# (bug attrapé 2026-12-25 21:53 : curriculum 100 % negatif, extraction_n=0).
EXTRACTION_TYPES = {"union", "boolean", "error", "time", "second-order"}

# ---------- calcul mémoire explicite (pur, testable) ----------
def gib(nbytes): return nbytes / 1024**3

def memory_estimate(batch=BATCH, seq=MAX_LEN, vocab=VOCAB,
                    supervised=SUPERVISED_EST, sparse=True):
    """Estimation prudente des logits + gradient, en Gio."""
    if sparse:
        pos = batch * supervised
    else:
        pos = batch * seq
    logits_fp32 = gib(pos * vocab * 4)
    logits_grad = logits_fp32            # gradient même taille
    logits_fp16 = gib(pos * vocab * 2)
    return {"positions": pos, "logits_fp32_gib": round(logits_fp32, 2),
            "logits_grad_gib": round(logits_grad, 2),
            "logits_fp16_gib": round(logits_fp16, 2),
            "logits_total_gib": round(logits_fp32 + logits_grad + logits_fp16, 2)}

def memory_report():
    rows = {
        "v28 batch8 seq512 dense (OOM si batch16)": memory_estimate(8, 512, sparse=False),
        "v28-crash batch16 seq512 dense": memory_estimate(16, 512, sparse=False),
        "v30 batch4 seq1024 sparse": memory_estimate(4, 1024, sparse=True),
        "v30 batch4 seq1024 dense (interdit)": memory_estimate(4, 1024, sparse=False),
    }
    # Reste du modèle QLoRA 1.5B : poids 4bit ~0,9 Gio, activations avec
    # gradient checkpointing ~1-2 Gio, optimiseur paged 8bit LoRA négligeable,
    # fragmentation ~1 Gio. Mesuré v28 : 10,77 Gio occupés avant logits CE.
    return rows

# ---------- encodage réponse seulement (pur sur listes de tokens) ----------
def truncate_prompt_ids(prompt_ids, budget):
    """Couverture uniforme du prompt, même règle train/éval.

    Tête intacte (system + début user, 160 tokens max), queue intacte
    (gabarit de génération, 16 tokens), et milieu découpé en 10 fenêtres
    dont on garde une tranche centrée chacune. Remplace tête 1/4 + queue
    3/4 (audit 2026-12-25 22:53, simulation caractères sur 48 000 prompts
    v16, budget 864 tokens) : la preuve principale n'était gardée qu'à
    47-66 % et aucun des 3 fragments décisifs, même partiel, dans
    4,8-13,8 % des cas ; en couverture uniforme, fragment principal au
    moins partiel 82-91 % et aucun fragment 0,8-2 %. MAX_LEN inchangé,
    donc mémoire et durée pilote inchangées."""
    n = len(prompt_ids)
    if n <= budget:
        return list(prompt_ids)
    if budget <= 0:
        return []
    head = min(160, budget // 4)
    tail = min(16, budget // 8)
    windows = 10
    mid_budget = budget - head - tail
    if mid_budget < windows:  # budget minuscule : tête + queue simples
        return list(prompt_ids[:head]) + list(prompt_ids[-(budget - head):])
    span_start, span_end = head, n - tail
    span = span_end - span_start
    base, extra = divmod(mid_budget, windows)
    out = list(prompt_ids[:head])
    for i in range(windows):
        slice_len = base + (1 if i < extra else 0)
        win_start = span_start + i * span // windows
        win_end = span_start + (i + 1) * span // windows
        start = win_start + max(0, (win_end - win_start - slice_len) // 2)
        out.extend(prompt_ids[start:start + slice_len])
    out.extend(prompt_ids[n - tail:])
    assert len(out) == budget, (len(out), budget)
    return out

def encode_ids(prompt_ids, response_ids, max_len=MAX_LEN):
    """Tronque le milieu du prompt, jamais la réponse. labels -100 sur prompt."""
    if len(response_ids) >= max_len:
        raise ValueError("réponse seule >= max_len, exemple inutilisable")
    budget = max_len - len(response_ids)
    prompt_ids = truncate_prompt_ids(prompt_ids, budget)
    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + list(response_ids)
    assert sum(1 for x in labels if x != -100) == len(response_ids) > 0
    assert len(input_ids) <= max_len
    return {"input_ids": input_ids, "labels": labels, "length": len(input_ids),
            "supervised": len(response_ids)}

# ---------- curriculum extraction (pur) ----------
def _phase_counts(total, shares, available):
    """Effectifs d'une phase selon parts cibles, bornés par le disponible."""
    raw = {k: total * shares.get(k, 0.0) for k in available}
    out = {k: min(available[k], int(v)) for k, v in raw.items()}
    while sum(out.values()) < total:
        cand = [k for k in available if out[k] < available[k]]
        if not cand:
            break
        k = max(cand, key=lambda k: raw[k] - out[k])
        out[k] += 1
    while sum(out.values()) > total:
        k = max(out, key=lambda k: out[k] - raw[k])
        out[k] -= 1
    return out

def curriculum_order(rows, seed=42, first_frac=0.2, window=512):
    """Curriculum ENTRELACÉ v30.1 (correctif effondrement pilote 2026-12-26).

    v30 concaténait prio[:20%] + incertains + prio[20%] : simulation exacte
    sur le pilote = 100 steps positif/négatif, 167 steps 100 % incertain,
    233 steps positif/négatif sans aucun incertain. Loss spikes aux steps
    120/280 = transitions de phase ; oubli catastrophique + attracteur
    positif/error à l'éval (label 33 %, FP 134/134).
    v30.1 : phase A (20 %) enrichie extraction (positif 45 % / négatif
    35 % / incertain 20 %), phase B = reste exact ; entrelacement par
    déficit déterministe, donc AUCUNE fenêtre ne contient un seul label.
    Pas de tri par longueur : il peut re-ségréguer les labels (réponses
    positif plus longues) et les prompts sont de toute façon cappés."""
    rng = random.Random(seed)
    buckets = {}
    for r in rows:
        buckets.setdefault(str(r.get("label")), []).append(r)
    for b in buckets.values():
        rng.shuffle(b)
    labels = sorted(buckets)
    avail = {k: len(buckets[k]) for k in labels}
    n_first = int(len(rows) * first_frac)
    shares_a = {"positif": 0.45, "negatif": 0.35, "incertain": 0.20}
    counts_a = _phase_counts(n_first, shares_a, avail)
    counts_b = {k: avail[k] - counts_a[k] for k in labels}
    out = []
    for counts in (counts_a, counts_b):
        total = sum(counts.values())
        picked = {k: 0 for k in labels}
        for i in range(total):
            cand = [k for k in labels if picked[k] < counts[k]]
            k = max(cand, key=lambda k: counts[k] * (i + 1) / max(total, 1)
                    - picked[k])
            out.append(buckets[k].pop())
            picked[k] += 1
    assert len(out) == len(rows)
    return out

def collapse_guard_decision(pred_labels, gold_labels, step,
                            min_step=200, max_share=0.9, min_acc=0.4):
    """Garde anti-effondrement (pure, testable). Arrêt si, à partir de
    min_step, la distribution prédite sur l'éval rapide est quasi
    mono-label ou l'accuracy label est sous min_acc. Retourne
    (stop, raisons chiffrées)."""
    n = len(gold_labels)
    if n == 0 or step < min_step:
        return False, {"step": step, "n": n, "raison": "trop tot ou vide"}
    counts = Counter(x or "illisible" for x in pred_labels)
    share = max(counts.values()) / n
    acc = sum(1 for p, g in zip(pred_labels, gold_labels) if p == g) / n
    info = {"step": step, "n": n, "distribution": dict(sorted(counts.items())),
            "part_max": round(share, 3), "label_acc": round(acc, 3)}
    stop = share >= max_share or acc < min_acc
    info["raison"] = ("effondrement detecte" if stop else "distribution saine")
    return stop, info

def steps_estimate(n_rows, batch=BATCH, accum=ACCUM, epochs=1):
    return int(n_rows * epochs / (batch * accum))

def training_args_kwargs(total_steps, signature_params, out_dir,
                         max_steps=0):
    """Kwargs TrainingArguments filtrés par signature (pur, testable).

    Le transformers Kaggle (log v28-opt 2026-12-25) n'accepte plus
    warmup_ratio : sans ce garde-fou, TrainingArguments(warmup_ratio=…)
    lève TypeError après le chargement du modèle, avant le step 1
    (même crash que le kernel v07). Conversion en warmup_steps = 3 %
    des steps réels du run (pilote 500 -> 15, complet 3000 -> 90).
    Tout kwarg absent de la signature est retiré et retourné dans
    `dropped` pour journalisation bruyante côté train()."""
    kw = dict(output_dir=f"{out_dir}/out", per_device_train_batch_size=BATCH,
              gradient_accumulation_steps=ACCUM, num_train_epochs=1,
              max_steps=max_steps if max_steps > 0 else -1,
              learning_rate=2e-5, lr_scheduler_type="cosine",
              warmup_ratio=0.03, logging_steps=20, save_strategy="steps",
              save_steps=250, save_total_limit=2, report_to=[], fp16=True,
              optim="paged_adamw_8bit", seed=42, dataloader_num_workers=2,
              remove_unused_columns=False, gradient_checkpointing=True,
              # Curriculum = ordre du dataset. Verrou officiel en plus de
              # l'override _get_train_sampler (audit 2026-12-26 01:53,
              # source transformers 5.27.1 : train_sampling_strategy
              # existe, defaut "random" ; si un futur Trainer cesse
              # d'appeler l'override prive, le curriculum ne doit pas
              # etre melange en silence). Absent des vieilles signatures :
              # filtre + journalise dans dropped, l'override couvre.
              train_sampling_strategy="sequential")
    sig = set(signature_params)
    if "warmup_ratio" not in sig and "warmup_steps" in sig:
        kw.pop("warmup_ratio")
        kw["warmup_steps"] = max(1, int(0.03 * total_steps))
    dropped = sorted(k for k in kw if k not in sig)
    return {k: v for k, v in kw.items() if k in sig}, dropped

def ce_normalization(num_items_in_batch, supervised_count):
    """(reduction, denominateur) pour la CE eparse (pur, testable).

    Le Trainer Kaggle passe num_items_in_batch a compute_loss (log
    v28-opt : training_step -> compute_loss(model, inputs,
    num_items_in_batch=...)) et attend une loss deja normalisee sur
    tout le batch effectif (accumulation incluse), sans division
    ulterieure. Une moyenne par micro-batch ignoree telle quelle
    donne un gradient xACCUM (4x) et un clipping max_grad_norm
    fausse vs v28 (accum=1). Sans num_items (ancien Trainer, qui
    divise par accum lui-meme) : moyenne simple."""
    if num_items_in_batch:
        return "sum", float(num_items_in_batch)
    return "mean", float(max(1, supervised_count))

# ---------- mode pilote (pur, testable) ----------
PILOT_MAX_STEPS = 500
PILOT_EVAL_LIMIT = 200
EVAL_SECTIONS = ("Verdict", "Type", "Lecture", "Test en paire",
                 "Resultat attendu", "Interpretation", "Extraction lab",
                 "Preuve lab", "Prochaine etape")

def run_config(env=None):
    """MAX_STEPS: défaut 0=illimité. PILOT=1: plafond dur 500 steps et
    éval interne réduite à 200 cas stratifiés. Sans PILOT, comportement
    run complet inchangé (éval + benchmark complets)."""
    env = os.environ if env is None else env
    raw_pilot = str(env.get("PILOT", "0")).strip().lower()
    if raw_pilot not in ("0", "1", "true", "false", "yes", "no", ""):
        raise ValueError(f"PILOT invalide: {raw_pilot!r} (attendu 0 ou 1)")
    pilot = raw_pilot in ("1", "true", "yes")
    try:
        max_steps = int(str(env.get("MAX_STEPS", "0")).strip() or 0)
    except ValueError:
        raise ValueError("MAX_STEPS doit être un entier >= 0") from None
    if max_steps < 0:
        raise ValueError("MAX_STEPS doit être >= 0 (0=illimité)")
    if pilot:
        max_steps = PILOT_MAX_STEPS if max_steps == 0 else min(max_steps, PILOT_MAX_STEPS)
    return {"pilot": pilot, "max_steps": max_steps,
            "eval_limit": PILOT_EVAL_LIMIT if pilot else 0,
            "eval_splits": ["eval"] if pilot else ["eval", "benchmark"],
            "adapter_name": "adapter-pilot" if pilot else "adapter"}

def select_stratified_subset(rows, limit):
    """Alias générique (éval ou train plafonné), voir select_eval_subset."""
    return select_eval_subset(rows, limit)

def _allocate(total, counts):
    """Répartition proportionnelle déterministe (plus grands restes)."""
    n = sum(counts.values())
    if total >= n:
        return dict(counts)
    raw = {k: total * c / n for k, c in counts.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(counts, key=lambda k: (-(raw[k] - out[k]), str(k))):
        if sum(out.values()) >= total:
            break
        if out[k] < counts[k]:
            out[k] += 1
    return out

def select_eval_subset(rows, limit):
    """Sous-échantillon déterministe stratifié label D'ABORD, puis type
    proportionnel dans le label, sélection étalée dans chaque bucket.
    (Avant 2026-12-25 : round-robin par bucket label/type = 5 buckets
    positifs sur 7, éval pilote 200 = 141 positifs / 29 négatifs /
    30 incertains.) limit<=0 ou >=len = tout."""
    if limit <= 0 or limit >= len(rows):
        return list(rows)
    by_label = defaultdict(list)
    for r in sorted(rows, key=lambda x: str(x.get("id", ""))):
        by_label[str(r.get("label"))].append(r)
    label_alloc = _allocate(limit, {k: len(v) for k, v in by_label.items()})
    out = []
    for label in sorted(by_label):
        by_type = defaultdict(list)
        for r in by_label[label]:
            by_type[str(r.get("type"))].append(r)
        type_alloc = _allocate(label_alloc[label],
                               {k: len(v) for k, v in by_type.items()})
        for typ in sorted(by_type):
            bucket, k = by_type[typ], type_alloc[typ]
            if k:
                out.extend(bucket[int(i * len(bucket) / k)] for i in range(k))
    return out

def parse_prediction(text):
    text = text or ""
    verdict = re.search(r"^Verdict\s*:\s*(positif|negatif|incertain)\s*$",
                        text, re.M | re.I)
    typ = re.search(r"^Type\s*:\s*(\S+)\s*$", text, re.M | re.I)
    sections = sum(1 for s in EVAL_SECTIONS
                   if re.search(rf"^{re.escape(s)}\s*:", text, re.M | re.I))
    return {"label": verdict.group(1).lower() if verdict else None,
            "type": typ.group(1).lower() if typ else None,
            "sections": sections,
            "format_ok": bool(verdict and typ and sections == len(EVAL_SECTIONS))}

def score_predictions(gold, preds):
    """Score interne comparable pilote/run: label, type, extraction, FP."""
    by_id = {p.get("id"): p.get("text", "") for p in preds}
    n = len(gold); parsed = label_ok = type_ok = type_n = 0
    extract_ok = extract_n = fp = fp_base = refuge = format_ok = 0
    confusion = Counter()
    for g in gold:
        p = parse_prediction(by_id.get(g.get("id"), ""))
        true_label, true_type = g.get("label"), str(g.get("type", "")).lower()
        parsed += p["label"] is not None
        format_ok += p["format_ok"]
        label_ok += p["label"] == true_label
        confusion[f"{true_label}->{p['label'] or 'illisible'}"] += 1
        if true_label != "positif":
            fp_base += 1
            fp += p["label"] == "positif"
        if true_label in ("positif", "negatif") and p["label"] == "incertain":
            refuge += 1
        if true_label == "positif":
            type_n += 1; type_ok += p["type"] == true_type
            if true_type in EXTRACTION_TYPES:
                extract_n += 1; extract_ok += p["type"] == true_type
    rate = lambda x, d: round(x / d, 4) if d else None
    return {"n": n, "parse_rate": rate(parsed, n),
            "format_rate": rate(format_ok, n), "label_acc": rate(label_ok, n),
            "type_acc_positifs": rate(type_ok, type_n),
            "type_acc_extraction": rate(extract_ok, extract_n),
            "extraction_n": extract_n, "fp": fp, "fp_base": fp_base,
            "fp_rate": rate(fp, fp_base), "refuge_incertain": refuge,
            "confusion": dict(sorted(confusion.items()))}

# ---------- entraînement (GPU, seulement avec --train) ----------
def train():  # pragma: no cover - exécuté sur Kaggle uniquement
    # v30.1 mono-GPU : Kaggle T4x2 + device_map="auto" étalait le modèle
    # sur cuda:0/cuda:1, sparse en fallback dense 2000/2000 micro-batchs
    # (indices cuda:1) et 31,91 s/step. Épingler UN GPU avant torch.
    _vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    os.environ["CUDA_VISIBLE_DEVICES"] = _vis or "0"
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "transformers", "peft", "accelerate",
                           "bitsandbytes", "datasets"])
    import torch
    import torch.nn.functional as F
    from datasets import Dataset
    from transformers import (AutoTokenizer, AutoModelForCausalLM,
                              BitsAndBytesConfig, TrainingArguments, Trainer,
                              TrainerCallback)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    BASE = os.environ.get("BASE", "Qwen/Qwen2.5-1.5B-Instruct")
    assert "3B" not in BASE and "7B" not in BASE, "base >1.5B interdite"
    DATA = os.environ.get("DATA_DIR", "/kaggle/input/sqli-1b-dataset-v16/dataset-v16")
    if not os.path.exists(os.path.join(DATA, "train_sft_frtext.jsonl")):
        for cand in ["/kaggle/input/sqli-1b-dataset-v16", "dataset-v16", "/kaggle/input"]:
            for root, _d, files in os.walk(cand):
                if "train_sft_frtext.jsonl" in files:
                    DATA = root; break
    # Versions reelles journalisees (pip install non epingle ci-dessus :
    # sans ca, un crash Kaggle est irreproductible, audit 2026-12-26 01:53).
    import transformers, peft
    VERSIONS = {"transformers": transformers.__version__,
                "peft": peft.__version__, "torch": torch.__version__}
    print("versions:", json.dumps(VERSIONS), flush=True)
    CFG = run_config()
    OUT = os.environ.get(
        "OUT_DIR",
        "/kaggle/working/sqli-1b-v30-pilot" if CFG["pilot"]
        else "/kaggle/working/sqli-1b-v30")
    MAX_HOURS = float(os.environ.get("MAX_HOURS", "7.5"))
    EVAL_BATCH = int(os.environ.get("EVAL_BATCH", "8"))
    os.makedirs(OUT, exist_ok=True)
    T0 = time.time()
    print("config run:", json.dumps(CFG), flush=True)
    print("mémoire estimée:", json.dumps(memory_report(), indent=1), flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        print("GPU visibles:", torch.cuda.device_count(),
              torch.cuda.get_device_name(0), flush=True)
        assert torch.cuda.device_count() == 1, "v30.1 exige un seul GPU"

    def load(name):
        return [json.loads(l) for l in open(os.path.join(DATA, name)) if l.strip()]

    rows = load("train_sft_frtext.jsonl")
    # Run plafonne : sous-ensemble stratifie AVANT tokenisation. Avant
    # (audit 2026-12-26 00:53) le pilote tokenisait les 48000 prompts
    # (~4900 car.) pour en garder 8000 : 5/6 du temps de preparation
    # jete, dans la session Kaggle limitee. Meme stratification
    # label/type, memes effectifs ; composition deterministe par id.
    if CFG["max_steps"] > 0:
        cap = CFG["max_steps"] * BATCH * ACCUM
        if cap < len(rows):
            rows = select_stratified_subset(rows, cap)
            print(f"run plafonne: {len(rows)} exemples stratifies "
                  f"selectionnes avant tokenisation pour "
                  f"{CFG['max_steps']} steps", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    encoded, dropped = [], 0
    for r in rows:
        msgs = r["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False,
                                         add_generation_prompt=True)
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        resp = tok(msgs[-1]["content"] + tok.eos_token,
                   add_special_tokens=False)["input_ids"]
        try:
            e = encode_ids(p, resp)
        except ValueError:
            dropped += 1; continue
        e.update({"label": r.get("label"), "type": r.get("type")})
        encoded.append(e)
    sup = sorted(e["supervised"] for e in encoded)
    lens = sorted(e["length"] for e in encoded)
    print(f"train {len(encoded)} dropped {dropped} len médiane {lens[len(lens)//2]} "
          f"max {lens[-1]} supervisés médiane {sup[len(sup)//2]} min {sup[0]}",
          flush=True)
    assert sup[0] > 0, "un exemple sans token supervisé a survécu"
    ordered = curriculum_order(encoded)
    ds = Dataset.from_list([{k: e[k] for k in ("input_ids", "labels", "length")}
                            for e in ordered])

    def collate(features):
        maxlen = max(len(f["input_ids"]) for f in features)
        pad = tok.pad_token_id
        ii, ll, aa = [], [], []
        for f in features:
            d = maxlen - len(f["input_ids"])
            ii.append(f["input_ids"] + [pad] * d)
            ll.append(f["labels"] + [-100] * d)
            aa.append([1] * len(f["input_ids"]) + [0] * d)
        return {"input_ids": torch.tensor(ii), "labels": torch.tensor(ll),
                "attention_mask": torch.tensor(aa)}

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, device_map={"": 0},  # v30.1 mono-GPU épinglé
        torch_dtype=torch.float16)
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))

    class SparseTrainer(Trainer):
        """Logits épars : lm_head seulement sur positions supervisées.
        Repli dense si la structure du modèle ne s'y prête pas.

        NE PAS definir loss_is_scaled_for_ga (audit 2026-12-26 01:53,
        source transformers 5.27.1 lu en entier) : les deux branches de
        ce_normalization sont auto-coherentes avec l'heuristique par
        defaut de training_step. num_items fourni (seulement si
        model_accepts_loss_kwargs, vrai pour Qwen2 **kwargs) -> loss
        sum/num_items et pas de division par accum. num_items absent
        -> moyenne micro-batch et training_step divise par accum.
        Forcer True casserait la 2e branche (gradient xACCUM)."""
        def compute_loss(self, model, inputs, return_outputs=False,
                         num_items_in_batch=None, **kw):
            labels = inputs.pop("labels")
            try:
                base = model.base_model.model  # PeftModel -> LoraModel -> Qwen2
                hidden = base.model(input_ids=inputs["input_ids"],
                                    attention_mask=inputs["attention_mask"]
                                    ).last_hidden_state
                shift_labels = labels[:, 1:].to(hidden.device)
                mask = shift_labels != -100
                sel_hidden = hidden[:, :-1][mask]          # (pos, hidden)
                logits = base.lm_head(sel_hidden).float()  # (pos, vocab)
                reduction, denom = ce_normalization(
                    num_items_in_batch, int(mask.sum()))
                loss = F.cross_entropy(
                    logits, shift_labels[mask].to(logits.device),
                                       reduction=reduction) / (
                    denom if reduction == "sum" else 1.0)
            except Exception as exc:  # repli honnête, journalisé
                self.sparse_fallbacks = getattr(self, "sparse_fallbacks", 0) + 1
                if self.sparse_fallbacks == 1:
                    print("sparse fallback dense:", repr(exc), flush=True)
                if self.sparse_fallbacks > int(os.environ.get(
                        "SPARSE_FALLBACK_MAX", "20")):
                    raise RuntimeError(
                        "sparse en fallback persistant (>20 micro-batchs) : "
                        "arrêt pour ne pas brûler le quota en dense lent, "
                        f"cause: {exc!r}")
                extra = ({"num_items_in_batch": num_items_in_batch}
                         if num_items_in_batch else {})
                out = model(**inputs, labels=labels, **extra)
                loss = out.loss
            return (loss, None) if return_outputs else loss

        def _get_train_sampler(self, *a, **kw):
            from torch.utils.data import SequentialSampler
            return SequentialSampler(self.train_dataset)  # curriculum respecté

    class TimeGuard(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if (time.time() - T0) / 3600 > MAX_HOURS:
                print(f"MAX_HOURS={MAX_HOURS} step {state.global_step}, arrêt propre",
                      flush=True)
                control.should_save = True
                control.should_training_stop = True
            return control

    # Garde-fou signature (audit 2026-12-25 23:53) : le transformers
    # Kaggle rejette warmup_ratio (log v28-opt), crash TypeError avant
    # le step 1 comme v07. warmup_steps = 3 % des steps réels du run.
    import inspect
    total_steps = (CFG["max_steps"] if CFG["max_steps"] > 0
                   else steps_estimate(len(encoded)))
    ta_kw, ta_dropped = training_args_kwargs(
        total_steps, inspect.signature(TrainingArguments.__init__).parameters,
        OUT, max_steps=CFG["max_steps"])
    print("TrainingArguments kwargs:", sorted(ta_kw),
          "retirés (absents signature):", ta_dropped, flush=True)
    if "gradient_checkpointing" in ta_dropped:
        print("ATTENTION: gradient_checkpointing retiré, risque OOM",
              flush=True)
    # Garde anti-effondrement v30.1 : éval rapide greedy 30 cas internes
    # stratifiés (10/label) tous les GUARD_EVERY steps, génération courte
    # (8 tokens, juste le Verdict). Arrêt + sauvegarde si mono-label.
    guard_history = []
    GUARD_EVERY = int(os.environ.get("GUARD_EVERY", "100"))
    try:
        _guard_gold = select_eval_subset(load("eval.jsonl"), 30)
    except Exception as exc:
        _guard_gold = []
        print("garde anti-effondrement désactivée (eval illisible):",
              repr(exc), flush=True)
    _SYSTEM_GUARD = rows[0]["messages"][0]["content"]

    class CollapseGuard(TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kw):
            if (not _guard_gold or GUARD_EVERY <= 0
                    or state.global_step % GUARD_EVERY != 0):
                return control
            mdl = model if model is not None else trainer.model
            mdl.eval(); tok.padding_side = "left"
            prev_cache = mdl.config.use_cache
            mdl.config.use_cache = True
            preds = []
            try:
                for r in _guard_gold:
                    prompt = tok.apply_chat_template(
                        [{"role": "system", "content": _SYSTEM_GUARD},
                         {"role": "user", "content": json.dumps(
                             r["input"], ensure_ascii=False)}],
                        tokenize=False, add_generation_prompt=True)
                    ids = truncate_prompt_ids(
                        tok(prompt, add_special_tokens=False)["input_ids"],
                        MAX_LEN - SUPERVISED_EST)
                    enc = {"input_ids": torch.tensor([ids]),
                           "attention_mask": torch.ones(1, len(ids),
                                                        dtype=torch.long)}
                    enc = {k: v.to(mdl.device) for k, v in enc.items()}
                    with torch.no_grad():
                        out = mdl.generate(**enc, max_new_tokens=8,
                                           do_sample=False,
                                           pad_token_id=tok.pad_token_id)
                    text = tok.decode(out[0][len(ids):],
                                      skip_special_tokens=True)
                    preds.append(parse_prediction(
                        text if text.startswith("Verdict")
                        else "Verdict : " + text.split(":")[-1].strip()
                        if ":" in text else text)["label"]
                        or parse_prediction(text)["label"])
            finally:
                mdl.config.use_cache = prev_cache
                tok.padding_side = "right"
                mdl.train()
            stop, info = collapse_guard_decision(
                preds, [r["label"] for r in _guard_gold],
                int(state.global_step))
            guard_history.append(info)
            print("garde anti-effondrement:", json.dumps(info), flush=True)
            if stop:
                print("ARRÊT garde anti-effondrement au step",
                      state.global_step, flush=True)
                control.should_save = True
                control.should_training_stop = True
            return control

    args = TrainingArguments(**ta_kw)
    trainer = SparseTrainer(model=model, args=args, train_dataset=ds,
                            data_collator=collate, callbacks=[TimeGuard(), CollapseGuard()])
    t0 = time.time()
    trainer.train()
    train_s = time.time() - t0
    global_step = int(trainer.state.global_step)
    losses = [float(h["loss"]) for h in trainer.state.log_history
              if "loss" in h]
    peak_gib = (round(gib(torch.cuda.max_memory_allocated()), 2)
                if torch.cuda.is_available() else None)
    peak_reserved_gib = (round(gib(torch.cuda.max_memory_reserved()), 2)
                         if torch.cuda.is_available() else None)

    adapter_dir = f"{OUT}/{CFG['adapter_name']}"
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    print(f"adapter sauvegardé avant éval: {adapter_dir}", flush=True)
    # meta_partial AVANT l'éval (audit 2026-12-25 23:53) : meta.json
    # n'est écrit qu'après l'éval ; si la session 12 h meurt pendant
    # l'éval, s/step, mémoire pic et loss (critères de décision du
    # pilote) seraient perdus alors que l'adapter existe.
    partial = {"variant": "v30.1-pilot" if CFG["pilot"] else "v30.1",
               "pilot": CFG["pilot"], "max_steps": CFG["max_steps"],
               "global_step": global_step, "base": BASE,
               "train_rows": len(encoded), "dropped": dropped,
               "train_seconds": round(train_s, 1),
               "seconds_per_step": (round(train_s / global_step, 2)
                                    if global_step else None),
               "estimated_full_3000_steps_hours": (
                   round(train_s / global_step * 3000 / 3600, 2)
                   if global_step else None),
               "peak_memory_allocated_gib": peak_gib,
               "peak_memory_reserved_gib": peak_reserved_gib,
               "sparse_fallbacks": int(getattr(trainer, "sparse_fallbacks", 0)),
               "loss_first": losses[0] if losses else None,
               "loss_last": losses[-1] if losses else None,
               "loss_history": losses, "adapter_dir": adapter_dir,
               "versions": VERSIONS, "eval_done": False}
    open(f"{OUT}/meta_partial.json", "w").write(json.dumps(partial, indent=2))
    print("meta_partial.json écrit avant éval", flush=True)

    # Même system prompt qu'à l'entraînement (lu dans les données), pas une
    # variante sans accents : sinon éval hors distribution d'entraînement.
    SYSTEM = rows[0]["messages"][0]["content"]
    # Génération éval : réactiver le cache KV. Le gradient checkpointing
    # d'entraînement force use_cache=False ; sans ce correctif, generate()
    # recalcule toute la séquence à chaque token (risque hérité de v28,
    # audit 2026-12-25 22:53). Adapter déjà sauvegardé, aucun effet train.
    try:
        model.gradient_checkpointing_disable()
    except Exception as exc:
        print("gradient_checkpointing_disable:", repr(exc), flush=True)
    model.config.use_cache = True
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = True
    print("éval: cache KV réactivé, gradient checkpointing désactivé",
          flush=True)
    def predict(rows_, path):
        model.eval(); preds = []; tok.padding_side = "left"
        for i in range(0, len(rows_), EVAL_BATCH):
            batch = rows_[i:i + EVAL_BATCH]
            prompts = [tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": json.dumps(r["input"], ensure_ascii=False)}],
                tokenize=False, add_generation_prompt=True) for r in batch]
            # Même troncature milieu qu'au train (budget prompt 1024-160) :
            # sans elle l'éval voit des prompts ~2x plus longs que le train.
            budget = MAX_LEN - SUPERVISED_EST
            seqs = [truncate_prompt_ids(
                        tok(p, add_special_tokens=False)["input_ids"], budget)
                    for p in prompts]
            width = max(len(x) for x in seqs)
            pad = tok.pad_token_id
            enc = {
                "input_ids": torch.tensor(
                    [[pad] * (width - len(x)) + x for x in seqs]),
                "attention_mask": torch.tensor(
                    [[0] * (width - len(x)) + [1] * len(x) for x in seqs]),
            }
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=320, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            for j, r in enumerate(batch):
                preds.append({"id": r["id"], "text": tok.decode(
                    out[j][enc["input_ids"].shape[1]:],
                    skip_special_tokens=True).strip()})
            open(path, "w").write("\n".join(json.dumps(p, ensure_ascii=False)
                                            for p in preds))
            print(path, min(i + EVAL_BATCH, len(rows_)), "/", len(rows_), flush=True)
        return preds

    eval_scores = {}
    for split in CFG["eval_splits"]:
        try:
            gold = load(f"{split}.jsonl")
            if CFG["pilot"]:
                gold = select_eval_subset(gold, CFG["eval_limit"])
            suffix = "_pilot" if CFG["pilot"] else ""
            preds = predict(gold, f"{OUT}/predictions_{split}{suffix}.jsonl")
            eval_scores[split] = score_predictions(gold, preds)
            print(f"scores {split}:", json.dumps(eval_scores[split]), flush=True)
        except FileNotFoundError:
            print("missing", split)
    meta = {"variant": "v30.1-pilot" if CFG["pilot"] else "v30.1",
            "pilot": CFG["pilot"], "max_steps": CFG["max_steps"],
            "global_step": global_step, "base": BASE,
            "train_rows": len(encoded), "dropped": dropped,
            "train_seconds": round(train_s, 1),
            "seconds_per_step": (round(train_s / global_step, 2)
                                 if global_step else None),
            "estimated_full_3000_steps_hours": (
                round(train_s / global_step * 3000 / 3600, 2)
                if global_step else None),
            "peak_memory_allocated_gib": peak_gib,
            "peak_memory_reserved_gib": peak_reserved_gib,
            "sparse_fallbacks": int(getattr(trainer, "sparse_fallbacks", 0)),
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "loss_mean_last_5": (round(sum(losses[-5:]) / len(losses[-5:]), 4)
                                 if losses else None),
            "loss_history": losses,
            "eval_limit": CFG["eval_limit"], "eval_scores": eval_scores,
            "adapter_dir": adapter_dir, "versions": VERSIONS,
            "max_len": MAX_LEN,
            "batch": BATCH, "accum": ACCUM, "save_steps": 250,
            "guard_history": guard_history,
            "innovations": ["response-only-guaranteed", "sparse-logits",
                            "curriculum-entrelace", "mono-gpu",
                            "garde-anti-effondrement"]}
    meta_name = "meta_pilot.json" if CFG["pilot"] else "meta.json"
    open(f"{OUT}/{meta_name}", "w").write(json.dumps(meta, indent=2))
    print(json.dumps(meta)); print("DONE", OUT)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="lance l'entraînement GPU")
    ap.add_argument("--dry-run", action="store_true", help="estimations seulement")
    a = ap.parse_args()
    if a.train:
        train()
    else:
        cfg = run_config()
        print("config run:", json.dumps(cfg))
        print(json.dumps(memory_report(), indent=1))
        print("steps 48000 exemples:", steps_estimate(48000))
        if cfg["pilot"]:
            print(f"pilote: {cfg['max_steps']} steps, éval interne "
                  f"{cfg['eval_limit']} cas stratifiés, adapter-pilot + "
                  "meta_pilot.json")
        print("dry-run OK, aucun GPU touché")
