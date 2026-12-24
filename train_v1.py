#!/usr/bin/env python3
"""SQLi-1B v1 training (Kaggle/Colab GPU). Lab/synthetic only.
Variants via env: VARIANT=v06|v07|v08, BASE, EPOCHS, LR, LORA_R, DATA_DIR, OUT_DIR
Completion-only loss: prompt tokens masked -100.
"""
import json, os, subprocess, sys, collections, hashlib, time
subprocess.check_call([sys.executable,"-m","pip","install","-q","transformers","peft","accelerate","bitsandbytes","datasets"])
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

VARIANT=os.environ.get("VARIANT","v06")
BASE=os.environ.get("BASE","Qwen/Qwen2.5-1.5B-Instruct")
DATA=os.environ.get("DATA_DIR","/kaggle/input/sqli-1b-dataset-v1")
if not os.path.exists(DATA): DATA=os.environ.get("DATA_DIR","dataset-v1")
OUT=os.environ.get("OUT_DIR",f"/kaggle/working/sqli-1b-{VARIANT}")
EPOCHS=float(os.environ.get("EPOCHS","2")); LR=float(os.environ.get("LR","7e-5")); R=int(os.environ.get("LORA_R","16"))
os.makedirs(OUT,exist_ok=True)
def load(name):
    p=os.path.join(DATA,name)
    return [json.loads(l) for l in open(p) if l.strip()]
train=load("train_sft.jsonl")
tok=AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None: tok.pad_token=tok.eos_token
def encode(row):
    msgs=row["messages"]
    prompt=tok.apply_chat_template(msgs[:-1],tokenize=False,add_generation_prompt=True)
    full=prompt+msgs[-1]["content"]+tok.eos_token
    p=tok(prompt,add_special_tokens=False)["input_ids"]; f=tok(full,add_special_tokens=False)["input_ids"][:512]
    labels=[-100]*min(len(p),len(f))+f[min(len(p),len(f)):]
    pad=512-len(f)
    return {"input_ids":f+[tok.pad_token_id]*pad,"labels":labels+[-100]*pad,"attention_mask":[1]*len(f)+[0]*pad}
ds=Dataset.from_list([encode(r) for r in train])
bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
model=AutoModelForCausalLM.from_pretrained(BASE,quantization_config=bnb,device_map="auto",torch_dtype=torch.float16)
model=prepare_model_for_kbit_training(model)
model=get_peft_model(model,LoraConfig(r=R,lora_alpha=2*R,lora_dropout=0.05,bias="none",task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
args=TrainingArguments(output_dir=f"{OUT}/out",per_device_train_batch_size=8,gradient_accumulation_steps=2,num_train_epochs=EPOCHS,learning_rate=LR,lr_scheduler_type="cosine",warmup_ratio=0.03,logging_steps=20,save_strategy="no",report_to=[],fp16=True,optim="paged_adamw_8bit",seed=42)
t0=time.time(); Trainer(model=model,args=args,train_dataset=ds).train(); train_s=time.time()-t0
model.save_pretrained(f"{OUT}/adapter"); tok.save_pretrained(f"{OUT}/adapter")
SYSTEM="Tu es SQLi-1B, micro-modele lab/autorise. Reponds uniquement au format fixe: hypothese, type, test, resultat_attendu, interpretation, prochaine_etape. Tests non destructifs, preuve minimale, arret des le signal confirme."
def predict(rows,path):
    model.eval(); preds=[]
    for i,r in enumerate(rows):
        msgs=[{"role":"system","content":SYSTEM},{"role":"user","content":json.dumps(r["input"],ensure_ascii=False)}]
        ids=tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,return_tensors="pt").to(model.device)
        with torch.no_grad(): out=model.generate(ids,max_new_tokens=140,do_sample=False,pad_token_id=tok.eos_token_id)
        preds.append({"id":r["id"],"text":tok.decode(out[0][ids.shape[1]:],skip_special_tokens=True).strip()})
        if i%50==0: print(path,i,"/",len(rows),flush=True)
    open(path,"w").write("\n".join(json.dumps(p,ensure_ascii=False) for p in preds))
    return preds
for split in ["eval","benchmark"]:
    try: predict(load(f"{split}.jsonl"),f"{OUT}/predictions_{split}.jsonl")
    except FileNotFoundError: print("missing",split)
meta={"variant":VARIANT,"base":BASE,"epochs":EPOCHS,"lr":LR,"lora_r":R,"train_rows":len(train),"train_seconds":train_s}
open(f"{OUT}/meta.json","w").write(json.dumps(meta,indent=2))
print(json.dumps(meta)); print("DONE",OUT)
