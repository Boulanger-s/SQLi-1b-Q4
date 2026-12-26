# Quantification GGUF Q5/Q6 + imatrix — SQLi-1B (volet D, 2026-12-25)

Préparé et testé en CPU local en attendant le pilote v30. **Rien n'a été
quantifié ici** : aucun binaire llama.cpp local, ni torch/peft/transformers
(vérifié). Aucun téléchargement, rien poussé.

## Verdict tailles (calibré au octet près sur le Q4 réel)

Base Qwen2.5-1.5B fusionnée : **1 543 714 304 params**, embeddings **liés**
(`token_embd.weight` 233 373 696 params sert aussi de tête de sortie, pas
d'`output.weight`), en-tête+tokenizer 5 957 152 octets. L'estimateur
retombe exactement sur le Q4_K_M réel : 986 054 688 octets, écart 0.
Limite spec : **≤ 1 200 000 000 octets** (1,2 Go décimal).

| Candidat | Taille estimée | ≤1,2 Go | Verdict |
|---|---:|---|---|
| Q4_K_M + imatrix | 0,986 Go | ✅ marge 214 Mo | repli vitesse |
| **Q5_K_M + imatrix** | **1,125 Go** | ✅ marge 75 Mo | **candidat principal** |
| Q6_K plein + imatrix | 1,273 Go | ❌ +73 Mo | écarté |
| Q6_K, embeddings Q5_K | 1,242 Go | ❌ +42 Mo | écarté |
| Q6_K, embeddings Q4_K | 1,213 Go | ❌ +13 Mo | écarté, de peu |
| Q6 mixte : emb Q4_K + attn_v/ffn_down Q5_K, reste Q6_K | 1,160 Go | ✅ marge 40 Mo | seulement si score > Q5 |
| Q6_K, embeddings Q3_K | 1,182 Go | ✅ | déconseillé (sortie dégradée) |
| Mixte 64 % Q6 / 36 % Q5 | 1,199 Go | ✅ marge 1 Mo | via `--target-size` si llama.cpp récent |
| Q8_0 / BF16 source | 1,647 / 3,094 Go | ❌ | références |

Attention embeddings liés : baisser `token_embd` dégrade à la fois l'entrée
et la tête de sortie. C'est pour ça que Q5_K_M (embeddings et tenseurs
sensibles en Q6_K, reste en Q5_K) est le candidat principal malgré la
préférence Q6>Q5 : le Q6 plein ne tient pas, et les mixes Q6 qui tiennent
sacrifient les embeddings. Le mixte ciblé reste à départager **par le score**,
pas par principe. L'imatrix ne change pas la taille, elle déplace la qualité.

## Pipeline (scripts de ce dossier)

1. `merge_adapter.py` — fusion LoRA → dossier HF bf16 (~3,09 Go).
   À lancer là où torch/peft existent (session Kaggle du run gagnant :
   fusionner et convertir dans la même session, avant sa fin).
2. `make_imatrix_corpus.py` — corpus calibration **train uniquement**
   (refus anti-leak testé sur eval). Déjà généré : `calibration_lab.txt`,
   600 cas stratifiés 200/200/200, 3,33 M caractères, ~2 168 chunks de 512
   tokens estimés, manifeste + hash à côté. Aucun benchmark, aucun eval.
3. `pipeline.py` — dry-run par défaut, `--run` là où llama.cpp existe :
   `convert_hf_to_gguf.py --outtype bf16`, `llama-imatrix --chunks 256`,
   puis `llama-quantize --imatrix` pour Q5_K_M, Q6 mixte, Q4_K_M.
   Ne jamais requantifier depuis un GGUF déjà quantifié.
4. `eval_gguf.py` — scores éval interne frtext (label/type/format/FP/refuge)
   via llama-cli, perplexité via llama-perplexity sur corpus train,
   `--score-only` testable sans binaire.
5. `gguf_inspect.py` / `estimate_sizes.py` — inspection et tailles calibrées.
6. `test_quantisation.py` — **19 checks OK** en CPU (3,3 s).

## Où exécuter, et combien de temps (estimations honnêtes, non mesurées)

- **Session Kaggle du run gagnant** (recommandé) : compiler llama.cpp ou
  récupérer une release, fusion + conversion + imatrix 256 chunks sur T4
  = minutes à dizaines de minutes, quantification CPU quelques minutes.
  Tout faire avant la fin de session, adapter et GGUF exportés d'abord.
- **Kaggle CPU / Codespaces 4 cœurs** : quantification OK, mais imatrix
  256 chunks × 512 tokens en forward CPU 1,5B = probablement 1 à 3 h.
  Réduire à 128 chunks si le temps presse, mesurer l'écart de score.
- Ici (VM locale) : impossible sans installer llama.cpp + torch, non fait
  volontairement (aucun gros téléchargement sans nécessité).

## Gates d'adoption (même éval interne, même machine)

| Gate | Seuil |
|---|---|
| Taille réelle | ≤ 1 200 000 000 octets, mesurée sur le fichier |
| Label vs bf16 | perte ≤ 0,5 pt sur éval interne |
| Faux positifs | 0 sur éval interne |
| Format frtext | ≥ 98 % |
| Perplexité | comparaison relative Q4/Q5/Q6mix sur corpus train |
| Vitesse | tok/s llama-bench même contexte ; Q5 retenu si ≥ 85 % du Q4 |
| Contexte | label stable à 4k puis 16k (spec) |

Benchmark-v17 : confirmation externe unique du gagnant seulement, jamais
pour choisir le quant. Choix final Q5 vs Q6 mixte uniquement sur ces gates.
