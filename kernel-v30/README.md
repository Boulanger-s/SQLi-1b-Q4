# SQLi-1B v30 — entraînement innovant (préparé 2026-12-25, non lancé)

## Découverte qui motive v30
Les prompts dataset-v16 font ~4 900 caractères (médiane mesurée localement,
réponse ~461). v28 tronquait `full[:512]` tokens : longueur médiane = max =
512 dans le log OOM, donc une grande partie des exemples avait la réponse
partiellement ou totalement coupée, voire zéro token supervisé. v28 peut
donc sous-apprendre pour une raison mécanique, pas de données.

## Innovations (hypothèses mesurables)
1. **Loss réponse seulement garantie** : prompt/réponse tokenisés séparément,
   troncature du milieu du prompt uniquement, assertion supervisés > 0.
   Hypothèse : label/type montent vs v28 à données égales, car chaque
   exemple supervise enfin la réponse entière.
2. **Logits épars supervisés** : lm_head sur ~160 positions/exemple au lieu
   de seq entière. Permet seq 1024 sur T4. Hypothèse : mémoire logits
   0,91 Gio (calculé/testé) contre 5,8 Gio en dense seq1024 ; aucun OOM.
3. **Curriculum extraction** : premier 20 % = positifs extraction +
   négatifs, puis mélange ; tri longueur par fenêtres dans chaque bloc.
   Hypothèse : type extraction meilleur, faux positifs contenus tôt.

## Mémoire T4 14,56 Gio (calcul explicite, testé)
| config | logits fp32 | total logits+grad |
|---|---|---|
| v28 batch8 seq512 dense | 2,32 Gio | 5,80 Gio |
| crash batch16 seq512 | 4,64 Gio (= log OOM exact) | 11,59 Gio |
| **v30 batch4 seq1024 sparse** | **0,36 Gio** | **0,91 Gio** |

Reste QLoRA 1,5B estimé : poids 4bit ~0,9 Gio, activations checkpointées
1-2 Gio, fragmentation ~1 Gio. Marge confortable, contrairement à v28.

## Steps / durée estimée (honnête, non mesurée)
- 48 000 exemples, batch effectif 16 → **3 000 steps**, checkpoints 250.
- Référence v16 : 4 729 steps en ~11 h 55 à seq512 dense ≈ 9,1 s/step.
- v30 seq1024 mais logits épars : estimation 10-14 s/step → **8,3-11,7 h**,
  au-delà de la garde-temps 7,5 h. Risque : arrêt propre vers ~2 000-2 700
  steps avec checkpoint récupérable, epoch incomplète.
- Options avant lancement : MAX_LEN 768, ou sous-échantillon 36 000, ou
  garde-temps 9,5 h (limite session 12 h, éval à caser). À trancher par
  un pilote mesuré, pas au feeling.

## Protocole A/B contre v28
1. Même dataset-v16, même base Qwen2.5-1.5B, même lr 2e-5, même seed,
   même éval interne 600 + benchmark interne 600, jamais benchmark-v17
   pour régler.
2. Pilote d'abord si quota serré : 500 steps v28-opt2 vs 500 steps v30,
   comparer loss supervisée, label/type/format/FP sur éval, s/step réel,
   mémoire pic. Le pilote tranche MAX_LEN et durée avant le run complet.
3. Critères de victoire v30 : label ≥ v28, FP ≤ v28, type extraction ≥,
   format ≥ 98 %. Sinon on garde v28 et on documente.
4. Gagnant seulement : quantification Q5/Q6 ≤ 1,2 Go, mesure GGUF,
   benchmark-v17 en confirmation externe unique.

## Tests locaux (2026-12-25, aucun GPU)
`python3 test_v30.py` : 16 checks OK après correction d'un vrai bug
(le tri par fenêtre cassait le curriculum, attrapé par le test).
`python3 kernel_v30.py --dry-run` : estimations OK, aucun GPU touché.
Non testé : chemin GPU SparseTrainer (structure PeftModel), repli dense
journalisé si l'accès base_model échoue — à vérifier au pilote 500 steps
avec contrôle statut 10 min après lancement.

## Pilote 2026-12-26 08:00 (choix Célian 🟥 : pilote puis run gagnant)
Mode pilote par variables d'environnement, défaut run complet inchangé :
- `PILOT=1` : plafond dur **500 steps**, éval interne réduite à **200 cas
  stratifiés** label/type (déterministe, comparable), split `eval` seul
  (pas de benchmark), sortie `adapter-pilot/` + `predictions_eval_pilot.jsonl`
  + `meta_pilot.json` (s/step, durée estimée 3 000 steps, mémoire pic
  allouée/réservée, loss premier/dernier/moyenne 5 derniers, scores
  label/type/extraction/FP/format, `sparse_fallbacks`).
- `MAX_STEPS` : défaut `0` = illimité ; en pilote, `min(MAX_STEPS, 500)`.
- Sans `PILOT` : epoch complète, éval + benchmark complets, `adapter/` +
  `meta.json`, comportement inchangé.

Kaggle exécutant le script sans arguments ni env personnalisée, le pilote
se pousse via le fichier autonome généré `kernel_v30_pilot.py`
(`make_pilot_kernel.py` préfixe `PILOT=1`, `MAX_STEPS=500`, `--train`).

Commande exacte de lancement (privé, dataset-v16, GPU + internet) :
```bash
cd ~/workspace/sqli-1b/kernel-v30 && python3 make_pilot_kernel.py && \
python3 ~/workspace/custom-connectors/custom.kaggle/bin/kaggle_kernel.py kernel-push \
  --slug azertyqwertyyyyyyy/sqli-1b-train-v30-pilot \
  --title "sqli 1b train v30 pilot" \
  --code ~/workspace/sqli-1b/kernel-v30/kernel_v30_pilot.py \
  --kernel-type script \
  --dataset azertyqwertyyyyyyy/sqli-1b-dataset-v16 \
  --gpu --internet --confirm-private
```
Contrôle statut 10 min après lancement (crash précoce/OOM), puis à la fin
récupérer `adapter-pilot/`, `meta_pilot.json`, `predictions_eval_pilot.jsonl`,
vérifier tailles/SHA256 avant tout enchaînement.

### Critères de décision gagnant vs v28
Le pilote v30 gagne et déclenche le run complet v30 si, sur les mêmes
200 cas d'éval interne : pas d'OOM, `sparse_fallbacks` = 0 ou expliqué,
label ≥ référence v28 à 500 steps si disponible (sinon label en hausse
nette vs v0.5 mesuré 84 % sur 200 cas), FP ≤ référence, type extraction
≥ référence, format ≥ 98 % visé, et s/step mesuré compatible avec un run
complet dans la session 12 h (sinon MAX_LEN 768 ou garde-temps 9,5 h
décidés depuis `estimated_full_3000_steps_hours`, pas au feeling).
Sinon : run gagnant = v28-opt2 corrigé, échec v30 documenté, pas de
réglage sur benchmark-v17.

### Enchaînement run complet
Si v30 gagne : `python3 make_pilot_kernel.py --full` génère
`kernel_v30_full.py` (préfixe `--train`, `PILOT`/`MAX_STEPS` retirés),
à pousser en kernel privé `azertyqwertyyyyyyy/sqli-1b-train-v30` avec le
même dataset, checkpoints 250, adapter avant éval, éval + benchmark complets.
Si v28 gagne : relancer v28-opt2 batch 8×2 comme prévu. Dans les deux cas,
un seul entraînement GPU à la fois, contrôle 10 min après lancement.

## Tests pilote (2026-12-25, aucun GPU)
`python3 test_v30.py` : 32 checks OK (16 historiques + config pilote,
subset stratifié, scoring). `PILOT=1 python3 kernel_v30.py --dry-run` :
config pilote 500 steps / éval 200 affichée, aucun GPU touché.
Rien n'a été poussé sur Kaggle par cette préparation.

## Correction 2026-12-25 21:53 (audit boucle nuit, aucun GPU lancé)
Trois bugs attrapés sur les données réelles v16, tests factices aveugles
(types inventés `extraction_union` au lieu des types réels) :
1. Curriculum cherchait `extract` dans le type : aucun type réel
   (union/boolean/error/time/second-order) ne le contient, donc bloc
   prioritaire = négatifs seuls. Pilote 500 steps × 16 = 8 000 exemples
   = **8 000/8 000 negatif**, zéro positif, zéro incertain. Et
   `type_acc_extraction` valait toujours `None` (extraction_n=0).
2. Sous-ensemble éval round-robin par bucket (label,type) : 5 buckets
   positifs sur 7, éval pilote 200 = 141 positifs / 29 négatifs /
   30 incertains.
3. Scoring format sans la section `Extraction lab` (8/9 sections),
   system prompt d'éval différent de l'entraînement, prompts d'éval
   non tronqués (~2× la longueur vue au train).
Corrections : `EXTRACTION_TYPES` réels, stratification label d'abord
puis type proportionnel (éval 200 = 66/67/67, types union 20, boolean
15, error 13, time 10, second-order 8), run plafonné = sous-ensemble
train stratifié avant curriculum (pilote 8 000 = 2 666/2 667/2 667,
1600 premiers curriculum = 825 positifs + 775 négatifs), format 9/9,
system prompt lu dans les données, même troncature milieu train/éval.
Tests : `test_v30.py` tout OK dont 6 checks types réels ; pilote/full
régénérés, py_compile OK, dry-run pilote OK. Chemin GPU toujours non
testé : contrôle statut 10 min après lancement demain reste requis.

## Correction 2026-12-25 22:53 (audit boucle nuit passage 3, aucun GPU)
Troncature prompt tête 1/4 + queue 3/4 remplacée par couverture
uniforme (tête 160 tokens, 10 tranches centrées réparties, queue 16).
Simulation caractères sur 48 000 prompts v16, budget 864 tokens,
scénarios 3,0/3,5/4,0 car/token : preuve principale gardée (début)
47,2/54,4/65,6 % avant, aucun des 3 fragments décisifs même partiel
13,8/9,0/4,8 % ; après, preuve principale au moins partielle
82,1/88,4/91,4 %, aucun fragment 2,0/1,3/0,8 %. MAX_LEN 1024 inchangé
(mémoire/durée pilote inchangées) ; MAX_LEN 1280/1536 à trancher
depuis le s/step mesuré du pilote. Détail :
`../audit-nuit-2026-12-25/RAPPORT-2253.md`.
Aussi : cache KV réactivé avant l'éval (`gradient_checkpointing_disable`
+ `use_cache=True`, après sauvegarde adapter) — sans cela generate()
recalcule toute la séquence par token. Tests à sec tout OK, pilote/full
régénérés, commande de lancement 08:00 inchangée.

## Correction 2026-12-25 23:53 (audit boucle nuit passage 4, aucun GPU)
Le transformers Kaggle rejette `warmup_ratio` (log v28-opt t=402 s :
kwargs retenus = `warmup_steps`, pas `warmup_ratio`) ; v30 le passait
en dur sans le garde-fou v28-opt → `TypeError` avant le step 1, comme
v07, pilote de 08:00 mort-né. Correctif : helper pur
`training_args_kwargs` filtrant par signature réelle, conversion en
`warmup_steps` = 3 % des steps réels (pilote 500→15, complet
3000→90), kwargs retirés journalisés. Aussi : `meta_partial.json`
écrit avant l'éval (s/step, mémoire pic, loss survivent à une mort de
session pendant l'éval). Contrôles négatifs : format user train=éval
11 400/11 400 sur v18, réponses max 590 car. << max_new_tokens=320.
Tests à sec tout OK (4 nouveaux checks), pilote/full régénérés,
commande 08:00 inchangée. Détail :
`../audit-nuit-2026-12-25/RAPPORT-2353.md`.

## Correction 2026-12-26 00:53 (audit boucle nuit passage 5, aucun GPU)
`SparseTrainer.compute_loss` ignorait `num_items_in_batch` (passé par
le Trainer Kaggle, log v28-opt) : moyenne par micro-batch avec accum=4
= gradient ×4 avant clipping, A/B vs v28 faussé. Correctif
`ce_normalization` : sum/num_items si fourni, moyenne sinon ; repli
dense transmet aussi le paramètre. Aussi : sous-ensemble pilote
stratifié sélectionné avant tokenisation (37,2 M car. tokenisés au
lieu de 222,7 M, effectifs 2 666/2 667/2 667 inchangés). Tests à sec
tout OK (4 nouveaux checks), pilote/full régénérés, commande 08:00
inchangée. Détail : `../audit-nuit-2026-12-25/RAPPORT-0053.md`.

## Correction 2026-12-26 01:53 (audit boucle nuit passage 6, aucun GPU)
Compatibilité vérifiée sur les wheels réels que Kaggle installera
(transformers 5.27.1, peft 0.22.0, source lu, rien installé) : les
19 kwargs v30 tous retenus (`dropped=[]`), invariant loss du passage 5
confirmé dans `training_step` (ne jamais forcer
`loss_is_scaled_for_ga=True`, piège documenté dans le code).
Durcissements : `train_sampling_strategy="sequential"` en plus de
l'override `_get_train_sampler` (curriculum protégé si l'override privé
cesse d'être appelé), versions transformers/peft/torch journalisées
dans meta (pip non épinglé). Contrôle négatif : prompt d'éval
reconstruit = user train exact 1 200/1 200 cas v16. Tests à sec tout
OK (4 nouveaux checks), pilote/full régénérés, commande 08:00
inchangée. Détail : `../audit-nuit-2026-12-25/RAPPORT-0153.md`.

## Correction 2026-12-26 02:53 (audit boucle nuit passage 7, aucun GPU)
Le fallback « v28-opt2 batch 8×2 » ci-dessus n'existait pas comme
script, et l'encode v28-opt (`full[:512]`) est mort sur dataset-v16 :
prompt min 3 630 car. (médiane 4 433, 48 000 cas mesurés), donc à
512 tokens les labels sont 100 % `-100`, zéro token supervisé.
Fallback réel préparé dans `../kernel-v28-opt2/` : dense seq512
batch8×2, shuffle seed42 sans curriculum, mais réponse garantie
supervisée (troncature prompt couverture uniforme), même pilote
500 steps / éval 200 (ids identiques vérifiés sur v16 réel), mêmes
lr/LoRA/seed. 11 tests à sec OK, dry-run pilote/complet OK, rien
poussé. Détail : `../audit-nuit-2026-12-25/RAPPORT-0253.md`.

## Décision pilote mécanisée (2026-12-26 03:53, audit boucle nuit passage 8)
`../decision_pilote.py meta_pilot.json [--meta-opt2 meta_pilot_opt2.json]`
applique les critères ci-dessus et imprime V30_GAGNE / V28_OPT2 /
INCONCLUSIF / BLOQUE avec raisons chiffrées ; il ne lance rien.
Gardes : pilote interrompu (<500 steps) ou meta_partial sans éval =
BLOQUE ; label à moins de 2 pts au-dessus de v0.5 (0,84) sans
référence opt2 = INCONCLUSIF (200 cas) ; durée estimée >7,5 h =
INCONCLUSIF (MAX_LEN 768 ou garde 9,5 h à trancher), >10,5 h =
V28_OPT2 (session 12 h, éval/export réservés 1,5 h). 13 tests à sec
OK (`../test_decision_pilote.py`, metas synthétiques).
