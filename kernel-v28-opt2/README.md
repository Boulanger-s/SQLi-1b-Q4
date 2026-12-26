# SQLi-1B v28-opt2 corrigé — fallback dense seq512 (préparé 2026-12-26 02:53, non lancé)

## Le trou comblé
Le README `../kernel-v30/` prévoyait « si v28 gagne : relancer
v28-opt2 batch 8×2 », mais **aucun script v28-opt2 n'existait**, et
l'encode v28-opt (`full[:512]`, labels = prompt masqué puis reste)
est mort sur dataset-v16 : prompt system+user min **3 630 car.**
(médiane 4 433, max 8 832, mesuré sur les 48 000 cas). À 512 tokens,
même à 7 car./token — irréaliste en français+JSON — le prompt seul
dépasse la fenêtre : labels 100 % `-100`, **zéro token supervisé**,
loss CE tout-ignore. Relancer v28 tel quel = 3 000 steps sur rien.
C'est aussi pourquoi le run v16 seq512 n'a rien pu apprendre de la
réponse (à confirmer sur son adapter si récupéré un jour).

## Ce qu'est opt2
Dérivé de `kernel_v30.py` (gardes prouvées conservées : warmup filtré
par signature, `meta_partial.json` avant éval, versions journalisées,
system prompt lu dans les données, cache KV réactivé avant éval,
pilote 500 steps / éval 200 stratifiés, adapter avant éval) avec
uniquement les différences v28 assumées :

| | v30 | v28-opt2 |
|---|---|---|
| seq / logits | 1024 épars supervisés | 512 dense natif |
| batch | 4×4 | 8×2 (16×1 = OOM v28-opt, 4,64 Gio) |
| ordre | curriculum extraction | shuffle seed42 |
| prompt éval | budget 864 | budget 352 |
| réponse supervisée | garantie | **garantie aussi** (correctif) |

Identiques : base Qwen2.5-1.5B, dataset-v16, lr 2e-5 cosine warmup
3 % (pilote 15 / complet 90), LoRA r16 α32 dropout 0,05 mêmes cibles,
fp16, paged_adamw_8bit, seed 42, batch effectif 16, 3 000 steps
complet, checkpoints 250, garde-temps 7,5 h, éval pilote **mêmes
200 ids** que v30 (vérifié sur v16 réel, 66/67/67), même scoring.

Mémoire logits dense batch8×512 : 5,80 Gio estimés (fp32+grad+fp16),
config batch8×2 seq512 déjà tenue par le run v16 sur T4 ; batch16
OOM documenté dans `../kernel-v28-opt/output/`.

## Lancement (uniquement à partir du 2026-12-26 08:00, décision Célian)
Pilote A/B si on veut la référence v28 à 500 steps, ou run complet
si v30 perd le pilote. Un seul entraînement GPU à la fois, contrôle
statut 10 min après lancement.

```bash
cd ~/workspace/sqli-1b/kernel-v28-opt2 && python3 make_pilot_kernel.py && \
python3 ~/workspace/custom-connectors/custom.kaggle/bin/kaggle_kernel.py kernel-push \
  --slug azertyqwertyyyyyyy/sqli-1b-train-v28-opt2-pilot \
  --title "sqli 1b train v28 opt2 pilot" \
  --code ~/workspace/sqli-1b/kernel-v28-opt2/kernel_v28_opt2_pilot.py \
  --kernel-type script \
  --dataset azertyqwertyyyyyyy/sqli-1b-dataset-v16 \
  --gpu --internet --confirm-private
```

Run complet : `python3 make_pilot_kernel.py --full`, slug
`azertyqwertyyyyyyy/sqli-1b-train-v28-opt2`, code
`kernel_v28_opt2_full.py`, même dataset.

## Tests locaux (2026-12-26, aucun GPU)
`python3 test_v28_opt2.py` : 11 checks OK (encode réponse garantie
seq512, shuffle déterministe, kwargs 8×2/warmup, config pilote =
v30, éval 200 ids identiques v30 sur v16 réel, scoring 9/9).
Dry-run pilote et complet OK. Pilote/full régénérés, corps =
source, py_compile OK. Rien poussé sur Kaggle.
