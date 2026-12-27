# SQLi-1B — matrice variantes v06–v29 (base 1.5B max, économe)

Lab / synthétique / autorisé uniquement. Tous les scripts réutilisent
`../train_v1.py` (QLoRA 4-bit, completion-only loss, batch effectif 16,
seed 42, base par défaut `Qwen/Qwen2.5-1.5B-Instruct` — toute base > 1.5B
est refusée par le script). Chaque `vXX.py` est **autonome** (collable tel
quel dans un kernel Kaggle ou une cellule Colab) et, après l'entraînement,
score lui-même eval + benchmark avec `../benchmark-v2/score_benchmark.py`
(`--strict --leak-check train.jsonl`), écrit `report_eval/benchmark.{json,md}`,
`variant_meta.json` (temps, longueur moyenne des prédictions) et zippe le
résultat sur Kaggle/Colab.

**Point clé comparabilité** : le train change, mais eval (600) et benchmark
(600) sont **communs = dataset-v2** pour les 4 variantes (disjoints de tous
les trains v1/v2, anti-leak déjà vérifié). Donc `compare.py` compare à gold
identique ; il refuse de mélanger des rapports de gold/split différents.
**Sélection sur eval, benchmark = confirmation finale unique** du gagnant
(et du dauphin si serré) — retuner après lecture du benchmark le transforme
en dev.

## Matrice

| variante | train | epochs | lr | LoRA r | passages | steps ≈ | question posée |
|---|---|---|---|---|---|---|---|
| `v06.py` | v1 (3600) | 2 | 7e-5 | 16 | 7 200 | 450 | pipeline + baseline données v1 |
| `v07.py` | v2 (6000, hard/contradictoire) | 2 | 7e-5 | 16 | 12 000 | 750 | effet dataset v2, à hyper égaux vs v06 |
| `v08.py` | v2 (6000) | 3 | 5e-5 | 32 | 18 000 | 1 125 | capacité/durée en plus : sous-apprentissage ou sur-apprentissage ? |
| `v09.py` | mix v1+v2 mélangé seed 42 (9600) | 2 | 6e-5 | 16 | 19 200 | 1 200 | volume + diversité, lr légèrement baissé |
| `v10.py` | mix v2+v3 mélangé seed 42 (15000) | 2 | 5e-5 | 16 | 30 000 | 1 875 | dataset v3 dur (cible échecs bench-v3) + volume v2 ; eval/benchmark communs = **dataset-v3** (600+600), gold différent de v06–v09 : `compare.py` sépare par gold_sha256, pas de comparaison directe |
| `v11.py` | mix v3+v4 mélangé seed 42 (21000) | 2 | 4e-5 | 16 | 42 000 | 2 625 | dataset v4 dur (cible faiblesses bench-v4) + volume v3 ; eval/benchmark communs = **dataset-v4** (600+600), gold différent de v06–v10 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v5 |
| `v12.py` | mix v4+v5 mélangé seed 42 (27000) | 2 | 3.5e-5 | 16 | 54 000 | 3 375 | dataset v5 dur (cible faiblesses bench-v5) + volume v4 ; eval/benchmark communs = **dataset-v5** (600+600), gold différent de v06–v11 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v6 |
| `v13.py` | mix FR texte v5-frtext+v6 mélangé seed 42 (33000) | 2 | 3e-5 | 16 | 66 000 | 4 125 | sortie texte libre FR (spec le mainteneur) + extraction prioritaire v6 ; eval/benchmark communs = **dataset-v6** (600+600), gold différent de v06–v12 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v6/v7 après conversion FR→JSON (intégrée) |

| `v14.py` | mix FR texte v6+v7 mélangé seed 42 (39000) | 2 | 2.5e-5 | 16 | 78 000 | 4 875 | sortie texte libre FR (spec le mainteneur) + extraction prioritaire v6/v7, preuve éclatée v7 ; eval/benchmark communs = **dataset-v7** (600+600), gold différent de v06–v13 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v8 (2400 cas) après conversion FR→JSON (intégrée) |

| `v15.py` | mix FR texte v7+v8 mélangé seed 42 (45000) | 2 | 2e-5 | 16 | 90 000 | 5 625 | sortie texte libre FR (spec le mainteneur) + extraction prioritaire v7/v8, preuve éclatée v8 ; eval/benchmark communs = **dataset-v8** (600+600), gold différent de v06–v14 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v9 (2700 cas) après conversion FR→JSON (intégrée) |
| `v16.py` | mix FR texte v8+v9 mélangé seed 42 (51000) | 2 | 1.8e-5 | 16 | 102 000 | 6 375 | sortie texte libre FR (spec le mainteneur) + extraction prioritaire v8/v9, preuve éclatée v9 ; eval/benchmark communs = **dataset-v9** (600+600), gold différent de v06–v15 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v10 (3000 cas) après conversion FR→JSON (intégrée) |
| `v17.py` | mix FR texte v9+v10 mélangé seed 42 (57000) | 2 | 1.6e-5 | 16 | 114 000 | 7 125 | sortie texte libre FR (spec le mainteneur) + extraction prioritaire v9/v10, preuve éclatée v10 ; eval/benchmark communs = **dataset-v10** (600+600), gold différent de v06–v16 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v11 (3300 cas) après conversion FR→JSON (intégrée) |
| `v18.py` | mix FR texte v10+v11 mélangé seed 42 (63000) | 2 | 1.4e-5 | 16 | 126 000 | 7 875 | sortie texte libre FR (spec le mainteneur) + extraction prioritaire v10/v11, preuve éclatée v11 ; eval/benchmark communs = **dataset-v11** (600+600), gold différent de v06–v17 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v12 (3600 cas) après conversion FR→JSON (intégrée) |
| `v19.py` | mix FR texte v11+v12 mélangé seed 42 (69000) | 2 | 1.3e-5 | 16 | 138 000 | 8 625 | sortie texte libre FR (spec le mainteneur) + extraction prioritaire v11/v12, preuve éclatée v12 ; eval/benchmark communs = **dataset-v12** (600+600), gold différent de v06–v18 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v13 (3900 cas) après conversion FR→JSON (intégrée) |
| `v20.py` | FR texte dataset-v12 **seul** (36000, pas de mix v11 : isole les axes v12 à ~moitié coût de v19) | 2 | 1.6e-5 | 16 | 72 000 | 4 500 | sortie texte libre FR + extraction prioritaire v12, preuve éclatée v12 ; eval/benchmark communs = **dataset-v12** (600+600), **même gold que v19** : écart direct v20 vs v19 = effet du mix v11 ; confirmation externe benchmark-v13 (3900 cas) après conversion FR→JSON (intégrée) |
| `v21.py` | mix FR texte v12+v13 mélangé seed 42 (75000) | 2 | 1.1e-5 | 16 | 150 000 | 9 375 | sortie texte libre FR (spec le mainteneur) + extraction prioritaire v12/v13, preuve éclatée v13 (13 formats dont NDJSON, 11 leurres, 12-14 confondeurs, 65+65 pièges/raisons, vocabulaire neutralisé SYN11) ; eval/benchmark communs = **dataset-v13** (600+600), gold différent de v06–v20 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v13 (3900 cas) après conversion FR→JSON (intégrée) |
| `v22.py` | FR texte dataset-v13 **seul** (39000, pas de mix v12 : isole les axes v13 à ~moitié coût de v21) | 2 | 1.5e-5 | 16 | 78 000 | 4 875 | sortie texte libre FR + extraction canari prioritaire v13, preuve éclatée v13 (13 formats dont NDJSON, 11 leurres, 12-14 confondeurs, 65+65 pièges/raisons, vocabulaire neutralisé SYN11) ; eval/benchmark communs = **dataset-v13** (600+600), **même gold que v21** : écart direct v22 vs v21 = effet du mix v12 ; confirmation externe benchmark-v14 (4200 cas) après conversion FR→JSON (intégrée) |
| `v23.py` | mix FR texte v13+v14 mélangé seed 42 (81000) | 2 | 1.0e-5 | 16 | 162 000 | 10 125 | sortie texte libre FR + extraction canari prioritaire v13/v14, preuve éclatée v14 (14 formats dont logfmt, 12 leurres, 13-15 confondeurs, 70+70 pièges/raisons, vocabulaire neutralisé SYN11) ; eval/benchmark communs = **dataset-v14** (600+600), gold différent de v06–v22 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v14 (4200 cas) après conversion FR→JSON (intégrée) |
| `v24.py` | FR texte dataset-v14 **seul** (42000, pas de mix v13 : isole les axes v14 à ~moitié coût de v23) | 2 | 1.4e-5 | 16 | 84 000 | 5 250 | sortie texte libre FR + extraction canari prioritaire v14, preuve éclatée v14 (14 formats dont logfmt, 12 leurres, 13-15 confondeurs, 70+70 pièges/raisons, vocabulaire neutralisé SYN11) ; eval/benchmark communs = **dataset-v14** (600+600), **même gold que v23** : écart direct v24 vs v23 = effet du mix v13 ; confirmation externe benchmark-v15 (4500 cas) après conversion FR→JSON (intégrée) |
| `v25.py` | mix FR texte v14+v15 mélangé seed 42 (87000) | 2 | 9e-6 | 16 | 174 000 | 10 875 | sortie texte libre FR + extraction canari prioritaire v14/v15, preuve éclatée v15 (15 formats dont http_brut, 13 leurres, 14-16 confondeurs, 75+75 pièges/raisons, vocabulaire neutralisé SYN11) ; eval/benchmark communs = **dataset-v15** (600+600), gold différent de v06–v24 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v15 (4500 cas) après conversion FR→JSON (intégrée) |
| `v26.py` | FR texte dataset-v15 **seul** (45000, pas de mix v14 : isole les axes v15 à ~moitié coût de v25) | 2 | 1.3e-5 | 16 | 90 000 | 5 625 | sortie texte libre FR + extraction canari prioritaire v15, preuve éclatée v15 (15 formats dont http_brut, 13 leurres, 14-16 confondeurs, 75+75 pièges/raisons, vocabulaire neutralisé SYN11) ; eval/benchmark communs = **dataset-v15** (600+600), **même gold que v25** : écart direct v26 vs v25 = effet du mix v14 ; confirmation externe benchmark-v16 (4800 cas) après conversion FR→JSON (intégrée) |
| `v27.py` | mix FR texte v15+v16 mélangé seed 42 (93000) | 2 | 8e-6 | 16 | 186 000 | 11 625 | sortie texte libre FR + extraction canari prioritaire v15/v16, preuve éclatée v16 (16 formats dont multipart_brut, 14 leurres, 15-17 confondeurs, 80+80 pièges/raisons, anti-keyword sous-chaîne SYN14) ; eval/benchmark communs = **dataset-v16** (600+600), gold différent de v06–v26 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v16 (4800 cas) après conversion FR→JSON (intégrée) |
| `v28.py` | FR texte dataset-v16 **seul** (48000, pas de mix v15 : isole les axes v16 à ~moitié coût de v27) | 2 | 1.2e-5 | 16 | 96 000 | 6 000 | sortie texte libre FR + extraction canari prioritaire v16, preuve éclatée v16 (16 formats dont multipart_brut, 14 leurres, 15-17 confondeurs, 80+80 pièges/raisons, anti-keyword sous-chaîne SYN14) ; eval/benchmark communs = **dataset-v16** (600+600), **même gold que v27** : écart direct v28 vs v27 = effet du mix v15 + lr ; confirmation externe benchmark-v17 (5100 cas, graphql_brut) après conversion FR→JSON (intégrée) |
| `v29.py` | mix FR texte v16+v17 mélangé seed 42 (99000) | 2 | 7e-6 | 16 | 198 000 | 12 375 | sortie texte libre FR + extraction canari prioritaire v17, preuve éclatée v17 (17 formats dont graphql_brut, 15 leurres, 16-18 confondeurs, 85+85 pièges/raisons, anti-keyword sous-chaîne SYN14) ; eval/benchmark communs = **dataset-v17** (600+600), gold différent de v06–v28 : `compare.py` sépare par gold_sha256, pas de comparaison directe ; confirmation externe benchmark-v17 (5100 cas, graphql_brut) après conversion FR→JSON (intégrée) |

Les mix v09/v10/v11/v12/v13/v14/v15/v16/v17/v18/v19/v21/v23/v25/v27/v29 sont **interleavés** (shuffle déterministe), jamais v1 puis v2 en
séquence (biais de curriculum). Prédictions : 600 eval + 600 benchmark en
greedy, identiques pour tous — c'est souvent le poste le plus lent après le
train, ne pas le doubler.

## Ordre de lancement (économe, décisions entre chaque run)

1. **v06 d'abord** — le moins cher : valide toute la chaîne (upload,
   extraction, train, prédictions, scoring, zip) pour 450 steps. Si le
   format exact < 98 % ou le parse < 99 %, corriger le pipeline/prompt
   avant de brûler du GPU sur les autres.
2. **v07 ensuite** — même recette, données v2 : l'écart v06→v07 isole
   l'effet dataset. C'est le candidat par défaut.
3. **v09 seulement si v07 > v06 sur eval** (label/FP) : plus de données
   aide, donc le mix a une chance. Si v07 ≤ v06, le problème n'est pas le
   volume — ne pas lancer v09, diagnostiquer (confusions par famille du
   rapport) d'abord.
4. **v08 en dernier, et seulement si v07 semble sous-apprendre** : format
   propre, FP bas, mais label/type plafonnés. Si v07 a déjà des FP ou du
   refuge élevés, 3 epochs + r32 risque d'aggraver (mémorisation) — le
   sauter est un résultat, pas un échec.
5. **v10 après le gagnant v06–v09** (ou à la place de v08/v09 si le GPU est rare) : c'est le candidat « données dures v3 », mais son gold eval/benchmark est dataset-v3 — le juger sur ses garde-fous absolus (FP/refuge/format) et en confirmation externe unique sur benchmark-v3 puis benchmark-v4, pas en écart direct vs v07 sur gold v2.
6. **v11 ensuite** (2 625 steps) : candidat « données dures v4 », gold eval/benchmark dataset-v4 — garde-fous absolus + confirmation externe unique sur benchmark-v5 (1500 cas), pas d'écart direct vs v10 sur gold v3.
7. **v12** (3 375 steps) : candidat « données dures v5 », gold eval/benchmark dataset-v5 — garde-fous absolus + confirmation externe unique sur benchmark-v6 (1800 cas), pas d'écart direct vs v11 sur gold v4.
8. **v13 en dernier** (le plus cher, 4 125 steps) : candidat « FR texte + extraction » (spec sortie libre FR), gold eval/benchmark dataset-v6 — garde-fous absolus + confirmation externe unique sur benchmark-v7 (2100 cas) après conversion FR→JSON, pas d'écart direct vs v12 sur gold v5. Vérifier d'abord le taux de parse FR (conversion) sur eval : < 98 % = corriger format/prompt avant de juger le label.

9. **v14 en dernier** (le plus cher, 4 875 steps) : candidat « FR texte + extraction » (spec sortie libre FR), gold eval/benchmark dataset-v7 — garde-fous absolus + confirmation externe unique sur benchmark-v8 (2400 cas) après conversion FR→JSON, pas d'écart direct vs v13 sur gold v6. Vérifier d'abord le taux de parse FR (conversion) sur eval : < 98 % = corriger format/prompt avant de juger le label.
10. **v15 ensuite** (5 625 steps) : candidat « FR texte + extraction » (spec sortie libre FR), gold eval/benchmark dataset-v8 — garde-fous absolus + confirmation externe unique sur benchmark-v9 (2700 cas) après conversion FR→JSON, pas d'écart direct vs v14 sur gold v7. Vérifier d'abord le taux de parse FR (conversion) sur eval : < 98 % = corriger format/prompt avant de juger le label.
11. **v16** (6 375 steps) : candidat « FR texte + extraction », gold dataset-v9, confirmation benchmark-v10.
12. **v17 en dernier** (le plus cher, 7 125 steps) : candidat « FR texte + extraction » (spec sortie libre FR), gold eval/benchmark dataset-v10 — garde-fous absolus + confirmation externe unique sur benchmark-v11 (3300 cas) après conversion FR→JSON, pas d'écart direct vs v16 sur gold v9. Vérifier d'abord le taux de parse FR (conversion) sur eval : < 98 % = corriger format/prompt avant de juger le label.
13. **v18 ensuite** (7 875 steps) : candidat « FR texte + extraction » (spec sortie libre FR), gold eval/benchmark dataset-v11 — garde-fous absolus + confirmation externe unique sur benchmark-v12 (3600 cas) après conversion FR→JSON, pas d'écart direct vs v17 sur gold v10. Vérifier d'abord le taux de parse FR (conversion) sur eval : < 98 % = corriger format/prompt avant de juger le label.
14. **v20 avant v19** (4 500 steps, même gold v12) : candidat « FR texte + extraction » dataset-v12 seul — garde-fous absolus + confirmation externe unique sur benchmark-v13 (3900 cas) après conversion FR→JSON. Vérifier d'abord le taux de parse FR sur eval : < 98 % = corriger format/prompt avant de juger le label.
15. **v19 en dernier, seulement si v20 plafonne** (le plus cher, 8 625 steps) : candidat « FR texte + extraction » (spec sortie libre FR), gold eval/benchmark dataset-v12 — garde-fous absolus + confirmation externe unique sur benchmark-v13 (3900 cas) après conversion FR→JSON, pas d'écart direct vs v18 sur gold v11. Vérifier d'abord le taux de parse FR (conversion) sur eval : < 98 % = corriger format/prompt avant de juger le label.

16. **v22 avant v21** (4 875 steps, même gold v13) : candidat « FR texte + extraction canari » dataset-v13 seul — garde-fous absolus + confirmation externe unique sur benchmark-v14 (4200 cas) après conversion FR→JSON. Vérifier d'abord le taux de parse FR sur eval : < 98 % = corriger format/prompt avant de juger le label.
17. **v21 en dernier, seulement si v22 plafonne** (le plus cher, 9 375 steps) : candidat « FR texte + extraction » (spec sortie libre FR), gold eval/benchmark dataset-v13 — garde-fous absolus + confirmation externe unique sur benchmark-v13 (3900 cas) après conversion FR→JSON, pas d'écart direct vs v19/v20 sur gold v12. Vérifier d'abord le taux de parse FR sur eval : < 98 % = corriger format/prompt avant de juger le label.
18. **v23 en dernier, seulement si v22 plafonne** (le plus cher, 10 125 steps) : candidat « FR texte + extraction canari » mix v13+v14, gold eval/benchmark dataset-v14 — garde-fous absolus + confirmation externe unique sur benchmark-v14 (4200 cas) après conversion FR→JSON, pas d'écart direct vs v21/v22 sur gold v13. Vérifier d'abord le taux de parse FR sur eval : < 98 % = corriger format/prompt avant de juger le label.
19. **v24 avant v23** (5 250 steps, même gold v14) : candidat « FR texte + extraction canari » dataset-v14 seul — garde-fous absolus + confirmation externe unique sur benchmark-v15 (4500 cas) après conversion FR→JSON. Vérifier d'abord le taux de parse FR sur eval : < 98 % = corriger format/prompt avant de juger le label.
20. **v26 avant v25** (5 625 steps, même gold v15) : candidat « FR texte + extraction canari » dataset-v15 seul — garde-fous absolus + confirmation externe unique sur benchmark-v16 (4800 cas) après conversion FR→JSON. Vérifier d'abord le taux de parse FR sur eval : < 98 % = corriger format/prompt avant de juger le label.
21. **v25 en dernier, seulement si v26 plafonne** (le plus cher, 10 875 steps) : candidat « FR texte + extraction canari » mix v14+v15, gold eval/benchmark dataset-v15 — garde-fous absolus + confirmation externe unique sur benchmark-v16 (4800 cas) après conversion FR→JSON. Vérifier d'abord le taux de parse FR sur eval : < 98 % = corriger format/prompt avant de juger le label.

22. **v27 en dernier, seulement si v26 plafonne** (le plus cher, 11 625 steps) : candidat « FR texte + extraction canari » mix v15+v16, gold eval/benchmark dataset-v16 — garde-fous absolus + confirmation externe unique sur benchmark-v16 (4800 cas) après conversion FR→JSON. Vérifier d'abord le taux de parse FR sur eval : < 98 % = corriger format/prompt avant de juger le label.

23. **v28 avant v27** (6 000 steps, même gold v16) : candidat « FR texte + extraction canari » dataset-v16 seul — garde-fous absolus + confirmation externe unique sur benchmark-v17 (5100 cas) après conversion FR→JSON ; v27 (mix v15+v16) seulement si v28 plafonne. Vérifier d'abord le taux de parse FR sur eval : < 98 % = corriger format/prompt avant de juger le label.

24. **v29 en dernier, seulement si v28 plafonne** (le plus cher, 12 375 steps) : candidat « FR texte + extraction canari » mix v16+v17, gold eval/benchmark dataset-v17 — garde-fous absolus + confirmation externe unique sur benchmark-v17 (5100 cas) après conversion FR→JSON. Vérifier d'abord le taux de parse FR sur eval : < 98 % = corriger format/prompt avant de juger le label.

Arrêt anticipé : si v07 passe tous les garde-fous ci-dessous avec une
marge nette sur v06, v08/v09 deviennent optionnels (un seul des deux, v09).

## Lancement

Entrées cherchées récursivement (dossiers `dataset-v1/`, `dataset-v2/` ou
`dataset-v1.zip`, `dataset-v2.zip`, plus `train_v1.py` et
`benchmark-v2/score_benchmark.py` — les deux zips les contiennent déjà) sous
`SQLI_ROOT`, cwd, dossier du script et parent, `/kaggle/input`,
`/kaggle/working`, `/content`. Les 4 variantes ont besoin des **deux**
datasets (v06/v09 : train ; toutes : eval/benchmark v2 communs).

- **Colab** (voie actuelle, Kaggle bloqué « account too new » le
  2026-12-24) : runtime GPU T4, uploader `dataset-v1.zip`,
  `dataset-v2.zip`, `variants/vXX.py`, puis `!python3 vXX.py`, récupérer
  `/content/sqli-1b-vXX.zip`. Un run par session, télécharger le zip avant
  de fermer.
- **Kaggle** (quand le compte débloque) : kernel privé, GPU T4, internet
  activé (pip + base HF), datasets privés `sqli-1b-dataset-v1` et
  `sqli-1b-dataset-v2` attachés, coller le contenu de `vXX.py`. Sortie :
  `/kaggle/working/sqli-1b-vXX.zip`.
- **Contrôle local sans GPU** : `python3 vXX.py --dry-run` (valide données,
  comptes, anti-leak d'ids, plan JSON ; aucun pip/entraînement).
  `WORK_DIR`/`OUT_DIR`/`SQLI_ROOT`/`BASE` (≤1.5B) sont surchargeables par env.

## Comparaison et critères de sélection

```bash
python3 compare.py ~/resultats/sqli-1b-v06 ~/resultats/sqli-1b-v07 \
                   ~/resultats/sqli-1b-v08 ~/resultats/sqli-1b-v09 \
                   --out-md comparaison.md --out-json comparaison.json
# accepte aussi fichiers, globs et label=chemin ; --select-split benchmark si besoin
```

Priorité **label / FP / type / vitesse**, dans cet ordre :

1. **Garde-fous d'abord** (proposés, ajustables en tête de `compare.py`) :
   couverture 100 %, **FP ≤ 1 % des vrais négatifs** (≤ 2/200 sur eval),
   positif-sans-preuve ≤ 5 % des positifs prédits, incertain-refuge ≤ 10 %
   des cas tranchables, format exact ≥ 98 %. Un modèle qui échoue là ne
   gagne pas, quel que soit son hard score.
2. **Score de sélection** (parmi ceux qui passent) :
   `40·balanced_accuracy + 30·(1 − taux FP) + 20·type_accuracy sur vrais
   positifs + 10·vitesse relative`. Le FP pèse donc double (dans le label
   et en terme propre), cohérent avec le FP ×3 du scorer.
3. **Type** : lire `type_accuracy_true_positive` et les confusions par
   famille/contexte/DB du rapport Markdown — un écart concentré sur une
   famille vaut plus qu'un écart global diffus.
4. **Vitesse en dernier** : à base 1.5B et quantification égales, le GGUF
   fusionné tourne à la même vitesse quel que soit r/epochs. Le terme
   vitesse de `compare.py` (train_seconds/1000 lignes, sinon caractères
   moyens par prédiction) ne mesure que coût d'entraînement et verbosité.
   Vrai critère vitesse = tok/s du GGUF final, même prompt/quant/machine,
   mesuré après sélection — pas un argument pour choisir v08 contre v07.

Égalité serrée (< 1 pt) : préférer le moins cher / le plus simple
(v07 > v09 > v08) et confirmer les deux sur benchmark une seule fois.
