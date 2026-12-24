# SQLi-1B — matrice variantes v06–v09 (base 1.5B max, économe)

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

Le mix v09 est **interleavé** (shuffle déterministe), jamais v1 puis v2 en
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
