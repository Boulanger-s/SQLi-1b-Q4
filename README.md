# SQLi-1B — benchmark comparatif modèles externes (économe)

Comparer des modèles externes en accès **gratuit** au SQLi-1B local, sur
**le même benchmark dur** et avec **le même scorer** que les variantes
locales (`../benchmark-v2/score_benchmark.py`, hard scoring FP ×3).
Aucun appel externe n'est lancé par ce dossier : les prompt packs sont
prêts à coller, l'ingestion et le scoring sont locaux.

## Benchmarks (gold gelés, ne pas modifier)

| Bench | Gold | Cas | Rôle |
|---|---|---|---|
| `v2` | `../dataset-v2/benchmark.jsonl` (sha256 `2903f37b…`) | 600 (200/200/200) | **principal** : comparable aux variantes v06–v09 |
| `v3` | `../benchmark-v3/benchmark_900.jsonl` (sha256 `0ca2b65d…`) | 900 (300/300/300), formats bruts log/headers/JSON | **confirmation** : plus dur, réservé aux finalistes |

Les prompt packs ne contiennent que `id` + `input`
(endpoint/method/param/context/db_suspected/observed) : labels, types,
familles et pièges sont retirés à la génération, qui échoue si un champ
gold subsiste (`make_prompt_packs.py`, manifest avec sha256 par lot).

## Plan économe (ne pas tout faire passer à tout le monde)

1. **Pilote — 1 lot** (`prompt-packs/v2-600/batch-001.txt`, 25 cas) par
   candidat : format JSONL tenu ? couverture 25/25 ? temps par lot ?
   Un candidat qui tronque ou bavarde malgré le prompt strict est écarté
   ou noté tel quel — pas de prompt sur mesure pour le sauver.
   Si le pilote est propre, il compte comme lot 1 du run complet
   (ne pas le relancer : pas de cherry-picking).
2. **Run v2 complet — 24 lots de 25** pour les candidats retenus
   (voir `MODELES_CANDIDATS.md`, priorité Gemini / Duck.ai d'abord).
   Étaler sur plusieurs jours si le quota gratuit l'exige plutôt que payer.
3. **Run v3 — 36 lots** uniquement pour les **2–3 meilleurs v2** + le
   SQLi-1B local. C'est le test de confirmation, pas un second tour complet.
4. **Lecture** : d'abord FP (taux sur vrais négatifs) et label/balanced,
   puis type sur vrais positifs, format exact, et enfin coût/temps.
   Un modèle externe ne « gagne » que s'il bat le local **et** la baseline
   règles sur FP + label, à coût/temps soutenables. Rappel : les externes
   sont en zéro-shot avec le prompt du pack, le local est fine-tuné —
   l'écart mesure l'intérêt du fine-tuning, pas une vérité absolue.

## Procédure par modèle

```bash
cd ~/workspace/sqli-1b/compare-models
# 1. coller chaque prompt-packs/v2-600/batch-*.txt dans l'interface,
#    sauvegarder les réponses brutes (une par lot ou concaténées) :
#    predictions/raw/<modele>_v2.txt
# 2. ingérer + scorer + mettre à jour le tableau :
python3 ingest_predictions.py --benchmark v2 \
  --model gemini-<version-affichée> \
  --access "Gemini web (compte Google, gratuit)" \
  --cost-eur 0 --duration-min 95 --batches 24 --retries 1 \
  predictions/raw/gemini_v2.txt
# 3. lire results/results.md et results/<modele>__v2__report.md
```

L'ingestion tolère ``` et prose autour du JSONL mais **mesure** l'écart
(fences, lignes non-JSON, doublons, inconnus, manquantes →
`predictions/<modele>__<bench>.ingestion.json`) ; le fond (labels, types,
champs manquants) n'est jamais corrigé avant scoring. `--strict` fait
échouer si la couverture n'est pas parfaite. Régénérer les packs (autre
taille de lot) : `python3 make_prompt_packs.py --batch-size 50` — mais
alors **tous** les modèles repassent avec la même taille.

## Fichiers

| Fichier | Rôle |
|---|---|
| `prompt_template.txt` | prompt unique (règles, vocabulaire fermé, JSONL strict) |
| `make_prompt_packs.py` | génère les lots inputs-only + manifest sha256 |
| `prompt-packs/v2-600/`, `v3-900/` | 24 + 36 lots de 25 (`.txt` à coller, `.inputs.jsonl` de contrôle) |
| `MODELES_CANDIDATS.md` | tableau des accès gratuits visés + règles d'équité |
| `ingest_predictions.py` | ingestion réponses brutes → scoring → tableau |
| `predictions/raw/` | réponses brutes collées (à remplir, un fichier par run) |
| `predictions/<modele>__<bench>.jsonl` | prédictions propres scorées |
| `results/results.csv` / `results.md` | tableau comparatif modèle/accès/coût/temps/label/type/format/FP |
| `results/RESULTS_TEMPLATE.md` | colonnes et définitions du tableau |
| `results/<modele>__<bench>__report.md` | rapport dur complet du scorer |
| `tests/test_ingest.py` | tests d'ingestion (prose/fences/doublons/inconnus) |

Étalon déjà ingéré : `baseline-regles` sur v3 (script local, 0 €) —
voir `results/results.md`. Aucun modèle externe n'a encore été lancé.
