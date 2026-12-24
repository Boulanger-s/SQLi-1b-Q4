# SQLi-1B benchmark v2 — hard scoring + protocole anti-leak

Lab / synthétique / autorisé uniquement. **Aucun cas final n'est généré ici**
tant que dataset-v1 est en cours : ce dossier contient le scorer, son
protocole et des mini-fixtures de test du scorer. Les cas gold finaux
arriveront dans un fichier séparé, gelé et hashé (voir anti-leak).

## Fichiers

| Fichier | Rôle |
|---|---|
| `score_benchmark.py` | Scorer dur déterministe (aucune dépendance, Python 3.10+) |
| `tests/test_score_benchmark.py` | 24 tests unitaires (`unittest`, sans pytest) |
| `tests/fixtures/gold_mini.jsonl` + `pred_mini.jsonl` | 6 mini-cas **synthétiques de test du scorer** — jamais dans train/eval/gold |

## Formats

**Gold** JSONL, schémas tolérés (benchmark-v1, day1/eval, dataset-v1) :

```json
{"id": "...", "label": "positif|negatif|incertain", "family": "...",
 "input": {"endpoint": "https://lab.example.local/...", "method": "GET",
           "param": "...", "context": "...", "db_suspected": "...",
           "observed": "..."},
 "expected_type": "error-based"}
```

Variante acceptée : `output: {"type": ...}` au lieu de `expected_type`
(schéma day1). Stratification : `family`/`famille`/`category`, `context`,
`db`/`db_suspected` (top-level ou dans `input`). Sans champ famille, la
confusion « par famille » retombe sur le type attendu canonique et le
rapport le signale (`family_source: "expected_type"`). Schéma dataset-v1
(`type` top-level, `family_id` motif anti-leak granulaire) : la confusion
par famille regroupe sur la racine du `family_id` (`aucun-8-3-1-2` →
`aucun`, `second-order-3-…` → `second-order`), id complet conservé par cas.

**Prédictions** JSONL — `id` + `text` **ou** `output` :

```json
{"id": "...", "text": "<sortie brute du modèle, JSON éventuellement en ```json ou entouré de prose>"}
{"id": "...", "output": {"hypothese": "positif: error-based", "type": "error-based",
  "test": "...", "resultat_attendu": "...", "interpretation": "...",
  "prochaine_etape": "..."}}
```

Sortie modèle attendue : exactement les 6 clés ci-dessus,
`hypothese` = `positif: <type>` | `negatif: aucun` | `incertain: a-confirmer`.
Le parseur tolère accents, clés accentuées, labels EN, alias de type
(`boolean`→`boolean-based`, `time`→`time-based`, `union`→`union-based`,
`a-confirmer`→`incertain`…) pour ne pas confondre erreur de vocabulaire et
erreur de fond — mais le format exact reste mesuré séparément.

## Score dur (par cas, /100 puis pénalités, plancher −100)

Base : **format 20** (parseable 8, 6 clés exactes 6, valeurs non vides 3,
hypothese+type lisibles 3) + **label 45** (exact ; crédit partiel 10 si
incertain sur cas tranchable ou négatif sur incertain, 5 si positif sur
incertain, 0 si positif↔négatif) + **type 25** (canonique exact ; 5 si
direction positive juste mais mauvaise famille) + **preuve 10** (test
spécifique 4, résultat attendu observable 3, interprétation reliée à un
marqueur différentiel/observable 3 ; champs courts/génériques type
« à vérifier », « injection possible » = 0).

Pénalités :

| Cas | Pénalité | Poids erreur label |
|---|---|---|
| **Faux positif** strict (vrai `negatif` → prédit `positif`) | **−30** | **×3** |
| Sur-affirmation (vrai `incertain` → prédit `positif`) | −20 | ×2 |
| **Positif sans preuve** (prédit positif, preuve < 6/10 ou aucun marqueur différentiel/observable dans test/résultat/interprétation) — même si le label est juste | −15 | — |
| **Incertain refuge, champs remplis** (vrai label tranchable, prédit `incertain`, mais preuve ≥ 6/10 : le modèle avait de quoi trancher) | −10 | ×1 (erreur label) |
| Incohérence hypothese/type (`positif`+`aucun`, suffixe ≠ type…) | −5 | — |
| Prédiction manquante / illisible | score 0 | ×1 |

`incertain` correct sur un vrai `incertain` n'est **jamais** pénalisé comme
refuge ; ses champs doivent proposer un test discriminant (preuve /10).
Un refuge à champs vides n'a pas la pénalité −10 mais perd format+preuve,
donc score plus bas qu'un refuge documenté (pas d'incitation au vide).

Limite assumée : la « preuve » est une heuristique déterministe
(spécificité + marqueurs différentiels : paire vrai/faux, témoin/contrôle,
erreur, délai, différence, seulement sur…), pas un juge sémantique. Elle
bloque le positif d'opinion, pas le bourrage de mots-clés — à relire sur
les cas pénalisés du rapport Markdown.

## Usage

```bash
cd ~/workspace/sqli-1b/benchmark-v2
python3 score_benchmark.py GOLD.jsonl PREDICTIONS.jsonl \
    --out-json report.json --out-md report.md \
    --leak-check ../dataset-v1/train.jsonl --leak-check ../dataset-v1/eval.jsonl \
    --strict
python3 -m unittest discover -s tests -v
```

- Rapport **JSON** : résumé complet, par classe (P/R/F1), confusion
  globale + **par famille / contexte / DB** (n, label acc, type acc, FP,
  hard score moyen, confusion), détail par cas (flags, pénalités),
  sha256 du gold et des prédictions, résultat anti-leak.
- Rapport **Markdown** : mêmes tableaux + liste des cas pénalisés/score < 50.
- Intégrité : manquantes, doublons d'id (la 1re prédiction gagne), ids
  inconnus et lignes malformées sont comptés, jamais scorés en silence.
  `--strict` → exit 1 si l'un d'eux (ou une fuite) est présent ; gold
  invalide (id dupliqué, label manquant, ligne malformée) → exit 2.

Calibration vérifiée le 2026-12-24 : prédictions = sorties gold day1/eval
(200 cas) → label/type/format 100 %, 0 FP, 0 positif-sans-preuve, hard
score moyen 96,78 (le solde = champs gold courts, preuve < 10) ;
benchmark-v1 (120 cas, prédictions parfaites construites) → 100/100 ;
dataset-v1 benchmark (600 cas, sorties gold en prédictions, lecture seule)
→ 100/100, 0 FP, `--leak-check` train (3600) + eval (600) : 0 overlap
d'ids et 0 fingerprint, `--strict` exit 0.

## Protocole anti-leak (à appliquer quand les cas finaux existent)

1. **Séparer avant de paraphraser.** Split train/dev/eval/benchmark sur les
   motifs/familles/seeds d'abord ; aucune paraphrase d'un cas benchmark ne
   doit exister dans train, même reformulée. Familles, formulations et
   seeds du benchmark disjoints de ceux du train.
2. **Geler et hasher.** Une fois généré, le gold benchmark est immuable :
   enregistrer son sha256 (le scorer l'inscrit dans chaque rapport), sa
   date et la version du scorer. Toute modification = nouvelle version
   (v2.1…), jamais d'édition silencieuse.
3. **Vérifier mécaniquement.** Avant tout run officiel :
   `--leak-check` sur train + dev + eval (overlap d'ids **et** de
   fingerprints d'input : endpoint+méthode+param+contexte+observed
   normalisés) avec `--strict`. Un overlap = run invalide.
   Le fingerprint ne voit pas les quasi-doublons paraphrasés : compléter
   par un contrôle de similarité (n-grammes sur `observed`) côté dataset.
4. **Ne jamais tuner sur le gold.** Prompt, décodage (température, seed,
   max tokens), seuils et règles du scorer se règlent sur dev/eval. Le
   benchmark se passe **une fois** par version de modèle ; un second run
   après lecture des erreurs = dev, plus un benchmark.
5. **Prédictions brutes conservées.** Garder le JSONL `id+text/output`
   tel que produit (pas de nettoyage manuel), avec modèle, quantification,
   prompt exact et paramètres de décodage dans le rapport de run. Le
   sha256 des prédictions est dans le rapport du scorer.
6. **Stratification lisible.** Lire les confusions par famille/contexte/DB
   avant le score global : un hard score moyen peut cacher un FP concentré
   sur une famille. Objectif dur : FP ≈ 0 avant de chercher le rappel.
7. **Fuite découverte = rotation.** Si un cas gold a circulé (train, prompt
   d'exemple, fixture, message), il sort du benchmark et la version monte.
   Les mini-fixtures de `tests/` sont publiques par construction : exclues
   à vie de train/eval/gold.
8. **Baselines de sanity.** Avant de comparer des modèles, vérifier que
   « toujours positif », « toujours incertain » et « toujours négatif »
   scorent bas (FP ×3 et refuge doivent les écraser) sur le gold final.
