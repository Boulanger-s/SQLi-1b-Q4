# SQLi-1B benchmark v3 — adversarial (900 cas)

Lab / synthétique / autorisé uniquement. Gold gelé, compatible
`../benchmark-v2/score_benchmark.py` (schéma dataset : `label`, `type`
top-level, `family_id`, `input{endpoint,method,param,context,
db_suspected,observed}`, `output` 6 clés). Ne jamais entraîner ni tuner
dessus (protocole anti-leak benchmark-v2) : un run par version de modèle.

## Contenu

| Fichier | Rôle |
|---|---|
| `benchmark_900.jsonl` | Gold 900 cas (sha256 dans `stats.json` / `MANIFEST.sha256`) |
| `generate_benchmark.py` | Générateur déterministe (régénération = sha256 identique) |
| `validate_benchmark.py` | Équilibre + formats + anti-leak vs dataset-v1+v2, exit 0/1 |
| `baselines.py` | Baselines déterministes scorées par le scorer v2 (`--strict`) |
| `predictions/baseline_*.jsonl` | Prédictions des 5 baselines |
| `reports/baseline_*.json/.md` | Rapports scorer v2 par baseline |
| `reports/difficulty_report.md/.json` | Synthèse difficulté |
| `stats.json`, `MANIFEST.sha256` | Comptages et empreintes |

## Conception (plus dur que v1/v2)

- **Labels équilibrés** : 300 positif / 300 négatif / 300 incertain ;
  types positifs 60 chacun (boolean, error, union, time, second-order) ;
  10 pièges négatifs ×30, 10 raisons d'incertain ×30.
- **Formats bruts** : 300 log brut / 300 JSON brut (observed = JSON
  valide) / 300 headers HTTP bruts ; 100 par format × label.
- **Observations incomplètes 100 %** (corps tronqué, statut absent,
  hash sans corps…) et **preuves partielles** : le label reste
  décidable par la logique différentielle, pas par un champ complet.
- **Confondeurs multiples** : 2 à 4 par cas (300/300/300), partout,
  y compris sur les cas tranchables.
- **Vocabulaire effrayant partagé** : mots SQL/erreur/délai/marqueur
  dans les trois labels ; aucun label en clair dans `observed`.
- **Leurres cross-label** (~70 % des cas) : fragment portant les cues
  d'un autre label mais scopé (champ voisin, premier essai isolé non
  reproduit, note remplacée). La preuve décisive est la série
  contrôlée sonde/témoin ; lire le scope est obligatoire.
- Contextes : 12 ×70 + second-order 60 ; DB 7 valeurs ~128-129.

## Anti-leak vs dataset-v1 + v2 (vérifié, pas seulement construit)

`validate_benchmark.py` compare aux 12 000 cas non-SFT de v1 (4 800) et
v2 (7 200) : **0 recouvrement** sur id, family_id, seed, endpoint,
param, observed brut et normalisé, input_hash recalculé, fingerprint
du scorer v2, et **0 cas partageant un 8-gramme de tokens** d'observed
avec v1/v2 (quasi-doublons paraphrasés). Le scorer v2 confirme avec
`--leak-check` sur les 6 fichiers train/eval/benchmark + `--strict`.

## Baselines (scorer v2, FP ×3)

Voir `reports/difficulty_report.md`.

| Baseline | Hard score | Label acc | Type acc | FP | Sur-affirm. | Refuge |
|---|---|---|---|---|---|---|
| toujours_positif | 33.0 | 33.3% | 6.7% | 300 | 300 | 0 |
| toujours_incertain | 53.33 | 33.3% | 33.3% | 0 | 0 | 600 |
| keyword | 38.74 | 34.3% | 30.2% | 294 | 280 | 17 |
| regles | 80.48 | 75.8% | 72.2% | 53 | 9 | 147 |
| gold_as_pred | 100.0 | 100.0% | 100.0% | 0 | 0 | 0 |

Toujours_positif et toujours_incertain s'effondrent, keyword reste
au niveau du hasard, les règles différentielles génériques plafonnent
loin du gold — un modèle ≤1,5B doit battre les règles sans exploser les FP.

## Usage

```bash
cd ~/workspace/sqli-1b/benchmark-v3
python3 generate_benchmark.py        # régénère gold + stats (déterministe)
python3 validate_benchmark.py        # équilibre + anti-leak, exit 0
python3 baselines.py                 # baselines + rapports de difficulté
python3 ../benchmark-v2/score_benchmark.py benchmark_900.jsonl PRED.jsonl \
    --out-json report.json --out-md report.md \
    --leak-check ../dataset-v1/train.jsonl --leak-check ../dataset-v1/eval.jsonl \
    --leak-check ../dataset-v1/benchmark.jsonl \
    --leak-check ../dataset-v2/train.jsonl --leak-check ../dataset-v2/eval.jsonl \
    --leak-check ../dataset-v2/benchmark.jsonl --strict
```
