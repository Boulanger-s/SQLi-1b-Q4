# SQLi-1B — dataset v1 dur (lab synthétique uniquement)

Généré le 2026-12-24 (Europe/Paris). Aucune donnée réelle, aucun payload
d'extraction : descriptions abstraites de sondes non destructives en paires
(probe/contrôle), endpoints fictifs `*.lab.example.local`, arrêt dès signal
confirmé. Objectif : classification + format fixe, pas exploitation.

## Contenu

| Fichier | Cas | Rôle |
|---|---:|---|
| `train.jsonl` / `train_sft.jsonl` | 3600 | entraînement (seed 1101) |
| `eval.jsonl` / `eval_sft.jsonl` | 600 | évaluation (seed 2202) |
| `benchmark.jsonl` / `benchmark_sft.jsonl` | 600 | benchmark tenu à l'écart (seed 3303) |
| `generate_dataset.py` | — | générateur déterministe (régénération identique vérifiée par sha256) |
| `validate_dataset.py` | — | validation indépendante (schéma, équilibres, anti-leak) |
| `stats.json` | — | distributions complètes + contrôles leak |
| `MANIFEST.sha256` | — | empreintes des JSONL + stats |

## Schéma

Entrée (6 clés) : `endpoint, method, param, context, db_suspected, observed`.
`observed` décrit 3–4 signaux : surface, contrôle, reproductibilité,
confondeur éventuel — le verdict se lit dans le contrôle, pas dans la surface.

Sortie fixe (6 clés, ordre imposé) : `hypothese` (`"<label>: <type>"`), `type`,
`test`, `resultat_attendu`, `interpretation`, `prochaine_etape`.
SFT = mêmes cas en `messages` system/user/assistant (user = entrée JSON,
assistant = sortie JSON).

Métadonnées par enregistrement : `id, split, family_id, motif_id, seed, label,
type, context, db, hard, contradictory, input_hash` (sha256 de l'entrée).

## Distributions (vérifiées par `validate_dataset.py`, exit 0)

- **Labels parfaitement équilibrés** : train 1200/1200/1200
  (positif/négatif/incertain) ; eval et benchmark 200/200/200.
- **Types** : positifs répartis à égalité sur `error, boolean, time, union,
  second-order` (train 240 chacun ; eval/benchmark 40 chacun) ;
  négatif → `aucun`, incertain → `incertain`.
- **Contextes (13)** : numeric, string, LIKE, ORDER BY, LIMIT, IN, JSON,
  header, cookie, second-order, search, filter, pagination — round-robin
  mélangé (train ≈263–270 chacun, second-order 398 car 60 % des cas
  second-order y sont rattachés ; eval/benchmark ≈41–47, second-order 68/65).
- **DB (7)** : MySQL, PostgreSQL, SQL Server, Oracle, SQLite, MariaDB, inconnu
  — quasi uniformes (train ≈510–516 ; eval/benchmark ≈83–87), messages
  d'erreur spécifiques par DB.
- **Cas durs** : tous les négatifs sont des hard negatives (403 WAF, 400/422
  validation, bornage, liste blanche, signature cookie, échappement LIKE,
  schéma JSON, index de recherche, rate-limit…) ; tous les incertains portent
  des signaux contradictoires (contrôle qui partage l'effet, non-reproductible,
  cache/session/charge confondus, déploiement concomitant…) ; ~80 % des
  positifs portent aussi un confondeur que le contrôle écarte.
  Totaux `hard` : train 3364/3600, eval 556/600, benchmark 560/600.
  `contradictory` : 2164 / 356 / 360.

## Anti-leak (séparation stricte)

- **Seeds disjoints** : 1101 / 2202 / 3303 + seed unique par enregistrement.
- **Motifs/familles disjoints** : un motif = combinaison concrète d'axes de
  signaux (signal × surface × contrôle × confondeur). Toutes les combinaisons
  sont énumérées, mélangées (seed maître 20261224) puis partitionnées
  6:1:1 entre splits. Familles distinctes : train 2384, eval 396,
  benchmark 395 — **aucun `family_id` partagé**.
- **Vocabulaires disjoints** : endpoints et noms de paramètres propres à
  chaque split ; plages numériques (ids, délais, tailles) disjointes ;
  formulations de sortie (`test`, `resultat_attendu`, `interpretation`,
  `prochaine_etape`) partitionnées par split.
- **Vérifié à 0 recouvrement** pour les 3 paires de splits, sur : hash
  d'entrée (recalculé par le validateur), `family_id`, seed, texte `observed`
  brut **et normalisé** (paramètre et nombres retirés, anti quasi-doublon),
  endpoint, paramètre. Unicité intra-split : 3600/600/600 hash distincts.

Partagés entre splits (axes du problème, pas des fuites) : labels, types,
contextes, DB, et le vocabulaire élémentaire des phrases de signaux — ce sont
les **combinaisons** (motifs) qui sont disjointes.

## Usage

```bash
python3 generate_dataset.py    # régénère tout, déterministe
python3 validate_dataset.py    # rapport JSON, exit 0 si OK
```

## Limites honnêtes

Dataset compositionnel templatisé : il enseigne le format, la lecture du
contrôle et le refus de conclure sur signal confondu. Un score élevé prouve
ces compétences sur motifs tenus à l'écart, pas la généralisation au réel.
La suite reste le cycle benchmark → erreurs → cas durs ciblés → réentraînement.
Ne pas mélanger eval/benchmark dans le train : leur valeur est d'être étanches.
