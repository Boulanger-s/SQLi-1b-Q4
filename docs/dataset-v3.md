# SQLi-1B — dataset v3 (cycle 4, lab synthétique uniquement)

Généré le 2026-12-24/25 (Europe/Paris). Aucune donnée réelle, aucun payload
d'extraction : sondes abstraites non destructives en paires sonde/témoin,
endpoints fictifs `*.v3d.lab.example.local`, arrêt dès signal confirmé.
Base visée ≤1,5B : classification + format fixe, pas exploitation.

## Pourquoi v3 : cibler les échecs mesurés de la baseline règles (benchmark-v3)

Agrégats seulement, aucun cas du benchmark repris (anti-leak ci-dessous) :

| Échec règles sur benchmark-v3 | Réponse dataset-v3 |
|---|---|
| positif→incertain 117/300 (second-order 30/60, boolean/time 25/60) : refuge malgré preuve partielle décisive | positifs 100 % incomplets + leurre, mais série entrelacée décisive explicite ; répondre incertain y est une erreur |
| négatif→positif 53/300, littéral échappé 30/30, WAF/erreur générique/validation 9/30 chacun | 10 pièges négatifs dont `litteral_double`, `waf_lexique`, `erreur_partagee`, `validation_format`, contrôle innocent explicite |
| incertain tronqué 15/30 classé à tort | 10 raisons d'incertain dont `tronque_avant_verdict` : pièce décisive réellement absente, leurre présent mais non tranchant |
| leurres cross-label ~70 %, confondeurs 2-4, formats bruts | 100 % leurre cross-label scopé (voisin / essai isolé non reproduit / note remplacée / autre session), position variable, 2-4 confondeurs, formats log/JSON/headers bruts ~1/3 chacun |

## Contenu

| Fichier | Cas | Rôle |
|---|---:|---|
| `train.jsonl` / `train_sft.jsonl` | 9000 | entraînement (seed 7703) |
| `eval.jsonl` / `eval_sft.jsonl` | 600 | évaluation (seed 8804) |
| `benchmark.jsonl` / `benchmark_sft.jsonl` | 600 | benchmark tenu à l'écart (seed 9905) |
| `generate_dataset.py` | — | générateur déterministe (régénération sha256 identique vérifiée) |
| `validate_dataset.py` | — | validation indépendante + anti-leak vs v1/v2/benchmark-v3 |
| `stats.json` / `MANIFEST.sha256` | — | distributions, contrôles leak intra, empreintes |

Labels 3000/3000/3000 train, 200/200/200 eval/benchmark ; types positifs
égaux (600 train, 40 eval/benchmark) ; 10 pièges négatifs et 10 raisons
d'incertain (300 train, 20 eval/benchmark chacun) ; 13 contextes, 7 DB
quasi uniformes ; incomplet + preuve partielle 100 %.

Schéma identique v1/v2 : entrée 6 clés (`endpoint, method, param, context,
db_suspected, observed`), sortie fixe 6 clés (`hypothese, type, test,
resultat_attendu, interpretation, prochaine_etape`), SFT `messages`
system/user/assistant. Métadonnées en plus : `format, incomplete,
partial_evidence, confounders, leurre_label, absent`.

## Anti-leak (0 recouvrement vérifié, pas seulement construit)

Motifs (surface × effet × contrôle × leurre × absent × confondeurs ×
format × ordre) échantillonnés sans remise puis partitionnés entre splits ;
vocabulaires endpoint/param, plages numériques, seeds et formulations de
sortie disjoints par split et nouveaux vs v1/v2/benchmark-v3.
`validate_dataset.py` (exit 0) vérifie 0 recouvrement sur les 3 paires de
splits v3 **et** chaque split v3 vs dataset-v1 (4800), dataset-v2 (7200)
et benchmark-v3 (900), sur : id, hash d'entrée recalculé, `family_id`,
seed, `observed` brut et normalisé, endpoint, paramètre — plus **0 cas
partageant un 8-gramme de tokens** d'observed avec v1/v2/benchmark-v3.
Unicité intra-split complète (hash, family, observed normalisé :
9000/600/600). Aucun label en clair dans `observed`.

## Usage

```bash
python3 generate_dataset.py
python3 validate_dataset.py   # JSON, exit 0 si OK (inclut anti-leak vs ../dataset-v1, ../dataset-v2, ../benchmark-v3)
```

## Limites honnêtes

Compositionnel templatisé : enseigne lecture du scope du leurre, série
décisive sous incomplet, refus du refuge incertain quand la série tranche
et refus de conclure quand la pièce décisive manque. Score élevé = ces
compétences sur motifs tenus à l'écart, pas généralisation au réel.
Ne pas mélanger eval/benchmark au train ; ne jamais entraîner sur
benchmark-v3 (gold gelé, un run par version de modèle).
