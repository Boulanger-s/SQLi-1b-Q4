# SQLi-1B — dataset v2 dur (lab synthétique uniquement)

Généré le 2026-12-24 (Europe/Paris), cycle 2. Aucune donnée réelle, aucun
payload d'extraction : sondes abstraites non destructives en paires
(probe/contrôle), endpoints fictifs `*.v2.lab.example.local`, arrêt dès signal
confirmé. Base visée ≤1.5B : classification + format fixe, pas exploitation.

## Contenu
| Fichier | Cas | Rôle |
|---|---:|---|
| `train.jsonl` / `train_sft.jsonl` | 6000 | entraînement (seed 4404) |
| `eval.jsonl` / `eval_sft.jsonl` | 600 | évaluation (seed 5505) |
| `benchmark.jsonl` / `benchmark_sft.jsonl` | 600 | benchmark tenu à l'écart (seed 6606) |
| `generate_dataset.py` | — | générateur déterministe (régénération sha256 identique vérifiée) |
| `validate_dataset.py` | — | validation indépendante + anti-leak vs v1 |
| `stats.json` / `MANIFEST.sha256` | — | distributions, contrôles leak, empreintes |

## Schéma
Entrée (6 clés) : `endpoint, method, param, context, db_suspected, observed`.
Sortie fixe (6 clés, ordre imposé) : `hypothese` (`"<label>: <type>"`), `type`,
`test`, `resultat_attendu`, `interpretation`, `prochaine_etape`.
SFT = `messages` system/user/assistant (user = entrée JSON, assistant = sortie JSON).
Métadonnées : `id, split, family_id, motif_id, seed, label, type, context, db,
hard, contradictory, style, noise_level, trap_or_reason, input_hash`.

## Plus dur que v1
- **100 % hard + 100 % contradictory** (v1 : ~93 % / ~60 %) : chaque cas porte
  une surface qui pousse vers l'autre verdict + un confondeur ; seul le
  contrôle tranche.
- **5 styles** quasi uniformes : paraphrase bruitée, log brut partiel/tronqué,
  télégraphique, note avec typos, mixte EN/FR. `noise_level` 0/1/2,
  ~74 % de cas bruités/typos (déterministes, toujours visibles).
- **Hard negatives pièges FP** (8 pièges × 250 train) : WAF 403, validation
  422, cache mimant boolean, jitter mimant time, pagination mimant union,
  second-order périmé, échappement LIKE, signature cookie — surface suspecte,
  contrôle innocent.
- **Incertain non-refuge** (6 raisons) : contrôle partagé, non-reproductible,
  confondant actif, log partiel, signal sous bruit, accès partiel. Les
  pos/neg portent aussi une surface incertaine mais un contrôle décisif :
  répondre incertain y est une erreur, pas une prudence.
- Labels 2000/2000/2000 train, 200/200/200 eval/benchmark ; types positifs
  égaux (400 train, 40 eval/benchmark) ; 13 contextes, 7 DB quasi uniformes.

## Anti-leak (0 recouvrement vérifié)
Motifs (surface × effet × contrôle × confondeur × contradiction × style ×
bruit) échantillonnés sans remise puis partitionnés 10:1:1 ; vocabulaires
endpoint/param, plages numériques, seeds et formulations de sortie disjoints
par split. `validate_dataset.py` (exit 0) vérifie 0 recouvrement sur les
3 paires de splits v2 **et** chaque split v2 vs les 4800 cas v1, sur :
hash d'entrée recalculé, `family_id`, seed, `observed` brut et normalisé
(param/nombres retirés), endpoint, paramètre. Unicité intra-split complète
(hash, family, observed normalisé : 6000/600/600).

## Usage
```bash
python3 generate_dataset.py
python3 validate_dataset.py   # JSON, exit 0 si OK (inclut contrôle vs ../dataset-v1)
```

## Limites honnêtes
Compositionnel templatisé : enseigne format, lecture du contrôle sous bruit,
refus du refuge incertain. Score élevé = ces compétences sur motifs tenus à
l'écart, pas généralisation au réel. Ne pas mélanger eval/benchmark au train.
