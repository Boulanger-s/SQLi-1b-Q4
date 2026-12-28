# SQLi-1B

**Un micro-modèle de recherche, conçu pour lire des preuves d'injection SQL
et produire une analyse structurée en français — entièrement hors ligne.**

SQLi-1B vise une base open-weights de 1,5 milliard de paramètres au maximum,
une sortie en neuf sections fixes et des artefacts GGUF compatibles avec
llama.cpp, Ollama et LM Studio. Le projet ne fournit pas de scanner, ne lance
aucune requête et ne remplace pas un test d'intrusion autorisé.

> **État du projet :** laboratoire de fine-tuning et de reproductibilité, pas
> encore une distribution modèle prête pour la production. Les poids,
> datasets complets et réponses benchmark ne sont pas publiés dans ce dépôt.

## Ce qu'il produit

À partir d'une requête de contrôle, d'une requête de test et d'observations,
le modèle doit rendre :

1. Verdict : positif, négatif ou incertain
2. Famille d'injection
3. Preuve décisive
4. Raisonnement
5. Signaux trompeurs écartés
6. Impact potentiel
7. Confiance et conditions de changement
8. Prochaine vérification
9. Correctif recommandé

Le format stable rend les réponses comparables et permet un scoring
déterministe, tout en conservant une sortie lisible pour un humain.

## Résultats à interpréter correctement

Les résultats internes rapportés portent sur des cas synthétiques tenus à
l'écart de l'entraînement. Ils ne constituent pas un benchmark public ni une
preuve de généralisation sur des applications réelles.

| Résultat interne | Portée |
|---|---|
| Verdict exact : 600/600 | Évaluation synthétique |
| Type exact sur positifs : 200/200 | Sous-échantillon synthétique |
| Format neuf sections : 600/600 | Contrôle de structure |
| Faux positifs : 0/400 | Sur les négatifs + incertains du jeu interne |

Le benchmark externe unique reste une étape nécessaire avant toute
affirmation de performance terrain.

## Démarrer localement

```bash
# Scorer un benchmark
cd benchmark-v2
python3 score_benchmark.py GOLD.jsonl PREDICTIONS.jsonl \
  --out-json report.json --out-md report.md --strict

# Tests unitaires disponibles
python3 -m unittest discover -s benchmark-v2/tests -v
python3 test_decision_pilote.py
python3 kernel-v30/test_v30.py
python3 kernel-v28-opt2/test_v28_opt2.py
python3 kernel-gguf-cpu/test_kernel_gguf_cpu.py
python3 quantisation/test_quantisation.py
```

Certains tests nécessitent des datasets privés ou des artefacts GGUF absents
du dépôt. Ils passent alors en mode de vérification locale limitée.

## Architecture du dépôt

| Dossier | Responsabilité |
|---|---|
| `benchmark-v2/` | Scoring déterministe, rapports et garde-fous anti-leak |
| `docs/` | Génération et documentation des datasets/benchmarks |
| `variants/` | Expériences d'entraînement v06–v29 |
| `kernel-v30/` | Variante pilote principale et protocole A/B |
| `kernel-v28-opt2/` | Fallback dense corrigé pour comparaison |
| `quantisation/` | Estimation, fusion, calibration, GGUF et gates |
| `kernel-gguf-cpu/` | Fabrication GGUF autonome sur session CPU |
| `tools/` | Unsloth, DPO, quantification comparative et tracking |

## Protocole de décision

1. Séparer train, dev, évaluation et benchmark avant toute expérience.
2. Utiliser l'évaluation interne pour corriger le pipeline et calibrer.
3. Comparer les candidats pilote sur les mêmes cas et les mêmes seeds.
4. Lire les faux positifs avant le score global.
5. N'exécuter le benchmark externe gelé qu'une fois par version gagnante.
6. Quantifier seulement après le choix du modèle, jamais sur le benchmark.

Le script `decision_pilote.py` applique les critères de passage v30/v28-opt2
et classe le résultat en `V30_GAGNE`, `V28_OPT2`, `INCONCLUSIF` ou `BLOQUE`.

```bash
python3 decision_pilote.py meta_pilot.json \
  --meta-opt2 meta_pilot_opt2.json
```

## Limites et usage autorisé

- Aucun cas réel ou endpoint live n'est inclus dans les données.
- Les prompts synthétiques peuvent surestimer la robustesse au bruit réel.
- Le modèle classe des preuves : il ne détecte pas automatiquement un réseau,
  n'envoie aucune requête et ne remplace pas une validation humaine.
- Utiliser uniquement les analyses sur des systèmes possédés ou explicitement
  autorisés.

## Recommandations techniques

Ces améliorations sont prioritaires pour rendre le projet plus industriel :

1. **CI légère et reproductible** : publier un workflow qui exécute les tests
   CPU et compile tous les scripts, sans dépendre des datasets privés.
2. **Packager les modules Python** : remplacer les imports par chemin
   ad hoc par un package installable (`pyproject.toml`) et des CLI cohérentes.
3. **Typage minimal des métadonnées** : modèles Pydantic/dataclasses pour
   valider les champs `eval_scores`, les seuils et les métadonnées de run.
4. **Pipelines explicites** : ajouter une commande unique
   `sqli1b validate`, `train`, `evaluate`, `quantize` avec état résumé.
5. **Tests d'intégration séparés** : conserver les tests unitaires rapides;
   marquer les tests nécessitant GPU, datasets ou artefacts GGUF.
6. **Schéma de sortie versionné** : ajouter une version dans les prédictions
   et rejeter toute sortie sans les neuf sections attendues.
7. **Traçabilité des expériences** : exporter à chaque run les versions
   Python/torch/transformers/peft, le SHA256 des données et la configuration
   effective de décodage.
8. **Benchmark externe gelé** : ne jamais le transformer en set de réglage;
   conserver séparés les benchmarks de développement et de confirmation.

## Documentation détaillée

- [Spécification](SPEC.md)
- [Carte du modèle](MODEL_CARD.md)
- [Scoring et anti-leak](benchmark-v2/README.md)
- [Protocole pilote v30](kernel-v30/README.md)
- [Fallback v28-opt2](kernel-v28-opt2/README.md)
- [Quantification GGUF](quantisation/README.md)
