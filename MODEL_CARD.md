# Carte du modèle — SQLi-1B

## Description

Micro-modèle spécialisé dans l'analyse de preuves d'injection SQL.
Fine-tuning QLoRA d'une base open-weights de 1,5 milliard de paramètres
(Qwen2.5-1.5B-Instruct), entraîné sur des cas synthétiques de labo en
français. Sortie structurée en 9 sections fixes.

## Usage prévu

Analyse de cas d'observation (contrôle/test/réponses) en labo, CTF,
formation, ou audit dans un périmètre écrit et autorisé. Le modèle ne
lance aucune requête réseau.

## Résultats mesurés

Évaluation interne, 600 cas tenus à l'écart (200/200/200 par verdict) :
verdict exact 100 %, type exact 100 % sur les positifs, format 100 %,
faux positifs 0/400.

## Limites

- Jeu d'évaluation interne synthétique au format compact : généralisation
  à des cas longs, bruités ou obfusqués non démontrée.
- Aucun benchmark externe public passé à ce stade.
- Ne remplace ni un test d'intrusion autorisé ni le jugement humain.

## Formats

GGUF Q4_K_M, Q5_K_M (± imatrix) et Q6 mixte, tous sous 1,2 Go,
compatibles llama.cpp / LM Studio / Ollama.

## Disponibilité des artefacts

Les poids entraînés, les datasets complets, les calques LoRA et les fichiers
GGUF ne sont pas publiés dans ce dépôt. Le dépôt contient les scripts,
mini-fixtures, gardes de qualité et protocoles nécessaires pour reproduire
les expériences dans un environnement doté des données privées correspondantes.
