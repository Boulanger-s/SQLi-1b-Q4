# SQLi-1B — l'analyseur d'injection SQL qui tient dans 1,2 Go

**Un modèle de langage spécialisé, local et en français, qui lit des preuves
d'injection SQL et rend un verdict structuré. Pas un chatbot généraliste :
un scalpel.**

La plupart des outils d'analyse de sécurité exigent un cloud, une clé API et
l'envoi de vos preuves à un tiers. SQLi-1B fait l'inverse : 1,5 milliard de
paramètres, un fichier GGUF de moins de 1,2 Go, qui tourne sur un CPU
ordinaire, hors ligne, et répond toujours dans le même format lisible en
9 sections.

## Ce qu'il fait

À partir d'un cas d'observation (requête de contrôle, requête de test,
réponses observées), le modèle produit une analyse en français structurée :

1. **Verdict** — positif, négatif ou incertain
2. **Type** — union, boolean, error, time, second-order…
3. **Preuve décisive** — l'élément qui tranche, cité
4. **Raisonnement** — pourquoi cette preuve conclut, ou non
5. **Signaux trompeurs écartés** — les leurres présents dans le cas
6. **Impact potentiel** — ce que la faille permettrait, en labo
7. **Confiance** — et ce qui la ferait changer
8. **Prochaine vérification** — le test qui lèverait le doute
9. **Correctif** — la remédiation recommandée

Le format fixe rend les réponses comparables, scorables automatiquement et
intégrables à une chaîne d'outils, sans parsing fragile.

## Résultats mesurés

Évaluation interne sur 600 cas tenus à l'écart de l'entraînement
(200 positifs, 200 négatifs, 200 incertains) :

| Métrique | Score |
|---|---|
| Verdict exact | **600/600 (100 %)** |
| Type exact (cas positifs) | **200/200 (100 %)** |
| Format 9 sections | **600/600 (100 %)** |
| Faux positifs | **0/400** |

Ces chiffres sont réels et reproductibles avec le code de scoring du dépôt,
mais ils portent sur un jeu d'évaluation interne synthétique : ils prouvent
que le modèle maîtrise le format et la logique de preuve sur des cas
compacts et lisibles, pas encore une généralisation au terrain. Voir
« Limites » ci-dessous — c'est écrit franchement, pas en petits caractères.

## Formats disponibles

Quantifications GGUF produites et vérifiées (tailles et SHA256 contrôlés) :

| Format | Taille | Usage |
|---|---|---|
| Q4_K_M + imatrix | 0,99 Go | vitesse maximale, petites machines |
| Q5_K_M | 1,13 Go | équilibre qualité/taille |
| Q5_K_M + imatrix | 1,13 Go | recommandé |
| Q6 mixte + imatrix | 1,16 Go | qualité maximale sous 1,2 Go |

Compatible llama.cpp, LM Studio, Ollama et tout runtime GGUF. Aucune donnée
ne quitte la machine.

## Cas d'usage

- **Labos et CTF** : analyser des preuves d'injection dans un environnement
  d'entraînement, apprendre à distinguer preuve décisive et leurre.
- **Audit autorisé** : trier et documenter des observations recueillies dans
  un périmètre écrit et autorisé, avec un format de rapport constant.
- **Formation** : montrer, cas par cas, pourquoi un signal conclut ou non.
- **Recherche** : base de départ pour des micro-modèles spécialisés
  composables (un modèle étroit par classe de faille, routés par un
  orchestrateur déterministe).

## Limites, franchement

- Entraîné sur des cas synthétiques de labo au format compact : la
  généralisation à des journaux longs, bruités ou obfusqués n'est pas
  démontrée et fait l'objet des itérations en cours.
- Aucun benchmark externe public n'a encore été passé ; aucun classement
  comparatif n'est revendiqué.
- C'est un analyseur de preuves, pas un scanner : il ne lance aucune requête
  et ne remplace ni un test d'intrusion autorisé, ni le jugement humain.
- À utiliser uniquement sur des systèmes que vous possédez ou pour lesquels
  vous disposez d'une autorisation écrite.

## Dans ce dépôt

- `kernel-v30/`, `kernel-v28-opt2/` — scripts d'entraînement QLoRA
  (base Qwen2.5-1.5B-Instruct), garde-fous anti-collapse, checkpoints.
- `kernel-gguf-cpu/` — fusion de l'adapter et conversion GGUF sur CPU,
  imatrix incluse.
- `quantisation/` — pipeline et gates de quantification (taille, format,
  faux positifs).
- `benchmark-v2/` — scoring déterministe verdict/type/format/faux positifs.
- `variants/` — matrice des variantes d'entraînement comparées.
- `SPEC.md`, `MODEL_CARD.md` — spécification et carte du modèle.

Le modèle, les datasets et les réponses de référence des benchmarks ne sont
pas publiés dans ce dépôt.

## Feuille de route

- Jeu d'évaluation plus dur : types rééquilibrés, cas incertain contre
  négatif piégeux, preuves plus longues et bruitées mais lisibles.
- Confirmation sur benchmark externe gelé, en une seule passe.
- Famille de micro-modèles spécialisés par classe de faille.
