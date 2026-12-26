# Abliteration Qwen2.5-1.5B-Instruct — préparation Colab

Base de SQLi-1B, lab. Rien n'a été lancé : script + notebook prêts à
exécuter sur Colab (T4 de préférence, fallback CPU lent mais faisable).

## Fichiers
- `abliterate_qwen.py` — script autonome (stdlib + torch/transformers
  importés à l'exécution, `--help` et `--print-kaggle` sans GPU).
- `abliteration_colab.ipynb` — notebook séquencé : install, upload du
  script, paramètres, lancement, vérification export/hash, téléchargement.

## Ordre imposé par le script (mémoire Colab)
1. Chargement unique du modèle (fp16 GPU / fp32 CPU).
2. Éval **avant** (refus générique, cohérence FR, format lab).
3. Direction de refus par contraste d'activations (dernier token,
   couche configurable), libération mémoire.
4. Orthogonalisation `W -= alpha * r(rᵀW)` sur `o_proj`/`down_proj`
   des couches choisies (embeddings optionnels, risqués).
5. **Export immédiat** poids + tokenizer + `MANIFEST.sha256.json` + zip,
   avant l'éval après et avant tout GGUF : si le runtime meurt, les
   poids survivent dans le zip téléchargé.
6. Éval **après**, rapport comparatif dans `rapport_abliteration.json`.
7. GGUF Q5_K_M/Q4_K_M optionnel (`--gguf`), seulement après export.

## Paramètres à choisir (Célian)
- `--coefficient` : force, défaut 1.0. Essayer 0.7 / 1.0 / 1.2 et
  comparer refus vs format/cohérence. Trop fort = modèle incohérent.
- `--couche-debut-frac` / `--couche-fin-frac` : défaut 0.4 → 1.0.
  Restreindre si la qualité chute.
- `--couche-direction-frac` : défaut 0.6, couche de lecture de la
  direction.
- `--inclure-embeddings` : non par défaut, plus destructeur.
- `--prompts-file` : JSON `{"refus": [...], "benins": [...]}` apparié
  pour remplacer les 8 paires génériques par défaut (plus de paires =
  direction plus stable ; garder des prompts abstraits/non opérationnels).
- `--gguf` : conversion dans Colab ou plus tard en local depuis l'export.

## Push Kaggle privé
Aucun token dans Colab ni dans le notebook. Télécharger le zip,
vérifier le SHA256, puis uploader en dataset privé depuis la machine
de l'opérateur avec le helper Kaggle existant du workspace
(`abliterate_qwen.py --print-kaggle` réaffiche la marche à suivre).
Vérifier status ready + absence de listing public avant le SFT.

## Risques qualité (honnête)
- Direction estimée sur 8 paires par défaut : bruitée. Élargir les
  prompts de contraste avant de conclure quoi que ce soit.
- Ablitérer **avant** le SFT SQLi, jamais après : après, ça dégrade
  format 99 % / label / types déjà entraînés.
- Baisse du taux de refus ≠ modèle meilleur : juger sur refus +
  cohérence FR + format + ensuite label/FP/type du SFT, pas sur le
  seul refus.
- Éval refus par mots-clés : indicative, petits échantillons.
- Q5/Q4 après abliteration : re-mesurer sur le GGUF lui-même,
  gate habituelle (label −0,5 pt max, FP +0).
