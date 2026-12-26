# Collapse pilote v30 — analyse 2026-12-26 (mandat solo)

## Mesuré (éval interne 200, mêmes ids pour opt2)
- Pilote v30 COMPLETE : 500 steps, 31,91 s/step, complet estimé 26,6 h.
- Format 100 %, parse 100 %, label 33 %, type extraction 21,2 %, FP 134/134.
- 200/200 prédictions `positif`, type `error` 183/200. Loss 2,51 -> 0,002.
- decision_pilote.py : V28_OPT2.

## Causes
1. Sparse jamais actif : sparse_fallbacks=2000/2000 micro-batchs, erreur
   device (indices cpu vs cuda:1, device_map auto sur 2xT4). Repli dense
   seq1024 batch4, 12,14 Gio réservés, lenteur x3 vs estimation.
   Correctif v31 : indices sur le device des hidden states, ou device_map
   mono-GPU ; à tester au pilote, sparse_fallbacks doit valoir 0.
2. Prompts noyés : champ observed médiane 3 806 car. (v16) contre 55 car.
   (v0.5, label 84 %), prompt total médiane 4 434 car. contre 421.
   Tous les exemples tronqués à 1024 tokens en tranches uniformes.
   Réponses = 7 gabarits. Le modèle apprend format + gabarit, pas la preuve.
3. Données propres côté labels : verdict = label 48 000/48 000, équilibré.

## Suite mesurée
- Pilote v28-opt2 500 steps lancé 2026-12-26 14:40 (seq512 dense, shuffle,
  mêmes 200 ids) : isole curriculum/sparse/seq. Pas de run complet avant
  son label/FP.
- Si opt2 collapse aussi : pilote prompts compacts (observed réduit aux
  lignes décisives, cible prompt < 600 car. comme v0.5, seq512) avant tout
  run complet. Ne pas brûler 7,5 h sur un format qui collapse au pilote.
- Si opt2 label >= 86 % et FP contenu : run complet opt2, puis Q5+imatrix.
