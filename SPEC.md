# SQLi-1B — spécification

- Base : modèle open-weights de 1,5 milliard de paramètres maximum
  (Qwen2.5-1.5B-Instruct), fine-tuning QLoRA.
- Sortie : texte libre en français, structuré en 9 sections fixes
  (verdict, type, preuve décisive, raisonnement, signaux écartés, impact,
  confiance, prochaine vérification, correctif).
- Contexte cible : 16k tokens en priorité, puis 8k, 4k, 2k.
- Quantification : Q6 > Q5 > Q4, fichier final de 1,2 Go maximum,
  vitesse d'inférence CPU maximale.
- Cibles qualité : faux positifs vers 0 %, verdict exact ≥ 98 % sur
  évaluation tenue à l'écart.
- Priorité : détection des injections permettant l'extraction de données
  (preuve de labo ou périmètre autorisé), autres types couverts.
- Sources de données : cas synthétiques, labos réécrits, motifs de
  writeups publics réécrits — uniquement des sources légales, aucun
  endpoint réel, aucune donnée réelle.
- Publication : poids, datasets complets et GGUF ne sont pas livrés dans ce
  dépôt tant que les gates de reproductibilité et de distribution ne sont pas
  satisfaits.
