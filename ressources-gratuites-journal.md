# Journal — ressources de calcul gratuites

Chasse quotidienne 12:00 Europe/Paris (demandée 2026-12-25). Priorité : sans carte, utilisable depuis la France, entraînement/scoring 1,5B. Ne pas répéter : voir gpu-gratuits-2026-12-25.md, gpu-gratuits-sans-carte-passe2.md, cpu-gratuits-sans-carte.md.

## 2026-12-26

### Nouveau / actionnable

1. **AceCloud — ~200 $ de crédits GPU, sans carte annoncée, MAIS fenêtre de 7 jours** (pas dans les docs du 25)
   - Source officielle relue le 2026-12-26 : https://acecloud.ai/cloud/gpu/nvidia-l40s/ et https://acecloud.ai/faqs/
   - Offre : ₹20 000 (Inde) ou **200 $ comptes internationaux**, ajoutés à la **première commande** après inscription, **valables 7 jours à partir de la création du compte** (la FAQ générale dit 30 jours : contradiction officielle, planifier sur 7). FAQ : « no credit card requirement to claim ».
   - GPU : L40S 48 Go à 1,87 $/h en horaire à Noida/Mumbai (Inde) → ~107 h de L40S pour 200 $, très au-delà du besoin QLoRA 1,5B. Atlanta = mensuel seulement. L4/A100/H100 aussi au catalogue.
   - Pièges : **KYC obligatoire** avant lancement, délai KYC inconnu qui mange la fenêtre de 7 jours ; données hébergées en Inde ; éligibilité réelle d'un compte FR non testée (aucun compte créé) ; volumes/IP facturés après arrêt GPU tant que non supprimés ; montant exact à confirmer dans la console après 1re commande.
   - Usage mandat solo avant 2026-12-30 : SEULEMENT si Célian valide l'inscription+KYC lui-même et accepte l'hébergement Inde pour un dataset labo. Ne s'inscrire qu'une fois le script prêt à lancer (fenêtre 7 j dès création). Exporter adapter+hash hors AceCloud dès la fin, supprimer instance+volumes.
   - Classement : plus gros crédit sans carte trouvé à ce jour, mais KYC + Inde + 7 j = à décider, pas automatique.

2. **Kaggle — quota GPU reset ce matin** : reset hebdo samedi 00:00 UTC (01:00 Paris), donc ~30 h T4×2 fraîches aujourd'hui 2026-12-26, jusqu'au samedi 2027-01-02. File GPU décembre rapportée >2 000 places / attentes longues sur le forum : lancer tôt, Save & Run All, checkpoints 250-500 steps. Source recoupement daté 2026-12-25 : https://fastero.com/blog/kaggle-gpu

3. **Daytona — 200 $ de compute CPU sans carte, GPU EXCLU** (pas dans cpu-gratuits du 25)
   - Sandboxes CPU : max 4 vCPU / 8 Go / 10 Go disque par sandbox (Tier 1 email vérifié), ~0,33 $/h en max → ~600 h. Crédits gratuits **non utilisables sur GPU sandboxes** (plusieurs recoupements datés 2026-12-21/24 lisant la pricing officielle).
   - Usage : scoring/abliteration CPU d'appoint, inférieur à Kaggle CPU (30 Go RAM). Pas prioritaire.

### Impasses vérifiées (ne pas retenter)

- **Ultralytics Platform** : 5 $ (email perso) / 25 $ (email pro), sans carte, crédits sans expiration — doc officielle https://docs.ultralytics.com/platform/account/billing — mais entraînement **YOLO uniquement**, aucun script custom/Qwen. Inutile SQLi-1B.
- **FranceVPS (fra-vps.com) Education** : annonce 600 €/an étudiant FR + GPU L4 0,40 €/h. Aucune mention légale/SIRET retrouvée, partenariats universitaires non vérifiables, aucun avis indépendant. **Douteux : ne pas y envoyer dataset/modèle privés ni email institutionnel sans vérification d'identité de la société d'abord.**
- **Lightning AI** : crédits gratuits retirés de la page pricing entre le 7 et le 14 décembre 2026 ; Free = CPU Studio seul (restart 4 h). Confirme le flou noté le 25 : ne plus compter dessus pour GPU.
- **EuroHPC Playground** : toujours ouvert, accès 2 jours ouvrés, 1-3 mois, mais PME/startups uniquement ; plusieurs systèmes saturés (MareNostrum5 ACC, MeluXina, Discoverer, Jupiter Booster indisponibles). Inchangé, inéligible sans structure.
- Inférence seule écartée ce jour : AI21 10 $/7 j, Infercom 5 €, Fireworks entraînement gratuit jusqu'au 7 janv. sur 2 modèles imposés seulement.

### Inchangé depuis le 25
Kaggle reste le plan principal sans carte ; AMD Developer Cloud (100 $, ROCm, candidature) le filet ; Nebius 25 $ spot ; Modal/OVHcloud meilleurs avec carte. Aucun compte créé, aucun paiement.

### Décision Célian 2026-12-26 12:02
AceCloud abandonné : KYC particulier = DigiLocker (identité indienne Aadhaar), entreprise = GST, plus paiement Razorpay 1,18 ₹ dans le guide officiel ; aucun parcours passeport étranger documenté. Ne pas créer de compte, ne pas reproposer sans changement officiel.
