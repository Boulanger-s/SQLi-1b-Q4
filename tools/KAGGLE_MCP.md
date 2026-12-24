# Kaggle MCP officiel vs helper API actuel — note 2026-12-24

## Ce qui existe

- **MCP officiel Kaggle** : serveur distant hébergé par Kaggle à
  `https://www.kaggle.com/mcp` (docs : kaggle.com/docs/mcp), transport HTTP,
  auth **OAuth 2.0** (flux navigateur), outils datasets/notebooks/modèles/
  compétitions, dont sauvegarde+exécution de notebook (`save_notebook` avec
  `is_private`, `enable_gpu`, sources de données). Aucun frais documenté.
  Vérifié par recherche web le 2026-12-24 (docs + revues tierces) ; **non
  branché ni testé ici** : Muse n'a pas de client MCP Kaggle configuré dans
  cette session, et l'OAuth demanderait une action navigateur de Célian.
- Il existe aussi des MCP communautaires locaux (stdio, token API), écartés :
  dépendance tierce + token brut à gérer, aucun gain sur le helper actuel.

## Ce qu'on a déjà (et qui marche)

`~/workspace/custom-connectors/custom.kaggle/bin/kaggle_kernel.py`, via le
token surrogate `custom.kaggle` (jamais exposé, requêtes kaggle.com
seulement, redirections refusées, URLs signées redactées) :
`whoami`, `datasets`, `dataset-status/files`, `kernels`, `kernel-status`,
`kernel-output(-download)`, `kernel-push` (`--dry-run`, `--confirm-private`,
`isPrivate` forcé, GPU T4), `probe`. Vérifié en lecture + uploads privés
réels (v0.5, dataset-v1/v2, variants, benchmark-v3). Le seul blocage actuel
— « account too new to run notebooks » — est côté compte Kaggle, le MCP
officiel ne le contournerait pas (même compte, même politique).

## Décision

**Garder le helper API.** Raisons : déjà vérifié de bout en bout sur nos
datasets privés, zéro nouvelle auth/signup, contrôle explicite du privé
(`--confirm-private`) là où un `save_notebook` MCP mal paramétré peut
publier, et aucun coût token supplémentaire (appels directs vs tours MCP).

**Rouvrir le MCP officiel si** : (1) le helper casse sur un changement d'API
Kaggle, (2) un besoin apparaît que l'API helper ne couvre pas (modèles
Kaggle, compétitions), ou (3) Muse gagne un connecteur Kaggle MCP natif
avec OAuth déjà fait. Dans ce cas, tester d'abord en lecture seule
(liste datasets) et vérifier `is_private=true` sur un notebook jetable
avant tout push de code/dataset SQLi-1B.
