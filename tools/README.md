# SQLi-1B — outils intégrés (1.5B max, économe, aucun signup payant)

Décision du 2026-12-24 (nuit). Principe : on n'ajoute un outil que s'il
corrige un goulot mesuré (vitesse/VRAM, FP/refuge, taille GGUF, traçabilité)
sans compte payant ni serveur à maintenir. Tout tourne en local / Kaggle /
Colab gratuits ; les scripts ne pip-installent et ne téléchargent **rien**
sans flag explicite (`--install`), et chaque script a un `--dry-run` sans
GPU qui valide dataset/plan avant de brûler du quota.

## Décisions

| Outil | Décision | Pourquoi / limite |
|---|---|---|
| **Unsloth** | ✅ variante `train_unsloth.py` | 4-bit + LoRA + checkpointing optimisés : batch 16 @ seq 512 sur T4 vs 8 en transformers+bnb (`train_v1.py`). Même loss completion-only faite main, mêmes prédictions → comparable à v06-v09. Ne remplace pas `train_v1.py` : si Unsloth casse sur une image Kaggle, le chemin v1 reste. |
| **TRL DPO** | ✅ après SFT, `trl_dpo.py` | Paires chosen=gold / rejected=erreur réelle du SFT, classes FP > overclaim > refuge > FN > wrong_type > format. C'est l'outil exact pour les pénalités du scorer (FP x3, refuge). lr 5e-6, beta 0.1, 1 epoch, ref = adapter désactivé (pas de 2e modèle en VRAM). |
| **TRL GRPO** | ❌ pas maintenant | Rollouts + génération = quota GPU brûlé pour un signal que le DPO donne déjà étiqueté. À rouvrir seulement si DPO plafonne ET qu'il reste du quota GPU gratuit ; la récompense serait alors le scorer benchmark-v2. |
| **llama.cpp Q4/Q5/Q6/Q8** | ✅ `quant_compare.py` | La vitesse de déploiement se joue au quant, pas au SFT. Q4_K_M actuel : 986 Mo. Comparer taille / tok-s / score template sur le même échantillon gold avant de choisir ; Q5_K_M est souvent le sweet spot qualité/taille à 1.5B, à vérifier, pas à supposer. |
| **MLflow / DVC** | ❌ serveur ; ✅ `tracking.py` | Un `runs.jsonl` append-only + sha256 datasets/artefacts + résumé CSV donne 95 % de la valeur (quel run, quel dataset, quel score) pour 0 serveur, 0 signup, 0 dépendance. MLflow/DVC ne se justifient qu'en multi-machines/personnes. |
| **Kaggle MCP officiel** | ⚠️ pas branché, voir `KAGGLE_MCP.md` | Existe (`https://www.kaggle.com/mcp`, OAuth) mais le helper API actuel fait déjà le nécessaire en privé avec le token surrogate, sans nouvelle auth. |
| **Modal / Lightning / W&B** | ❌ | Signup/carte/quota à gérer ; Kaggle+Colab gratuits suffisent à 1.5B. Rouvrir seulement si les deux bloquent durablement. |

## Fichiers

- `train_unsloth.py` — SFT single-GPU compatible dataset-v2 (`train_sft.jsonl`,
  6000), garde base >1.5B refusée, `--predict` eval+benchmark, `--save-gguf`.
  Défaut sans `--train` = plan seul.
- `trl_dpo.py` — `make-pairs` (erreurs FP/refuge/… depuis prédictions, ou
  `--synthetic-from-gold` en amorce) puis `train` DPO après SFT.
  **Anti-fuite** : refus de fabriquer des paires depuis le benchmark ;
  préférer des prédictions sur train (eval utilisé en DPO = sélection
  contaminée, le benchmark reste alors la seule confirmation).
- `quant_compare.py` — Q4_K_M/Q5_K_M/Q6_K/Q8_0 : taille, sha256, tok/s
  (llama-cli), score template format/label/type/FP/refuge, rapport JSON+MD.
  `--f16` pour quantifier, `--gguf-dir` pour réutiliser l'existant.
- `tracking.py` — `log/list/summary`, importable (`log_run`), `runs.jsonl`
  local (concaténable entre Kaggle/Colab/local, run_id uniques).
- `KAGGLE_MCP.md` — note MCP officiel vs helper API actuel.
- `runs.jsonl` — journal des runs (créé au premier log).

## Enchaînement économe recommandé

1. SFT v07 (dataset-v2) via `train_unsloth.py --train --predict` sur le
   premier GPU gratuit dispo (Kaggle quand le compte n'est plus « too new »,
   sinon Colab). Comparer à v06/v07 transformers à gold égal.
2. Prédictions du SFT sur **train** → `trl_dpo.py make-pairs` → DPO 1 epoch
   seulement si FP+refuge > ~2 % sur eval ; sinon le SFT suffit, économiser.
3. Fusion → GGUF f16 → `quant_compare.py` Q4/Q5/Q6/Q8 sur 60-120 cas eval,
   choisir le plus petit quant sans perte label/FP, confirmer au scorer
   benchmark-v2 `--strict` sur eval complet, benchmark en confirmation unique.
4. Chaque étape logge dans `runs.jsonl` (dataset + artefact sha256).

## Vérification (2026-12-24)

`py_compile` OK sur les 4 scripts ; dry-runs OK : Unsloth sur dataset-v2
(6000 lignes, labels 2000/2000/2000, 750 steps @ batch 16 x 2 epochs, base 3B refusée),
DPO paires synthétiques + paires depuis prédictions fabriquées (classes
FP/refuge détectées, benchmark refusé), quant dry-run sur le Q4 existant
(986 Mo, estimations Q5/Q6/Q8), tracking log/list/summary sur fichier temp.
Aucun entraînement, aucune inférence, aucun téléchargement lancés ici.
