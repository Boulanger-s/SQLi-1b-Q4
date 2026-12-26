# Kernel Kaggle CPU — fabrication GGUF SQLi-1B

Préparé le 2026-12-26 en attendant la sortie de l'adapter pilote v30.
**Rien n'est poussé ni lancé.** But : dès que l'adapter pilote est
récupéré, fabriquer le GGUF sur une session Kaggle **CPU** (4 cœurs,
~30 Go RAM, 12 h), en parallèle du run complet GPU, sans toucher au
quota GPU.

## Fichiers

- `kernel_gguf_cpu.py` — script autonome, sans arguments, prêt à pousser
  en kernel Kaggle privé. Découverte automatique des entrées sous
  `/kaggle/input`, sorties dans `/kaggle/working`.
- `test_kernel_gguf_cpu.py` — 27 checks à sec, tous verts le 2026-12-26
  (garde de temps, découverte, manifest/hash, tailles, anti-benchmark).

## Entrées requises (dataset privé à créer au moment venu)

Créer un dataset privé `azertyqwertyyyyyyy/sqli-1b-gguf-inputs`
contenant :

```
adapter-pilot/adapter_model.safetensors
adapter-pilot/adapter_config.json
calibration_lab.txt        # copie de ../quantisation/calibration_lab.txt
```

Le corpus est train uniquement (600 cas stratifiés, sha256
`0f26ff9b…d4` vérifié par le kernel, avertissement si différent).
Aucun eval, aucun benchmark : le choix du quant se fera après, sur
éval interne (gates de `../quantisation/README.md`).

## Ordre des étapes dans le kernel

Chaque artefact est sauvegardé dès produit, avec SHA256 et taille dans
`manifest_gguf.json` réécrit après chaque étape ; durées journalisées
par étape, échecs inclus.

0. Copie de l'adapter d'entrée + hash (sécurise avant tout).
1. Install : `peft`/`gguf`/`sentencepiece` si absents, clone llama.cpp,
   build CPU de `llama-quantize`, `llama-imatrix`, `llama-cli`.
2. Fusion LoRA → `Qwen/Qwen2.5-1.5B-Instruct` bf16 (CPU, ~3,09 Go),
   hash des safetensors.
3. Conversion GGUF bf16, hash, suppression du dossier HF fusionné.
4. **Q5_K_M sans imatrix** (~1,125 Go) : filet de sécurité rapide,
   un GGUF utilisable existe avant la longue calibration.
5. Imatrix 256 chunks sur le corpus, si la garde de temps l'autorise.
6. **Q5_K_M + imatrix** : candidat principal.
7. Q6 mixte + imatrix (~1,160 Go) puis Q4_K_M + imatrix (~0,986 Go),
   seulement si le temps restant le permet.

## Garde de temps et budget

Session 12 h, `MAX_HOURS=10.5` par défaut, réserve d'export 15 min.
Chaque étape optionnelle n'est lancée que si son estimation prudente
tient dans le restant. Budget prudent total (install 15 min, merge
30 min, convert 15 min, imatrix borne haute 3 h, 2 quantize 30 min,
réserve 15 min) : **~4,75 h**, très sous la session. Si l'imatrix ne
tient pas, elle est sautée proprement et le Q5 sans imatrix reste le
livrable. Variables d'environnement optionnelles : `MAX_HOURS`,
`IMATRIX_CHUNKS` (réduire à 128 si le temps presse), `THREADS`.

## Commande de lancement exacte (à n'exécuter qu'après récupération
## et vérification de l'adapter pilote)

```bash
python3 ~/workspace/custom-connectors/custom.kaggle/bin/kaggle_kernel.py kernel-push \
  --slug azertyqwertyyyyyyy/sqli-1b-gguf-cpu \
  --title "sqli 1b gguf cpu" \
  --code ~/workspace/sqli-1b/kernel-gguf-cpu/kernel_gguf_cpu.py \
  --kernel-type script \
  --dataset azertyqwertyyyyyyy/sqli-1b-gguf-inputs \
  --internet --confirm-private
```

Pas de `--gpu` : session CPU, quota GPU intact pour le run complet.
Dry-run de cette commande validé le 2026-12-26 : privé, `enableGpu:
false`, internet, dataset attaché. Contrôle statut ~10 min après
lancement, puis récupération des GGUF + `manifest_gguf.json`,
vérification tailles/SHA256 avant tout usage.

## Ce qui est testé / non testé (honnête)

Testé localement : syntaxe, 27 checks (garde de temps, découverte des
entrées sur fausse arborescence, manifest incrémental, hash, tailles
estimées ≤1,2 Go, budget total, absence de référence benchmark),
dry-run du payload Kaggle.
Non testé : le chemin réel Kaggle CPU (présence de cmake/torch/
transformers, temps de build llama.cpp, durée imatrix CPU réelle
1-3 h estimée non mesurée, fusion bf16 en RAM). Le premier lancement
est donc aussi le test ; l'adapter copié et le Q5 sans imatrix
arrivent tôt, donc un échec tardif ne fait pas tout perdre.
