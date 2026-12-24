# Benchmark v6 — journal modèles (lab synthétique uniquement)

## Benchmark
- `benchmark-v6/benchmark_1800.jsonl` : 1800 cas, labels 600/600/600, types positifs 120x5, 6 formats bruts, 13 contextes (ORDER BY/LIMIT/JSON/header/cookie/second-order/LIKE/IN/search/filter/string/numeric/pagination), 7 DB, 30 pièges négatifs x20, 30 raisons incertain x20, 4 leurres cross-label/cas, confondeurs 5-7, incomplet+preuve partielle 100%.
- Anti-leak vérifié vs 56020 cas prior : 0 overlap id/family/seed/endpoint/param/observed/input_hash, 0 8-gramme partagé. SHA256 `c627159cceced5ab11d37b16cab049d86b52b6cd9efdaf6d21398c1817b5c5c6`.
- Scoring `benchmark-v2/score_benchmark.py --strict` : label/type/format/preuve, FP x3, positif sans preuve et incertain refuge pénalisés.
- Baselines mesurées : keyword label 47,9% FP 260 ; règles v5 transfert 45,7% FP 0 refuge 626 ; règles v6 adaptées 52,0% type 45,4% FP 0 refuge 642 ; gold calibration 100/100. Aucun score Opus affirmé sans test réel.
- Prompt packs inputs-only : `benchmark-v6/model-runs/prompt-packs-v6/` 72 lots de 25 + manifest SHA256, aucun label.
- Pilote stratifié 30 cas (10/label) : `benchmark-v6/model-runs/pilot30_gold.jsonl` + prompt.

## Modèles externes tentés sans contournement
- Pollinations Classic anonyme `openai-fast` (Nemotron 3.5 Lightning selon catalogue) : lots 10 rejetés 413 prompt >16000 caractères ; relance lots 9 : 402 limite gratuite 100/jour réseau atteinte (reset 00:00 UTC) et 413 sur lots >16000 caractères, aucun score obtenu, arrêt sans contournement.
- LLM7.io `XiaomiMiMo/MiMo-V2.6-Pro` : 401 Missing API key, abandonné sans clé.
- OVH AI Endpoints : déjà 429 sur 4 modèles plus tôt, non relancé pour respecter rate limits.
- Gemini Auto / Duck.ai GPT-6 Luna : 100% label sur benchmark v1 120 cas plus tôt, non testés v6 faute accès navigateur dans ce sous-agent ; lots v6 prêts pour parent navigateur.
- ChatGPT/Qwen/DeepSeek/Claude/Perplexity/HF Spaces : login/upload/refus documentés plus tôt sur v1, aucun contournement.
- Kaggle modèles : pas d'inférence API directe ; kernels bloqués compte trop nouveau, aucun entraînement v0.6 lancé à ce stade.

## SQLi-1B cible 100%
- Cible Célian : 100% label/type/format, FP 0 sur benchmark, entraînement uniquement train séparé, jamais benchmark/fuite.
- v0.5 mesuré eval day1 200 : format 99,0%, label 84,0%, type 73,5%, FP 13/76. Pas encore mesuré sur v6 (llama.cpp/transformers absents localement, Q4 présent).
- v0.6 : variantes v06-v12 prêtes dry-run, aucun entraînement lancé (Kaggle kernel too-new, Colab navigateur parent requis). 100% non atteint à ce stade, score réel v6 inconnu.
- Cycles requis : entraîner v12/dataset-v6 frtext extraction prioritaire -> eval séparé -> erreurs par famille -> dataset train v7 ciblé -> DPO anti-FP/refuge -> re-mesure benchmark v6 une fois par version, jamais tuner sur gold v6.

## Push
- Benchmark v6 déjà pushé Kaggle privé strict plus tôt (voir NIGHT_LOG 23:55).
- GitHub `Boulanger-s/SQLi-1b-Q4` : journal + manifest à pousser, gold benchmark non poussé en clair si repo public inconnu.
- Forfait Muse 23% au contrôle, limite arrêt 60%.
