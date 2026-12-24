# Benchmark v7+ bounty motifs — 2026-12-25
Lab synthétique uniquement. Rapports publics = inspiration motifs, réécriture complète, aucun endpoint/donnée/copie/payload réel.
## Sources consultées (licence: contenu tiers, non redistribué; seuls motifs génériques réécrits)
- HackerOne disclosed: https://hackerone.com/reports/3778282 (LIKE boolean/time), 3257171 (JSON), 3578842 (legacy time), 1626226 (XPath error), 419017 (form/500)
- Bugcrowd writeup public via search + bugbounty.wiki index: blind time, second-order stored, ORDER BY sort, header, escape-mode motifs
- PortSwigger Academy: https://portswigger.net/web-security/sql-injection (boolean/time/OAST/second-order définitions)
## Artefacts
- dataset-bounty-train/train.jsonl 3000 + eval 300, sha train 7eb522539b00452f34a7c1f261d21d31617ffd2dbfdd9958863de949f3a166ac
- benchmark-v7-bounty/benchmark_900.jsonl 900 labels 300/300/300, sha 2a71dcc29a2d24989fa7e0e6d0699afb45819d369c1ee5bbe0693dcf06c66c23
- benchmark-v8-bounty/benchmark_900.jsonl 900 implicite leurres autre tenant, sha 705978fd960283cf14313846f2cc8e2575be98fb71de63d281c4b0750f05f769
- Anti-leak v7-bounty vs 101927 ids prior: 0 id, 0 observed exact. Train/eval/bench seeds/familles distincts.
- Pilotes 30 prêts v7/v8 bounty pour navigateur parent Gemini/Duck.ai.
## Modèles externes réels
- Gemini Auto v6 pilote: 30/30 label/type FP0 (parent) => trop facile, durcissement v7/v8.
- LLM7 gpt-oss:20b/turbo: 429 quota gratuit atteint, arrêt.
- OVH Mistral-Small-3.2-24B: 429 rate limit, arrêt.
- Pollinations/OVH antérieurs: limites atteintes, non contournées.
- Aucun score 0% affirmé: benchmark valide ne peut pas garantir 0% sans truquer/ambiguïté; cible = échec mesuré croissant.
## SQLi-1B
100% non atteint/non mesuré v7/v8 bounty; entraînement uniquement dataset-bounty-train + dataset-v7 séparés, jamais benchmark.
Forfait 24% au départ, limite 60%.
