# Diagnostic effondrement pilote v30 (2026-12-26) et correctif v30.1

Faits mesurés : 500 steps, 8 000 exemples, loss 2,515 → 0,00185,
format 100 %, label 33 % (66/200), FP 134/134, prédictions 200/200
positif (183 error, 15 second-order, 1 time, 1 boolean),
sparse_fallbacks 2000/2000 micro-batchs, 31,91 s/step.

## Cause principale prouvée : curriculum en phases pures

`curriculum_order` v30 concaténait `prio[:20 %] + incertains +
prio[20 %]`. Simulation exacte (subset stratifié 8 000 + seed 42) :
steps 1-100 positif/négatif, steps 101-267 **100 % incertain**
(2 667 exemples), steps 268-500 positif/négatif **sans aucun
incertain**. Les spikes de loss aux steps 120 (1,615) et 280 (0,143)
sont exactement les transitions de phase. Oubli catastrophique
séquentiel (sampler séquentiel) : le modèle final n'a pas vu
d'incertain depuis 233 steps et tranche tout en positif.

## Pourquoi loss quasi nulle malgré tout

- 7 gabarits de réponse uniques pour 48 000 exemples (1 par
  label/type). La loss moyenne sur ~123 tokens supervisés est
  dominée par les tokens de gabarit déterministes ; elle ne mesure
  presque pas la discrimination du verdict.
- Phase incertain pure : prédire toujours le même gabarit donne
  loss 0,0003 (steps 160-260) sans rien discriminer.
- Réponses positif plus longues (525-590 car.) que négatif (430) :
  part token-pondérée positif ~56 % en phase finale, attracteur
  greedy positif/error à l'éval.

## Hypothèses écartées par les preuves

- Masque loss : encode vérifié, réponse intacte, format 100 %.
- Mismatch prompt train/éval : user train == json.dumps(input)
  48 000/48 000, même system, même troncature (budget 864 éval vs
  ~901 train).
- Sparse : fallback dense 2000/2000 à cause device_map="auto" sur
  T4x2 (indices cuda:1) ; la loss dense de repli est correcte, donc
  cause de la lenteur (31,91 s/step), pas de l'effondrement.
- LR 2e-5 : identique v28-opt2, amplifie l'oubli de phase mais
  n'explique pas seul un effondrement mono-label.
- Troncature uniforme seq1024 : affaiblit la preuve (prompts cappés,
  len médiane = max = 1024), facteur aggravant, pas cause unique :
  v28-opt2 seq512 tronque encore plus.

## Correctif v30.1 implémenté (tests à sec, rien lancé)

1. Curriculum entrelacé : phase A 20 % enrichie (positif 45 % /
   négatif 35 % / incertain 20 %), phase B reste exact, entrelacement
   par déficit. Vérifié sur le subset pilote réel : part minimale
   d'un label par fenêtre de 320 = 20,0 %, aucune fenêtre mono-label.
   Tri par longueur supprimé (risque de re-ségrégation).
2. Mono-GPU épinglé : CUDA_VISIBLE_DEVICES=0 avant torch (script +
   en-têtes générés), device_map={"": 0}, assert device_count == 1.
3. Sparse sur le bon device : labels/mask → hidden.device, cibles →
   logits.device ; fallback persistant > 20 micro-batchs = arrêt
   propre pour ne pas brûler le quota en dense lent.
4. Garde anti-effondrement : éval rapide greedy 30 cas internes
   stratifiés tous les 100 steps (8 tokens, verdict seul), arrêt +
   sauvegarde si part max ≥ 90 % ou label_acc < 40 % à partir du
   step 200 ; historique dans meta (guard_history).
5. LR inchangé 2e-5 : isoler l'effet curriculum dans la comparaison
   avec v28-opt2, la garde borne le risque.

Tests : test_v30.py 67 checks OK (dont régression fenêtres
mono-label, décision de garde, mono-GPU, devices sparse),
py_compile OK, dry-run pilote OK, pilote/full régénérés.

## Pilote v30.1 après v28-opt2 ?

Oui, un pilote court vaut le quota SI v28-opt2 ne s'effondre pas :
v30.1 corrige la cause prouvée et le mono-GPU doit ramener le
s/step très sous 31,91 (sparse réel seq1024). Pilote 500 steps
seulement, garde active, décision sur mêmes 200 cas d'éval interne.
Si v28-opt2 s'effondre aussi, le problème est dans les données/
gabarits et aucun pilote v30.1 ne doit partir avant correction data.
