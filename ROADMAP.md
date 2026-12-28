# Feuille de route

## Où on en est

Le modèle maîtrise son format et reconnaît très bien les cas qui
ressemblent à son entraînement. Son point faible est mesuré et connu :
dès que les cas sont formulés autrement, il passe à côté. Toute la suite
vise ce point.

## Prochaines étapes

1. **Formulations variées** — entraîner sur des cas présentés de façons
   très différentes (texte libre, listes, journaux, formats mélangés) pour
   que le modèle lise la preuve, pas la forme.
2. **Motifs de labos** — reprendre les situations des labos d'entraînement
   connus, réécrites en cas originaux, sans copier leurs contenus.
3. **Le juge** — un jeu de cas mis de côté dès le départ, jamais utilisé
   à l'entraînement, pour mesurer honnêtement si ça progresse.
4. **Test externe unique** — une seule passe sur un test gelé, résultat
   publié quel qu'il soit.
5. **Publication des fichiers** — les GGUF vérifiés, avec leurs scores
   mesurés, quand le modèle tiendra la route hors de ses habitudes.
6. **La famille** — d'autres petits modèles spécialisés, un par type de
   faille, pensés pour tourner ensemble en local.

## Améliorations du dépôt

- Tests automatiques à chaque modification.
- Installation et lancement simplifiés, une seule commande.
- Traçabilité : chaque score publié relié au code et au protocole qui
  l'ont produit.
