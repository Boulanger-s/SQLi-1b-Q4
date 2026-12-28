# Carte du modèle — SQLi-1B

## En une phrase

SQLi-1B est un petit modèle local, en français, qui lit des preuves
d'injection SQL de laboratoire et rend un verdict structuré en 9 sections :
faille démontrée, réfutée, ou impossible à trancher.

## L'essentiel

| | |
|---|---|
| Modèle de base | Qwen2.5-1.5B-Instruct (1,5 milliard de paramètres) |
| Entraînement | Ajustement léger (QLoRA) sur cas de laboratoire |
| Langue | Français |
| Format de réponse | 9 sections, toujours les mêmes |
| Fichiers | GGUF de 0,99 à 1,16 Go, produits et vérifiés, **non publiés** |
| Fonctionnement | Local, hors ligne, CPU ordinaire (llama.cpp, LM Studio, Ollama) |

## Résultats mesurés

Quatre tests, tous publiés, bons et mauvais :

| Test | Cas | Verdict juste | Type juste | Faux positifs |
|---|---:|---:|---:|---:|
| Cas au format d'entraînement | 600 | 100 % | 100 % | 0 |
| Modèle compressé GGUF Q6 | 90 | 92,2 % | 60 % | 1 |
| Labo TryHackMe, autre formulation | 18 | 27,8 % | 10 % | 0 |
| Autre jeu de cas, jamais entraîné | 200 | 33,5 % | 3,0 % | 0 |

En résumé : excellent sur les cas qui ressemblent à son entraînement,
faible dès que la formulation change, et très rarement de faux positifs.
Aucun test public externe passé, aucune comparaison à d'autres modèles :
aucune supériorité n'est revendiquée.

## Pour quoi l'utiliser

- S'entraîner et apprendre en laboratoire.
- Documenter des observations d'un audit autorisé, dans un format constant.
- Former, en montrant cas par cas ce qui prouve une faille.

## Pour quoi ne pas l'utiliser

- Scanner ou attaquer un système : le modèle ne lance aucune requête.
- Remplacer un test d'intrusion autorisé ou le jugement humain.
- Tout usage sans autorisation écrite sur le système concerné.

## Limites connues

- Reconnaît mal les cas formulés différemment de son entraînement ;
  il répond alors « négatif » par défaut.
- La compression GGUF dégrade la reconnaissance du type d'injection.
- Entraîné sur des cas de laboratoire fabriqués, pas sur du trafic réel.
