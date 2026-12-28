<div align="center">

# SQLi-1B

### Le petit modèle local qui analyse les injections SQL, en français

**Il lit des preuves, il rend un verdict clair, toujours dans le même format.
Il tourne sur un ordinateur ordinaire, sans cloud, sans envoyer vos données
à personne.**

`1,5 milliard de paramètres` · `fichier de moins de 1,2 Go` · `100 % hors ligne`

</div>

---

## C'est quoi, ce projet ?

La plupart des IA sont énormes, généralistes, et vivent dans le cloud :
vos données partent chez un tiers, et les réponses changent de forme à
chaque fois.

SQLi-1B fait l'inverse. C'est un **petit modèle spécialisé dans une seule
tâche** : analyser des preuves d'injection SQL — la faille qui permet de
faire parler une base de données — et dire, preuves à l'appui, si la faille
est réelle ou non.

On lui donne un cas : une requête normale, une requête de test, et ce que
le site a répondu. Il répond toujours de la même façon, en français, en
**9 sections** :

1. **Verdict** — faille démontrée, réfutée, ou impossible à trancher
2. **Type** — union, boolean, error, time, second-order
3. **Preuve décisive** — l'élément qui tranche, cité
4. **Raisonnement** — pourquoi cette preuve conclut, ou non
5. **Signaux trompeurs écartés** — les leurres présents dans le cas
6. **Impact potentiel** — ce que la faille permettrait, en labo
7. **Confiance** — et ce qui la ferait changer
8. **Prochaine vérification** — le test qui lèverait le doute
9. **Correctif** — comment réparer

Toujours le même format : les réponses se comparent, se notent
automatiquement et s'intègrent facilement à d'autres outils.

## Ce qu'on a fait

- **Entraîné un modèle de 1,5 milliard de paramètres** (base
  Qwen2.5-1.5B-Instruct) sur des cas d'injection SQL de laboratoire :
  des cas positifs, des cas négatifs piégeux où le signal tentant est en
  fait réfuté, et des cas incertains où la bonne réponse est « on ne peut
  pas trancher ».
- **Compressé le modèle en fichier GGUF** de moins de 1,2 Go, le format
  qui tourne avec llama.cpp, LM Studio ou Ollama sur un CPU ordinaire.
- **Mesuré le modèle quatre fois, de quatre façons différentes**, et
  publié les quatre résultats — y compris les mauvais. C'est la règle du
  projet : on montre tout, on n'embellit rien.

## Les résultats, en toute honnêteté

| Test | Cas | Verdict juste | Type juste | Faux positifs |
|---|---:|---:|---:|---:|
| Nos cas d'entraînement, format habituel | 600 | **100 %** | **100 %** | **0** |
| Même style de cas, modèle compressé (GGUF Q6) | 90 | 92,2 % | 60 % | 1 |
| Labo TryHackMe, cas formulés autrement | 18 | 27,8 % | 10 % | 0 |
| Cas d'un autre jeu, jamais vu à l'entraînement | 200 | 33,5 % | 3,0 % | 0 |

**Ce que ça veut dire, simplement :**

- Sur des cas qui ressemblent à son entraînement, le modèle est excellent :
  verdict et type toujours justes, aucun faux positif sur 600 cas.
- La compression en GGUF garde l'essentiel du verdict (92,2 %) mais abîme
  la reconnaissance du type d'injection (60 %).
- Sur des cas formulés différemment, comme ceux d'un vrai labo
  d'entraînement, **le modèle ne suit pas encore** : il répond « négatif »
  par défaut et rate la plupart des failles. C'est mesuré, c'est écrit
  ici, et c'est exactement ce qu'on est en train de corriger.
- Le point constant partout : **il crie très rarement au loup**. Les faux
  positifs restent rares ou nuls dans les quatre tests.

Aucun test public externe n'a encore été passé, et le modèle n'a pas été
comparé à d'autres sur les mêmes cas : on ne prétend donc pas qu'il est
le meilleur. On montre où il en est, chiffres à l'appui.

## À quoi ça sert

- **S'entraîner en labo** : comprendre, cas par cas, ce qui prouve une
  injection SQL et ce qui n'est qu'un leurre.
- **Documenter un audit autorisé** : trier des observations recueillies
  dans un périmètre écrit et autorisé, avec des rapports toujours dans le
  même format.
- **Former** : montrer pourquoi un signal conclut, ou pourquoi il ne
  conclut pas.
- **Construire la suite** : SQLi-1B est le premier d'une famille de petits
  modèles spécialisés, un par type de faille, qui tourneront ensemble en
  local.

## Les fichiers du modèle

Quatre versions compressées ont été produites et vérifiées (taille et
empreinte SHA256 contrôlées). **Elles ne sont pas encore publiées.**

| Version | Taille | État |
|---|---:|---|
| Q4_K_M + imatrix | 0,99 Go | produite, non publiée, non testée |
| Q5_K_M | 1,13 Go | produite, non publiée, non testée |
| Q5_K_M + imatrix | 1,13 Go | produite, non publiée, non testée |
| Q6 mixte + imatrix | 1,16 Go | produite, non publiée, **la seule testée** |

Le modèle, les données d'entraînement et les réponses des tests ne sont
pas dans ce dépôt.

## Exemple de réponse

```text
1. Verdict : positif
2. Type : boolean
3. Preuve décisive : la réponse change de façon reproductible entre la
   condition vraie et la condition fausse, à requête par ailleurs identique.
4. Raisonnement : seule la valeur logique injectée change, et le contenu
   suit cette valeur : le paramètre est bien interprété en SQL.
5. Signaux trompeurs écartés : une lenteur ponctuelle, non reproductible,
   ne prouve rien.
6. Impact potentiel : en labo, lecture des données caractère par caractère.
7. Confiance : élevée. Elle chuterait si la différence disparaissait
   à la répétition.
8. Prochaine vérification : répéter la paire vrai/faux trois fois.
9. Correctif : requêtes paramétrées et compte applicatif en moindre privilège.
```

## Comment on l'a fait

- **Données** : des cas de laboratoire fabriqués pour l'entraînement,
  preuves lisibles présentées en paires (requête normale / requête de
  test), pièges volontaires, cas incertains assumés.
- **Entraînement** : ajustement léger du modèle de base (QLoRA), avec des
  garde-fous : petit test avant chaque gros entraînement, sauvegardes
  fréquentes, arrêt et analyse dès qu'un entraînement déraille.
- **Contrôles anti-triche** : avant chaque entraînement, on vérifie que
  les cas d'entraînement ne recouvrent pas les tests réservés. Les tests
  ne servent jamais à entraîner.
- **Compression** : conversion en GGUF avec calibration, puis contrôle de
  la taille, du format des réponses et des faux positifs avant d'annoncer
  le moindre score.

## Ce que ça va donner

La prochaine étape est claire : **apprendre au modèle à reconnaître les
failles quand elles sont formulées autrement** — formulations variées et
motifs tirés des labos d'entraînement connus, réécrits en cas originaux.
Le juge sera un jeu de cas mis de côté, jamais utilisé à l'entraînement.
Ensuite : test externe unique, publication des fichiers du modèle, et les
prochains petits modèles spécialisés de la famille.

Le détail est dans [`ROADMAP.md`](ROADMAP.md).

## Limites, franchement

- Le modèle reconnaît très bien les cas qui ressemblent à son
  entraînement, **beaucoup moins bien les autres** — les chiffres
  ci-dessus le montrent.
- C'est un **analyseur de preuves, pas un scanner** : il ne lance aucune
  requête, il lit ce qu'on lui donne.
- Il ne remplace ni un test d'intrusion autorisé, ni le jugement humain.
- À utiliser uniquement sur des systèmes que vous possédez ou pour
  lesquels vous avez une **autorisation écrite**.

## Dans ce dépôt

| Dossier | Contenu |
|---|---|
| `kernel-v30/`, `kernel-v28-opt2/` | Scripts d'entraînement |
| `kernel-gguf-cpu/` | Conversion du modèle en GGUF |
| `quantisation/` | Compression et contrôles qualité |
| `benchmark-v2/` | Notation automatique des réponses |
| `SPEC.md`, `MODEL_CARD.md` | Description du projet et du modèle |
| `ROADMAP.md`, `CONTRIBUTING.md` | La suite, et comment contribuer |

## Licence

Le code de ce dépôt est sous licence MIT (voir [`LICENSE`](LICENSE)).
Le modèle de base Qwen2.5-1.5B-Instruct garde sa propre licence.

---

<div align="center">

**SQLi-1B — petit modèle, verdict clair, chiffres honnêtes.**

</div>
