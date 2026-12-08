# Assistant documentaire

Une question revient en préparant un oral : « Dans quel projet se trouve ce résultat ? » Cet assistant cherche le passage pertinent dans les notes du portfolio, le restitue en français et indique le fichier et la ligne. Le moteur de recherche est écrit en Python standard. Il fonctionne hors ligne après téléchargement du dépôt.

## Essayer

Depuis ce dossier, avec Python 3.12 :

```bash
python assistant.py "Quelle est la VaR mensuelle et le recul maximal ?"
python assistant.py
```

La première commande retrouve le paragraphe de l’allocation qui donne la VaR de 11,19 % et le recul maximal de 63,55 %. La seconde ouvre une session interactive. Tapez `/projets` pour afficher les dossiers, `/projet 02-markowitz` pour restreindre les questions à cette étude, `/tout` pour élargir la recherche et `/fin` pour quitter.

## Du document à la réponse

Au démarrage, le programme lit les README des dossiers numérotés. Chaque paragraphe des sections scientifiques constitue un passage avec son chemin et son numéro de ligne. Les accents, la casse et les mots fréquents sont normalisés. L’index mémorise la fréquence des termes et la longueur de chaque passage. Il est recalculé au lancement pour tenir compte des modifications des notes.

Le classement suit BM25. Pour un terme apparaissant dans df passages sur N, son poids est log(1 + (N − df + 0,5)/(df + 0,5)). Un terme rare comme « SLSQP » aide davantage à identifier un passage qu’un terme présent partout. Dans un passage de longueur L où ce terme apparaît f fois, le poids est multiplié par 2,2f / [f + 1,2(0,25 + 0,75L/L moyen)]. Les contributions des différents termes de la question sont additionnées.

Le moteur impose un recouvrement minimal et un score de 1,8 pour répondre. Ces seuils sont des heuristiques. La réponse est un extrait exact ; la référence permet au lecteur de contrôler si cet extrait répond bien à sa question. Le système ne génère pas de texte libre et n’utilise aucune API de modèle de langage.

## Évaluation

```bash
python evaluer.py
```

Les annotations de [evaluation.csv](evaluation.csv) désignent un passage attendu ou une abstention. Sur huit questions documentées, sept renvoient le passage attendu. Les quatre questions hors sujet conduisent à une abstention. Pour la question sur le choc dans GARCH, le moteur retourne les résultats alors que l’équation attendue figure dans la formulation. Des mots communs ne garantissent donc pas la bonne relation mathématique.

Ce jeu manuel sert à vérifier des comportements précis. Une évaluation plus large demanderait des questions rédigées par d’autres lecteurs, des paraphrases et davantage de questions hors sujet contenant du vocabulaire financier. Les annotations de ligne sont à actualiser si les documents de référence changent.
