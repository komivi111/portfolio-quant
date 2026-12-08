# Assistant documentaire intelligent (RAG)

« Quelle est la VaR mensuelle du portefeuille régularisé ? » Pour répondre à cette question, il faut retrouver la bonne étude, lire le résultat, puis l’expliquer en citant le passage utilisé. Ce projet met en œuvre une génération augmentée par la recherche documentaire (*Retrieval-Augmented Generation*). Les documents sont consultés au moment de la question. Le générateur est Qwen2.5 3B, un modèle préentraîné exécuté localement avec Ollama.

## Première utilisation

Depuis ce dossier, avec Python 3.12 :

```bash
python -m pip install -r requirements.txt
python rag.py --sources "Quelle est la VaR mensuelle du portefeuille régularisé ?"
```

Cette commande permet de vérifier la recherche seule. Le premier passage renvoie à la ligne 13 du README de l’allocation et indique une VaR mensuelle historique à 95 % de 11,19 %.

Pour obtenir la réponse rédigée, installer [Ollama](https://ollama.com/download), lancer son service local (application Ollama ou `ollama serve` dans un terminal), puis exécuter :

```bash
ollama pull qwen2.5:3b
python rag.py "Quelle est la VaR mensuelle du portefeuille régularisé ?"
```

Le téléchargement initial nécessite Internet. Les questions et les passages sont ensuite adressés au service local sur le port 11434. Pour utiliser un autre modèle déjà installé, ajouter `--modele NOM`. La commande `python rag.py` ouvre une session avec des questions indépendantes. La commande `/fin` termine la session.

## De la question à la citation

1. **Découper le corpus.** Par défaut, le programme parcourt les README des autres projets numérotés. Il conserve le titre de section, le texte, le fichier et la ligne. Les longues lignes sont découpées par fenêtres de 120 mots avec un recouvrement de 20 mots. Pour interroger d’autres fichiers texte ou Markdown encodés en UTF-8, utiliser `python rag.py --documents chemin/vers/notes "Ta question"`.
2. **Retrouver le contexte.** Un premier index TF-IDF représente les mots et les paires de mots. Un second représente des suites de trois à cinq caractères pour mieux gérer certaines variantes orthographiques. Les vecteurs sont normalisés ; leur produit scalaire donne la similarité cosinus. Le score combine 70 % du premier indice et 30 % du second. Au plus quatre passages sont transmis. Si le meilleur score est inférieur à 0,14, l’assistant s’abstient avant tout appel au modèle.
3. **Générer une réponse.** Le programme envoie la question et les passages identifiés S1 à S4 à l’API locale de conversation. Il demande une sortie JSON contenant une phrase, un identifiant et une citation exacte pour chaque affirmation. Le modèle peut rendre une liste vide.
4. **Vérifier les citations.** Une source inconnue, une citation absente du contexte ou une réponse vide déclenchent l’abstention. Pour une réponse acceptée, l’affichage associe chaque phrase au chemin, à la ligne et à l’extrait justificatif. Un extrait authentique peut malgré tout être mal interprété. Cette vérification ne démontre pas la justesse sémantique de la synthèse.

L’index est construit en mémoire au lancement. Il convient à un petit corpus. Une paraphrase éloignée du vocabulaire des documents peut rester introuvable.

## Évaluation

```bash
python evaluer.py
python -m unittest -v
```

Sur les douze questions du [jeu annoté](evaluation.csv), neuf ont une source attendue. Le bon passage arrive **7 fois en première position** et **8 fois parmi les quatre proposés**. La question sur BM25 provoque une abstention malgré la présence d’un passage pertinent. Les trois questions hors sujet conduisent à une abstention. Ce petit jeu construit pour le projet mesure la recherche ; il ne mesure pas la qualité des phrases produites par Qwen.

Les cinq tests automatisés couvrent le découpage d’un document personnel, le contexte envoyé au générateur, la réponse accompagnée de sa source, les citations invalides et les abstentions. Le test de l’appel HTTP utilise une réponse simulée. Pour contrôler la génération réelle sur sa machine, exécuter la question de la première utilisation sans `--sources`, puis comparer chaque affirmation à la ligne citée. Une réponse valide à cette question doit conserver le chiffre de 11,19 %, le niveau de 95 % et l’horizon mensuel.

[Code](rag.py) · [Tests](test_rag.py) · [API de conversation Ollama](https://docs.ollama.com/api/chat) · [Sorties structurées](https://docs.ollama.com/capabilities/structured-outputs)
