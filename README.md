# Komivi Kolodja · Mathématiques appliquées

Je m’intéresse à la finance quantitative. Ce carnet rassemble des projets de calcul numérique, de statistique et d’apprentissage en Python.

## [Valorisation d’options](01-options/)

Combien de précision gagne-t-on en simulant deux trajectoires opposées ? Le prix de Black–Scholes sert de référence pour mesurer l’erreur de Monte-Carlo. Le notebook étend ensuite la comparaison aux options asiatiques. [Lire le notebook](01-options/analyse.ipynb)

## [Allocation sous contraintes](02-markowitz/)

Sur cinq actions, une estimation plus stable de la covariance améliore le ratio de Sharpe du portefeuille de variance minimale. L’équipondération garde pourtant l’avantage sur la période étudiée. [Examiner le backtest](02-markowitz/analyse.ipynb)

## [Volatilité mensuelle du S&P 500](03-volatilite/)

GARCH ou gradient boosting ? Sur les mêmes mois de test, le classement change selon la façon de mesurer l’erreur de prévision. [Comparer les prévisions](03-volatilite/analyse.ipynb)

## [Régression logistique en NumPy](04-logistique/)

Un gradient peut être mal codé même si le modèle produit des prédictions plausibles. Une différence finie permet ici de vérifier chaque dérivée avant d’examiner la convergence. [Suivre le calcul](04-logistique/analyse.ipynb)

## [Assistant documentaire](05-assistant-ia/)

Retrouver une formule ou un résultat dans les notes du portfolio à partir d’une question en français. Le moteur classe les passages, cite leur emplacement et peut s’abstenir. [Essayer l’assistant](05-assistant-ia/README.md)

## [Assistant documentaire intelligent (RAG)](06-assistant-rag/)

Comment produire une réponse en français à partir de passages vérifiables ? Un moteur de recherche sélectionne le contexte, un modèle local rédige la réponse et le programme contrôle chaque citation. [Tester le RAG](06-assistant-rag/README.md)
