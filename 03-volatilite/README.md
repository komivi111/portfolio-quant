# Prévoir la variance mensuelle du S&P 500

## Problématique
Le carré du prochain rendement est observable et très bruité. Une dynamique de variance persistante et un modèle non linéaire donnent-ils les mêmes prévisions ?

## Formulation
Les rendements logarithmiques sont exprimés en pourcentage. Sous une moyenne conditionnelle nulle, GARCH utilise $h_t=\omega+\alpha r_{t-1}^2+\beta h_{t-1}$. On minimise la moyenne de $\log h_t+r_t^2/h_t$ avec $\omega>0$, $\alpha,\beta\geq0$ et $\alpha+\beta\leq0{,}999$. Le boosting ajuste 50 arbres de profondeur un sur les carrés retardés et leurs moyennes sur trois et douze mois.

## Méthodologie
Sur les 180 premiers rendements, la régression ADF inclut une constante et un retard des différences. Une simulation de 2 000 marches aléatoires gaussiennes donne un seuil empirique à 5 %. Les ACF et PACF sont calculées sur les carrés, la PACF par régression sur les retards intermédiaires. Les paramètres des deux modèles sont réestimés tous les douze mois sur une fenêtre croissante. Les prédictions mensuelles utilisent les observations disponibles à la fin du mois précédent.

## Résultats et limites
ADF vaut −9,48 pour un seuil simulé de −2,83, ce qui conduit à rejeter la racine unitaire dans cette spécification. L’excès de kurtosis vaut 1,04 et l’autocorrélation des carrés au premier retard seulement 0,076. Le regroupement de volatilité est discret à cette fréquence. Sur 208 mois de test, GARCH arrive premier en QLIKE (3,776), suivi du boosting (3,791). Le classement s’inverse en RMSE sur la variance (34,41 contre 34,27). GARCH impose une persistance interprétable. Le boosting peut apprendre des seuils, avec peu d’exemples de crises pour les estimer. Le faible écart et l’absence de test de différence de performance limitent le classement.

![Résultats numériques de l’étude](figure.png)

[Notebook](analyse.ipynb) · [Code](model.py) · [Résultats CSV](resultats.csv)

## Exécution

Depuis ce dossier, avec Python 3.12 :

```bash
python -m pip install -r requirements.txt
python model.py
```

La commande régénère le tableau de résultats et la figure dans ce dossier.

Le fichier local contient les observations mensuelles de janvier 1990 à mai 2022. [Source des cours Yahoo Finance distribués avec Matplotlib](https://github.com/matplotlib/matplotlib/blob/v3.10.8/lib/matplotlib/mpl-data/sample_data/Stocks.csv)
