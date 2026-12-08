# La covariance régularisée améliore-t-elle le portefeuille réalisé ?

## Problématique
Comparer une règle équipondérée et deux portefeuilles de variance minimale sur IBM, Apple, Microsoft, Xerox et Adobe. L’univers constitué rétrospectivement privilégie des entreprises technologiques ayant traversé toute la période.

## Formulation
Minimiser $w^\top\hat\Sigma w$ sous $\sum_iw_i=1$ et $0\leq w_i\leq0{,}6$. Pour la frontière efficiente, ajouter $w^\top\hat\mu=m$. Ledoit-Wolf estime l’intensité du retrait de la covariance empirique vers une matrice identité multipliée par la variance moyenne.

## Méthodologie
Le solveur SLSQP utilise le gradient $2\hat\Sigma w$. Chaque mois, les 60 rendements simples précédents déterminent les poids. Le rendement suivant sert uniquement à l’évaluation et à la dérive des poids. Le coût vaut 10 points de base par unité de demi-rotation. La figure trace la frontière sur la dernière fenêtre. Le tableau mesure les performances hors échantillon de portefeuilles de variance minimale, sans objectif de rendement imposé.

## Résultats et limites
Le Sharpe annualisé net (taux sans risque fixé à zéro) passe de 0,662 pour la covariance empirique à 0,729 avec Ledoit-Wolf. L’équipondération atteint 0,792. La VaR historique mensuelle à 95 % du portefeuille régularisé vaut 11,19 % et son recul maximal 63,55 %. La concentration sectorielle, la sélection des survivants et le coût uniforme limitent la portée de cette comparaison.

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
