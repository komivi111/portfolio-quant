# Que gagne-t-on à simuler deux trajectoires opposées ?

## Problématique
Comparer trois calls de strike 105 sur un actif coté 100. Le premier dépend du cours final, les deux autres de la moyenne géométrique ou arithmétique de douze fixings mensuels. Le spot initial est exclu des moyennes.

## Formulation
Avec $d_1=[\log(S/K)+(r-q+\sigma^2/2)T]/(\sigma\sqrt T)$ et $d_2=d_1-\sigma\sqrt T$, le prix européen est $C=Se^{-qT}\Phi(d_1)-Ke^{-rT}\Phi(d_2)$. Ses sensibilités sont $\Delta=e^{-qT}\Phi(d_1)$, $\Gamma=e^{-qT}\phi(d_1)/(S\sigma\sqrt T)$ et $\nu=Se^{-qT}\phi(d_1)\sqrt T$.

Pour les $m$ fixings, le logarithme de la moyenne géométrique est normal, de moyenne $a=\log S+(r-q-\sigma^2/2)T(m+1)/(2m)$ et de variance $b=\sigma^2T(m+1)(2m+1)/(6m^2)$. Avec $z=(a-\log K)/\sqrt b$, le call vaut $e^{-rT}[e^{a+b/2}\Phi(z+\sqrt b)-K\Phi(z)]$.

## Méthodologie
Taux 3 %, dividende continu 1 %, volatilité 25 %, échéance un an. Les incréments lognormaux exacts évitent une erreur de discrétisation entre fixings. Comparaison à budget égal sur 48 répétitions indépendantes par méthode et par taille. Le calcul antithétique associe un vecteur normal à son opposé. Les différences finies vérifient les trois dérivées analytiques.

## Résultats et limites
Le prix européen de référence est 8,6124. Delta vaut 0,4989, gamma 0,01580 et vega 0,3950 par point de volatilité. À 1 024 trajectoires, la RMSE européenne passe de 0,526 à 0,291. À 16 384 trajectoires, les deux RMSE sont proches (0,121 et 0,120). La pente théorique en $1/\sqrt N$ décrit un ordre de grandeur et les RMSE empiriques fluctuent sur 48 répétitions. Le prix arithmétique est estimé par simulation seule, d’où les cellules RMSE vides pour ce contrat.

![Résultats numériques de l’étude](figure.png)

[Notebook](analyse.ipynb) · [Code](model.py) · [Résultats CSV](resultats.csv)

## Exécution

Depuis ce dossier, avec Python 3.12 :

```bash
python -m pip install -r requirements.txt
python model.py
```

La commande régénère le tableau de résultats et la figure dans ce dossier.
