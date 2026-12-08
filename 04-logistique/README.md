# Vérifier le gradient d’une régression logistique

## Problématique
Peut-on retrouver une probabilité de classe à partir de variables corrélées et vérifier numériquement chaque étape de l’optimisation ?

## Formulation
Avec $p_i=1/(1+e^{-x_i^\top w})$, le coût est la moyenne de $\log(1+e^{x_i^\top w})-y_ix_i^\top w$ augmentée de $\lambda\|w_{1:}\|_2^2/2$. Le gradient vaut $X^\top(p-y)/n+\lambda(0,w_{1:})$. La constante reste libre. La descente utilise un pas $1/L$, où $L=\|X\|_2^2/(4n)+\lambda$ borne la courbure.

## Méthodologie
Quatre variables simulées dont une presque colinéaire à la première. Les étiquettes sont tirées suivant une loi de Bernoulli logistique. Sur 1 500 exemples, les 1 000 premiers servent à standardiser et à apprendre, les 500 autres à mesurer la généralisation. La pénalité est fixée à 0,03. Le code vérifie la décroissance du coût et compare le gradient à une différence centrée pour chaque coefficient. La boucle s’arrête lorsque la norme du gradient descend sous $10^{-8}$.

## Résultats et limites
Sur le test, la log-loss descend de 0,673 pour la fréquence de classe apprise à 0,503 pour la régression. L’exactitude atteint 75,8 %. Le mécanisme générateur est logistique, une situation favorable au modèle. La colinéarité rend l’interprétation individuelle des coefficients plus fragile que celle de leur combinaison.

![Résultats numériques de l’étude](figure.png)

[Notebook](analyse.ipynb) · [Code](model.py) · [Résultats CSV](resultats.csv)

## Exécution

Depuis ce dossier, avec Python 3.12 :

```bash
python -m pip install -r requirements.txt
python model.py
```

La commande régénère le tableau de résultats et la figure dans ce dossier.
