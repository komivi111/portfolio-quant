from pathlib import Path
from math import exp, sqrt, log, pi
from statistics import NormalDist
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def bsm(s: float, k: float, r: float, q: float, vol: float, t: float) -> np.ndarray:
    """Prix d'un call, delta, gamma et vega par unité de volatilité."""
    scale = vol * sqrt(t)
    d1 = (log(s/k) + (r-q+vol**2/2)*t) / scale
    d2 = d1 - scale
    discount = exp(-q*t)
    density = exp(-d1*d1/2)/sqrt(2*pi)
    cdf = NormalDist().cdf
    return np.array([s*discount*cdf(d1)-k*exp(-r*t)*cdf(d2), discount*cdf(d1),
                     discount*density/(s*scale), s*discount*density*sqrt(t)])


def run() -> tuple:
    s, k, r, q, vol, t, m = 100, 105, .03, .01, .25, 1, 12
    price, delta, gamma, vega = bsm(s,k,r,q,vol,t)
    h = .01
    up, down = [bsm(s+shift,k,r,q,vol,t)[0] for shift in (h,-h)]
    np.testing.assert_allclose([(up-down)/(2*h),(up-2*price+down)/h**2,
                                (bsm(s,k,r,q,vol+h/100,t)[0]-bsm(s,k,r,q,vol-h/100,t)[0])/(2*h/100)],
                               [delta,gamma,vega],rtol=2e-6)
    mean_log = log(s)+(r-q-vol**2/2)*t*(m+1)/(2*m)
    var_log = vol**2*t*(m+1)*(2*m+1)/(6*m*m)
    z = (mean_log-log(k))/sqrt(var_log)
    geom = exp(-r*t)*(exp(mean_log+var_log/2)*NormalDist().cdf(z+sqrt(var_log))-k*NormalDist().cdf(z))
    rng = np.random.default_rng(17)
    rows = []
    for n in [256,1024,4096,16384]:
        for repeat in range(48):
            for method in ['Direct','Antithétique']:
                shocks = rng.normal(size=(n if method=='Direct' else n//2,m))
                if method=='Antithétique':
                    shocks = np.vstack([shocks,-shocks])
                path = s*np.exp(np.cumsum((r-q-vol**2/2)*t/m+vol*sqrt(t/m)*shocks,axis=1))
                for name, underlying, ref in [('Européenne',path[:,-1],price),
                    ('Asiatique géométrique',np.exp(np.log(path).mean(axis=1)),geom),
                    ('Asiatique arithmétique',path.mean(axis=1),np.nan)]:
                    estimate = exp(-r*t)*np.maximum(underlying-k,0).mean()
                    rows.append((n,method,name,estimate,(estimate-ref)**2))
    df = pd.DataFrame(rows,columns=['N','Méthode','Contrat','Prix','MSE'])
    result = df.groupby(['N','Méthode','Contrat']).mean().reset_index()
    result['RMSE'] = np.sqrt(result.pop('MSE'))
    fig, ax = plt.subplots()
    for label, group in result[result.Contrat=='Européenne'].groupby('Méthode'):
        ax.loglog(group.N,group.RMSE,'o-',label=label)
    ax.loglog(group.N,group.RMSE.iloc[0]*np.sqrt(group.N.iloc[0]/group.N),'k:',label='Pente −1/2')
    ax.set(xlabel='Nombre de trajectoires',ylabel='RMSE du prix européen')
    ax.legend()
    return result, fig


if __name__ == "__main__":
    table, figure = run()
    table.to_csv(Path(__file__).with_name("resultats.csv"), index=False)
    figure.savefig(Path(__file__).with_name("figure.png"), bbox_inches="tight", dpi=130)
    print(table.to_string(index=False))
