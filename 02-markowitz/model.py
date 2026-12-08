from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


def weights(cov: np.ndarray, mu: np.ndarray, target: float | None = None) -> np.ndarray:
    n = len(mu)
    constraints = [dict(type='eq',fun=lambda w: w.sum()-1)]
    if target is not None:
        constraints.append(dict(type='eq',fun=lambda w: w@mu-target))
    fit = minimize(lambda w: w@cov@w, np.full(n,1/n), jac=lambda w: 2*cov@w,
                   bounds=[(0,.60)]*n, constraints=constraints, method='SLSQP',
                   options={'ftol':1e-12,'maxiter':500})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def run() -> tuple:
    prices = pd.read_csv(Path(__file__).with_name("prices.csv"),index_col=0)
    returns = prices.pct_change().dropna()
    data = returns.to_numpy()
    fig, ax = plt.subplots()
    rows = []
    for method in ['Équipondéré','Empirique','Ledoit-Wolf']:
        w = np.ones(data.shape[1])/data.shape[1]
        net = []
        for i in range(60,len(data)):
            history = data[i-60:i]
            if method=='Équipondéré':
                target = np.ones(len(w))/len(w)
            else:
                cov = np.cov(history.T) if method=='Empirique' else LedoitWolf().fit(history).covariance_
                target = weights(cov,history.mean(axis=0))
            turnover = abs(w-target).sum()/2
            gross = target@data[i]
            net.append((1-.001*turnover)*(1+gross)-1)
            w = target*(1+data[i])/(1+gross)
        wealth = np.r_[1,np.cumprod(1+np.array(net))]
        rows.append([method,np.sqrt(12)*np.mean(net)/np.std(net,ddof=1),
                     np.quantile(-np.array(net),.95),min(wealth/np.maximum.accumulate(wealth)-1)])
        if method!='Équipondéré':
            # Frontière descriptive sur la dernière fenêtre disponible.
            sample = data[-60:]
            mu = sample.mean(axis=0)
            cov = np.cov(sample.T) if method=='Empirique' else LedoitWolf().fit(sample).covariance_
            start = weights(cov,mu)@mu
            high = np.sort(mu)[-2:]@np.array([.4,.6])
            goals = np.linspace(start,high,32)
            frontier = [weights(cov,mu,g) for g in goals]
            ax.plot([np.sqrt(12*v@cov@v) for v in frontier],12*goals,label=method)
    ax.set(xlabel='Volatilité annualisée',ylabel='Rendement moyen annualisé')
    ax.legend()
    return pd.DataFrame(rows,columns=['Méthode','Sharpe','VaR mensuelle 95 %','Drawdown maximal']),fig


if __name__ == "__main__":
    table, figure = run()
    table.to_csv(Path(__file__).with_name("resultats.csv"), index=False)
    figure.savefig(Path(__file__).with_name("figure.png"), bbox_inches="tight", dpi=130)
    print(table.to_string(index=False))
