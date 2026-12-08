from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.ensemble import GradientBoostingRegressor


def variance(r: np.ndarray, params: np.ndarray) -> np.ndarray:
    omega, alpha, beta = params
    initial = np.mean(r[:24]**2)
    tail, _ = lfilter([1],[1,-beta],omega+alpha*r[:-1]**2,zi=[beta*initial])
    return np.r_[initial,tail]


def fit_garch(r: np.ndarray) -> np.ndarray:
    def likelihood(p: np.ndarray) -> float:
        v = variance(r,p)
        return np.mean(np.log(v)+r*r/v)
    fit = minimize(likelihood,[.5,.1,.85],method='SLSQP',
                   bounds=[(.0001,100),(0,.999),(0,.999)],
                   constraints=[dict(type='ineq',fun=lambda p:.999-p[1]-p[2])],
                   options={'ftol':1e-9,'maxiter':400})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def adf_stat(x: np.ndarray) -> float:
    """ADF avec constante et un retard des différences."""
    diff = np.diff(x)
    design = np.column_stack([np.ones(len(x)-2),x[1:-1],diff[:-1]])
    coef = np.linalg.lstsq(design,diff[1:],rcond=None)[0]
    residual = diff[1:]-design@coef
    se = np.sqrt(residual@residual/(len(residual)-3)*np.linalg.inv(design.T@design)[1,1])
    return coef[1]/se


def run() -> tuple:
    path = Path(__file__).with_name("prices.csv")
    r = (100*np.log(pd.read_csv(path)['^GSPC']).diff().dropna()).reset_index(drop=True)
    sq = r**2
    x = pd.concat([sq.shift(1),sq.shift(1).rolling(3).mean(),sq.shift(1).rolling(12).mean()],axis=1)
    predictions = []
    for t in range(180,len(r)):
        if (t-180)%12==0:
            params = fit_garch(r.iloc[:t].to_numpy())
            tree = GradientBoostingRegressor(n_estimators=50,max_depth=1,learning_rate=.04,
                                              random_state=23,loss='squared_error')
            tree.fit(x.iloc[12:t].to_numpy(),sq.iloc[12:t])
        v = variance(r.iloc[:t].to_numpy(),params)[-1]
        predictions.append([params[0]+params[1]*sq.iloc[t-1]+params[2]*v,
                            tree.predict(x.iloc[[t]].to_numpy())[0], x.iloc[t,2]])
    pred = np.maximum(predictions,1e-8)
    truth = sq.iloc[180:].to_numpy()
    names = ['GARCH','Boosting','Moyenne 12 mois']
    result = pd.DataFrame({'Modèle':names,'QLIKE':np.mean(np.log(pred)+truth[:,None]/pred,axis=0),
                           'RMSE variance':np.sqrt(np.mean((truth[:,None]-pred)**2,axis=0))})
    rng = np.random.default_rng(23)
    critical = np.quantile([adf_stat(rng.normal(size=180).cumsum()) for _ in range(2000)],.05)
    train = r.iloc[:180]
    diagnostics = {'ADF':adf_stat(train.to_numpy()),'Seuil simulé 5 %':critical,
                   'Excès de kurtosis':train.kurt(),'ACF carrés retard 1':(train**2).autocorr()}
    pd.Series(diagnostics).to_csv(Path(__file__).with_name('diagnostics.csv'))
    fig, axes = plt.subplots(2,1,figsize=(7,6),layout='constrained')
    for i,name in enumerate(names):
        axes[0].plot(np.sqrt(pred[:,i]),label=name,alpha=.8)
    axes[0].set(xlabel='Mois hors échantillon',ylabel='Volatilité prévue (%)')
    axes[0].legend(fontsize=8)
    series = (train**2).to_numpy()
    acf, pacf = [], []
    for lag in range(1,13):
        sample = np.lib.stride_tricks.sliding_window_view(series,lag+1)
        design = np.column_stack([np.ones(len(sample)),sample[:,:-1]])
        pacf.append(np.linalg.lstsq(design,sample[:,-1],rcond=None)[0][1])
        acf.append(np.corrcoef(series[:-lag],series[lag:])[0,1])
    axes[1].plot(range(1,13),acf,'o-',label='ACF')
    axes[1].plot(range(1,13),pacf,'s--',label='PACF')
    axes[1].set(xlabel='Retard (mois)',ylabel='Rendements au carré')
    axes[1].legend()
    return result,fig


if __name__ == "__main__":
    table, figure = run()
    table.to_csv(Path(__file__).with_name("resultats.csv"), index=False)
    figure.savefig(Path(__file__).with_name("figure.png"), bbox_inches="tight", dpi=130)
    print(table.to_string(index=False))
