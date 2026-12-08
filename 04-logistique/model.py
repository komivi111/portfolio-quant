from pathlib import Path
import numpy as np
import pandas as pd


def loss_gradient(x: np.ndarray, y: np.ndarray, w: np.ndarray, penalty: float) -> tuple:
    z = x@w
    regularized = w.copy()
    regularized[0] = 0
    prob = np.exp(-np.logaddexp(0,-z))
    loss = np.mean(np.logaddexp(0,z)-y*z) + penalty*(regularized@regularized)/2
    return loss,x.T@(prob-y)/len(y)+penalty*regularized


def fit(x: np.ndarray, y: np.ndarray, penalty: float) -> tuple:
    w = np.zeros(x.shape[1])
    step = 1/(np.linalg.norm(x,2)**2/(4*len(y))+penalty)
    costs = []
    for _ in range(5000):
        loss,grad = loss_gradient(x,y,w,penalty)
        costs.append(loss)
        if np.linalg.norm(grad)<1e-8:
            break
        w -= step*grad
    else:
        raise RuntimeError("Convergence non atteinte")
    return w,np.array(costs)


def run() -> tuple:
    import matplotlib.pyplot as plt  # Affichage uniquement.
    rng = np.random.default_rng(41)
    x = rng.normal(size=(1500,4))
    x[:,3] = x[:,0]+.1*x[:,3]
    z = -.5+x@np.array([1.2,-1,.6,.2])
    y = rng.binomial(1,1/(1+np.exp(-z)))
    x = (x-x[:1000].mean(0))/x[:1000].std(0)
    x = np.column_stack([np.ones(len(y)),x])
    w,costs = fit(x[:1000],y[:1000],.03)
    assert np.max(np.diff(costs))<1e-12
    probe = np.arange(5)/10
    _,grad = loss_gradient(x[:1000],y[:1000],probe,.03)
    numerical = []
    for d in np.eye(5)*1e-5:
        plus = loss_gradient(x[:1000],y[:1000],probe+d,.03)[0]
        minus = loss_gradient(x[:1000],y[:1000],probe-d,.03)[0]
        numerical.append((plus-minus)/2e-5)
    np.testing.assert_allclose(grad,numerical,atol=1e-8)
    base = np.zeros(5)
    base[0] = np.log(y[:1000].mean()/(1-y[:1000].mean()))
    rows = []
    for name,weights in [('Fréquence train',base),('Logistique L2',w)]:
        loss,_ = loss_gradient(x[1000:],y[1000:],weights,0)
        rows.append([name,loss,np.mean((x[1000:]@weights>=0)==y[1000:])])
    fig,ax = plt.subplots()
    ax.plot(costs)
    ax.set(xlabel='Itération',ylabel='Coût régularisé sur entraînement')
    return pd.DataFrame(rows,columns=['Modèle','Log-loss test','Exactitude test']),fig


if __name__ == "__main__":
    table, figure = run()
    table.to_csv(Path(__file__).with_name("resultats.csv"), index=False)
    figure.savefig(Path(__file__).with_name("figure.png"), bbox_inches="tight", dpi=130)
    print(table.to_string(index=False))
