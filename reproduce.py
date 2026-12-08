"""Reproduit les tableaux et figures de chaque dossier."""
from pathlib import Path
from runpy import run_path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == '__main__':
    for path in sorted(Path(__file__).parent.glob('0*/model.py')):
        table, fig = run_path(str(path))['run']()
        table.to_csv(path.with_name('resultats.csv'),index=False)
        fig.savefig(path.with_name('figure.png'),bbox_inches='tight',dpi=130)
        plt.close(fig)
        print(path.parent.name,table.tail().to_string(index=False))
