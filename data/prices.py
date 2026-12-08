from pathlib import Path

import pandas as pd

SYMBOLS = ["IBM", "AAPL", "MSFT", "XRX", "ADBE", "^GSPC"]
DEST = Path(__file__).with_name("prices.csv")


def refresh() -> None:
    """Récupère les clôtures mensuelles ajustées sur la période de référence."""
    import yfinance as yf
    raw = yf.download(SYMBOLS, start="1990-01-01", end="2022-06-01",
                      interval="1mo", auto_adjust=True, progress=False)
    frame = raw["Close"][SYMBOLS].dropna()
    frame.index = frame.index.to_period("M").to_timestamp()
    if len(frame) != 389 or not frame.index.is_unique:
        raise ValueError("Historique incomplet. Le fichier existant est conservé.")
    frame.to_csv(DEST, index_label="Date")
    root = DEST.parent.parent
    frame.drop(columns="^GSPC").to_csv(root / "02-markowitz/prices.csv", index_label="Date")
    frame[["^GSPC"]].to_csv(root / "03-volatilite/prices.csv", index_label="Date")


if __name__ == "__main__":
    refresh()
