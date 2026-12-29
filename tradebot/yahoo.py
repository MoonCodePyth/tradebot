"""Adaptateur Yahoo Finance (matières premières, indices…) avec la même interface que ccxt.

Le reste du bot (backtest, boucle live, broker paper, Telegram) l'utilise exactement comme
une plateforme crypto : `exchange: yahoo` dans la config, symboles au format Yahoo (GC=F…).

Limites à connaître :
- prix gratuits, différés de ~10-15 min : parfait pour du journalier, pas pour du court terme ;
- les séries "=F" enchaînent les contrats à terme successifs : petits sauts aux changements
  de contrat (roll), qui faussent légèrement les backtests ;
- pas d'ordres réels : paper trading uniquement (mode testnet/live refusé)."""
import time
from datetime import datetime, timezone

import pandas as pd

_TF = {"1d": 86_400, "1h": 3_600}


class _AnyMarket(dict):
    """Yahoo n'a pas de liste de marchés : on accepte tout symbole, il sera vérifié au téléchargement."""

    def __contains__(self, key) -> bool:
        return True

    def __missing__(self, key):
        return {"symbol": key, "limits": {}}


class YahooExchange:
    id = "yahoo"

    def __init__(self, *_, **__):
        import yfinance  # import local : seul ce bot en a besoin
        self.yf = yfinance
        self.markets = _AnyMarket()
        self.symbols: list[str] = []

    # ---------- utilitaires façon ccxt ----------
    def load_markets(self):
        return self.markets

    @staticmethod
    def parse_timeframe(tf: str) -> int:
        if tf not in _TF:
            raise SystemExit(f"Yahoo : timeframe {tf} non supporté (choix : {', '.join(_TF)})")
        return _TF[tf]

    @staticmethod
    def parse8601(s: str) -> int:
        return int(pd.Timestamp(s).tz_convert("UTC").timestamp() * 1000) if pd.Timestamp(s).tzinfo \
            else int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)

    @staticmethod
    def milliseconds() -> int:
        return int(time.time() * 1000)

    def set_sandbox_mode(self, _):
        raise SystemExit("Yahoo Finance ne sert qu'au paper trading (pas de mode testnet/live).")

    # ---------- données ----------
    def _history(self, symbol: str, timeframe: str, start_ms: int | None) -> pd.DataFrame:
        kwargs = {"interval": timeframe, "auto_adjust": False, "actions": False}
        if start_ms is None:
            kwargs["period"] = "max" if timeframe == "1d" else "730d"
        else:
            start = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc)
            if timeframe == "1h":  # Yahoo limite l'horaire aux ~730 derniers jours
                start = max(start, datetime.now(timezone.utc) - pd.Timedelta(days=729))
            kwargs["start"] = start.strftime("%Y-%m-%d")
        df = self.yf.Ticker(symbol).history(**kwargs)
        if df is None or df.empty:
            return pd.DataFrame()
        idx = df.index
        if timeframe == "1d":
            # bougie datée du jour de cotation, à 00:00 UTC : clôturée à 00:00 UTC le lendemain
            idx = pd.to_datetime(idx.date).tz_localize("UTC")
        else:
            idx = idx.tz_convert("UTC") if idx.tz is not None else idx.tz_localize("UTC")
        df.index = idx
        return df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()

    def fetch_ohlcv(self, symbol: str, timeframe: str, since: int | None = None, limit: int | None = None):
        df = self._history(symbol, timeframe, since)
        if since is not None:
            df = df[df.index >= pd.Timestamp(since, unit="ms", tz="UTC")]
        rows = [[int(t.timestamp() * 1000), *map(float, r)] for t, r in zip(df.index, df.values.tolist())]
        # Yahoo renvoie tout d'un coup : on n'applique pas `limit` quand `since` est fourni,
        # pour que les boucles de pagination du bot récupèrent tout en un seul appel.
        return rows if since is not None or not limit else rows[-limit:]

    def fetch_ticker(self, symbol: str) -> dict:
        t = self.yf.Ticker(symbol)
        price = None
        try:
            price = t.fast_info["last_price"]
        except Exception:
            pass
        if not price:
            h = t.history(period="5d", interval="1d")
            if h.empty:
                raise ValueError(f"Yahoo : aucun prix pour {symbol}")
            price = float(h["Close"].iloc[-1])
        return {"symbol": symbol, "last": float(price)}

    def fetch_tickers(self, symbols: list[str]) -> dict:
        return {s: self.fetch_ticker(s) for s in symbols}
