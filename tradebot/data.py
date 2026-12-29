"""Téléchargement et stockage des bougies (OHLCV) via ccxt. Données publiques : aucune clé."""
import time
from pathlib import Path

import ccxt
import pandas as pd

DATA_DIR = Path("data")


def make_exchange(name: str, sandbox: bool = False, api_key: str | None = None,
                  secret: str | None = None, password: str | None = None,
                  options: dict | None = None) -> ccxt.Exchange:
    if name == "yahoo":  # matières premières & co via Yahoo Finance (paper trading uniquement)
        from .yahoo import YahooExchange
        ex = YahooExchange()
        if sandbox:
            ex.set_sandbox_mode(True)
        return ex
    cls = getattr(ccxt, name)
    params = {"enableRateLimit": True, **(options or {})}
    if api_key and secret:
        params.update(apiKey=api_key, secret=secret)
    if password:  # OKX, Bitget… exigent une "passphrase"
        params["password"] = password
    ex = cls(params)
    if sandbox:
        ex.set_sandbox_mode(True)
    return ex


def to_frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("ts").sort_values("ts")
    df.index = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df.index.name = "time"
    return df.drop(columns="ts").astype(float)


def drop_incomplete(df: pd.DataFrame, timeframe_ms: int, now_ms: int | None = None) -> pd.DataFrame:
    """Retire la dernière bougie si elle n'est pas encore clôturée."""
    if df.empty:
        return df
    now_ms = now_ms or int(time.time() * 1000)
    last_open_ms = int(df.index[-1].timestamp() * 1000)
    if last_open_ms + timeframe_ms > now_ms:
        return df.iloc[:-1]
    return df


def download_ohlcv(exchange_name: str, symbol: str, timeframe: str, since: str,
                   limit: int = 100, options: dict | None = None) -> pd.DataFrame:
    ex = make_exchange(exchange_name, options=options)
    ex.load_markets()
    if symbol not in ex.markets:
        quote = symbol.split("/")[1] if "/" in symbol else "USD"
        dispo = sorted(m for m in ex.symbols if m.endswith("/" + quote))
        raise SystemExit(f"{symbol} n'existe pas sur {exchange_name}. Paires en {quote} dispo : {dispo[:60]}")
    since_ms = ex.parse8601(since if "T" in since else since + "T00:00:00Z")
    tf_ms = ex.parse_timeframe(timeframe) * 1000
    now_ms = ex.milliseconds()
    rows: list = []
    skipped = 0
    while since_ms < now_ms:
        batch = [b for b in ex.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=limit)
                 if b[0] >= since_ms]
        if not batch:
            # paire pas encore cotée à cette date (ou trou) → on avance d'un bloc
            since_ms += limit * tf_ms
            skipped += 1
            if skipped % 25 == 0:
                print(f"  pas de données avant {pd.to_datetime(since_ms, unit='ms'):%Y-%m-%d}, on avance…")
            continue
        if not rows:
            print(f"  première bougie dispo : {pd.to_datetime(batch[0][0], unit='ms')}")
        rows += batch
        since_ms = batch[-1][0] + tf_ms
        if len(rows) % 2000 < len(batch):
            print(f"  {len(rows):>7} bougies… dernière : {pd.to_datetime(batch[-1][0], unit='ms')}")
    if not rows:
        raise SystemExit("Aucune bougie reçue. Essaie exchange: okx dans config.yaml.")
    return drop_incomplete(to_frame(rows), tf_ms, now_ms)


def get_symbols(cfg: dict) -> list[str]:
    """Liste des paires tradées (accepte l'ancien champ `symbol`)."""
    syms = cfg.get("symbols") or [cfg["symbol"]]
    quotes = {s.split("/")[1] if "/" in s else "USD" for s in syms}  # tickers Yahoo (GC=F) : en USD
    if len(quotes) > 1:
        raise SystemExit(f"Toutes les paires doivent avoir la même devise de cotation, trouvé : {quotes}")
    return syms


def fetch_recent(ex, symbol: str, timeframe: str, bars: int, page: int = 100) -> pd.DataFrame:
    """Les `bars` dernières bougies clôturées (paginé : OKX limite chaque requête)."""
    tf_ms = ex.parse_timeframe(timeframe) * 1000
    now = ex.milliseconds()
    since = now - (bars + 1) * tf_ms
    rows: list = []
    while since < now:
        batch = [b for b in ex.fetch_ohlcv(symbol, timeframe, since=since, limit=page) if b[0] >= since]
        if not batch:
            since += page * tf_ms
            continue
        rows += batch
        since = batch[-1][0] + tf_ms
    return drop_incomplete(to_frame(rows), tf_ms, now) if rows else to_frame([])


def data_path(cfg: dict, symbol: str) -> Path:
    sym = symbol.replace("/", "")
    return DATA_DIR / f"{cfg['exchange']}_{sym}_{cfg['timeframe']}.csv"


def load_all(cfg: dict) -> dict[str, pd.DataFrame]:
    return {s: load_csv(data_path(cfg, s)) for s in get_symbols(cfg)}


def load_available(cfg: dict, symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Charge les paires déjà téléchargées, ignore les autres."""
    return {s: load_csv(data_path(cfg, s)) for s in symbols if data_path(cfg, s).exists()}


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable. Lance d'abord : python -m tradebot download")
    df = pd.read_csv(path, index_col="time", parse_dates=["time"])
    return df.astype(float)
