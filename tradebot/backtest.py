"""Backtest événementiel réaliste : frais, slippage, stop-loss/take-profit intra-bougie,
exécution à l'ouverture de la bougie suivante (aucun regard dans le futur).

Multi-crypto : le capital est réparti à parts égales entre les paires (une "poche" par paire),
exactement comme le fait le bot en live."""
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .strategy import generate_signals

BARS_PER_YEAR = {"1m": 525_600, "5m": 105_120, "15m": 35_040, "30m": 17_520,
                 "1h": 8_760, "4h": 2_190, "1d": 365}


@dataclass
class Trade:
    symbol: str
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    qty: float
    pnl: float
    reason: str
    side: str = "long"


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: list[Trade]
    metrics: dict
    signals: pd.DataFrame = field(repr=False)
    exposure: float = 0.0

    def trades_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(t) for t in self.trades])


@dataclass
class PortfolioResult:
    equity: pd.Series
    buy_hold: pd.Series
    per_symbol: dict[str, BacktestResult]
    metrics: dict

    def trades_frame(self) -> pd.DataFrame:
        trades = [asdict(t) for r in self.per_symbol.values() for t in r.trades]
        df = pd.DataFrame(trades)
        return df.sort_values("entry_time") if not df.empty else df


def run_backtest(df: pd.DataFrame, strat: dict, risk: dict, bt: dict,
                 timeframe: str = "1h", symbol: str = "") -> BacktestResult:
    sig = generate_signals(df, strat)
    fee, slip = float(bt["fee"]), float(bt["slippage"])
    # Exécution "limit" : achat par ordre limite au prix de clôture du signal (frais maker,
    # pas de slippage, exécuté seulement si le prix y revient dans la bougie suivante, sinon
    # annulé) et take-profit posé à l'avance en ordre limite. Stop-loss, sortie sur signal et
    # durée max restent au marché (frais taker + slippage) : on veut être sûr de sortir.
    limit_mode = bt.get("execution", "market") == "limit"
    fee_maker = float(bt.get("fee_maker", fee))
    limit_offset = float(bt.get("limit_offset", 0.0))
    frac = float(risk["position_fraction"])
    sl_pct, tp_pct = risk.get("stop_loss"), risk.get("take_profit")
    max_hold = int(risk.get("max_hold_bars") or 0)  # 0 = pas de durée maximale
    initial = float(bt["initial_cash"])

    o, h, l, c = (sig[k].to_numpy() for k in ("open", "high", "low", "close"))
    entry, exit_ = sig["entry"].to_numpy(), sig["exit"].to_numpy()
    no_short = np.zeros(len(sig), dtype=bool)
    s_entry = sig["short_entry"].to_numpy(dtype=bool) if "short_entry" in sig else no_short
    s_exit = sig["short_exit"].to_numpy(dtype=bool) if "short_exit" in sig else no_short
    idx = sig.index
    n = len(sig)

    cash, qty = initial, 0.0
    side = 0  # 1 = achat, -1 = vente à découvert, 0 = pas de position
    entry_px = entry_cost = 0.0
    entry_time = None
    entry_i = 0
    trades: list[Trade] = []
    equity = np.empty(n)
    in_pos = np.zeros(n, dtype=bool)
    if n:
        equity[0] = cash

    def close(i: int, raw_px: float, reason: str, maker: bool = False) -> None:
        nonlocal cash, qty, side
        f = fee_maker if maker else fee
        if side == 1:
            px = raw_px if maker else raw_px * (1 - slip)
            proceeds = qty * px * (1 - f)
        else:  # rachat d'une vente à découvert : on récupère la mise + (prix de vente - prix de rachat)
            px = raw_px if maker else raw_px * (1 + slip)
            proceeds = qty * (2 * entry_px - px * (1 + f))
        cash += proceeds
        trades.append(Trade(symbol, entry_time, entry_px, idx[i], px, qty, proceeds - entry_cost, reason,
                            "long" if side == 1 else "short"))
        qty, side = 0.0, 0

    for i in range(1, n):
        # 1) exécution du signal de la bougie précédente, à l'ouverture
        if qty == 0 and entry[i - 1]:
            if limit_mode:
                limit = c[i - 1] * (1 - limit_offset)
                filled = l[i] <= limit                 # le prix est-il revenu à notre ordre ?
                px, f = min(o[i], limit), fee_maker
            else:
                filled, px, f = True, o[i] * (1 + slip), fee
            if filled:
                entry_px = px
                entry_cost = cash * frac
                qty = entry_cost / (entry_px * (1 + f))
                cash -= entry_cost
                entry_time = idx[i]
                entry_i = i
                side = 1
        elif qty == 0 and s_entry[i - 1]:  # vente à découvert, toujours au marché
            entry_px = o[i] * (1 - slip)
            entry_cost = cash * frac
            qty = entry_cost / (entry_px * (1 + fee))
            cash -= entry_cost
            entry_time, entry_i, side = idx[i], i, -1
        elif qty > 0 and ((side == 1 and exit_[i - 1]) or (side == -1 and s_exit[i - 1])):
            close(i, o[i], "signal")
        elif qty > 0 and max_hold and i - entry_i >= max_hold:
            close(i, o[i], "duree_max")

        # 2) stop-loss / take-profit pendant la bougie (stop testé en premier = prudent)
        if qty > 0 and side == 1:
            if sl_pct and l[i] <= entry_px * (1 - sl_pct):
                close(i, min(o[i], entry_px * (1 - sl_pct)), "stop_loss")
            elif tp_pct and h[i] >= entry_px * (1 + tp_pct):
                close(i, max(o[i], entry_px * (1 + tp_pct)), "take_profit", maker=limit_mode)
        elif qty > 0 and side == -1:  # vente à découvert : le stop est AU-DESSUS du prix de vente
            if sl_pct and h[i] >= entry_px * (1 + sl_pct):
                close(i, max(o[i], entry_px * (1 + sl_pct)), "stop_loss")
            elif tp_pct and l[i] <= entry_px * (1 - tp_pct):
                close(i, min(o[i], entry_px * (1 - tp_pct)), "take_profit")

        in_pos[i] = qty > 0
        equity[i] = cash + (qty * c[i] if side == 1 else qty * (2 * entry_px - c[i]) if side == -1 else 0.0)

    if qty > 0:  # on solde la position ouverte en fin de données
        close(n - 1, c[-1], "end_of_data")
        equity[-1] = cash

    eq = pd.Series(equity, index=idx, name="equity")
    exposure = float(in_pos.mean()) if n else 0.0
    bh = sig["close"].iloc[-1] / sig["close"].iloc[0] - 1 if n else 0.0
    metrics = compute_metrics(eq, trades, bh, timeframe, initial, exposure)
    return BacktestResult(eq, trades, metrics, sig, exposure)


def run_portfolio(data: dict[str, pd.DataFrame], strat: dict, risk: dict, bt: dict,
                  timeframe: str = "1h") -> PortfolioResult:
    """Une poche égale par paire. Une paire cotée plus tard garde sa poche en cash d'ici là."""
    n = len(data)
    initial = float(bt["initial_cash"])
    pocket = initial / n
    bt_pocket = {**bt, "initial_cash": pocket}

    results = {s: run_backtest(df, strat, risk, bt_pocket, timeframe, s)
               for s, df in data.items() if len(df) > 1}
    idx = pd.DatetimeIndex(sorted(set().union(*(r.equity.index for r in results.values()))))
    idle = pocket * (n - len(results))

    def align(series: pd.Series) -> pd.Series:
        return series.reindex(idx).ffill().fillna(pocket)

    equity = sum(align(r.equity) for r in results.values()) + idle
    buy_hold = sum(align(r.signals["close"] / r.signals["close"].iloc[0] * pocket)
                   for r in results.values()) + idle
    trades = [t for r in results.values() for t in r.trades]
    exposure = float(np.mean([r.exposure for r in results.values()])) if results else 0.0
    metrics = compute_metrics(equity, trades, buy_hold.iloc[-1] / initial - 1, timeframe, initial, exposure)
    return PortfolioResult(equity.rename("equity"), buy_hold.rename("buy_hold"), results, metrics)


def compute_metrics(equity: pd.Series, trades: list[Trade], buy_hold_return: float,
                    timeframe: str, initial: float, exposure: float) -> dict:
    bpy = BARS_PER_YEAR.get(timeframe, 8_760)
    rets = equity.pct_change().dropna()
    final = float(equity.iloc[-1])
    years = len(equity) / bpy
    pnls = [t.pnl for t in trades]
    gains = sum(p for p in pnls if p > 0)
    losses = -sum(p for p in pnls if p <= 0)
    std = rets.std()
    return {
        "capital_final": round(final, 2),
        "rendement_%": round((final / initial - 1) * 100, 2),
        "buy_and_hold_%": round(float(buy_hold_return) * 100, 2),
        "cagr_%": round(((final / initial) ** (1 / years) - 1) * 100, 2) if years > 0 and final > 0 else float("nan"),
        "max_drawdown_%": round(float((equity / equity.cummax() - 1).min()) * 100, 2),
        "sharpe": round(float(rets.mean() / std * math.sqrt(bpy)), 2) if std and std > 0 else 0.0,
        "nb_trades": len(trades),
        "win_rate_%": round(100 * sum(p > 0 for p in pnls) / len(pnls), 1) if pnls else 0.0,
        "profit_factor": round(gains / losses, 2) if losses > 0 else (float("inf") if gains > 0 else 0.0),
        "exposition_%": round(100 * exposure, 1),
    }


def split_train_test(df: pd.DataFrame, test_ratio: float, warmup: int):
    """Coupe chronologiquement. Le test garde `warmup` bougies d'avant pour chauffer
    les indicateurs (aucun trade possible pendant ce préchauffage)."""
    cut = int(len(df) * (1 - test_ratio))
    return df.iloc[:cut], df.iloc[max(0, cut - warmup):]


def split_portfolio(data: dict[str, pd.DataFrame], test_ratio: float, warmup: int):
    """Même date de coupure pour toutes les paires (sinon le test d'une paire
    chevaucherait l'entraînement d'une autre)."""
    idx = pd.DatetimeIndex(sorted(set().union(*(df.index for df in data.values()))))
    cut = idx[int(len(idx) * (1 - test_ratio))]
    train, test = {}, {}
    for s, df in data.items():
        pos = df.index.searchsorted(cut)
        train[s] = df.iloc[:pos]
        test[s] = df.iloc[max(0, pos - warmup):]
    return train, test, cut
