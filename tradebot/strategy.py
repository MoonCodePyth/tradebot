"""Stratégie : croisement d'EMA filtré par le RSI (long uniquement, spot).

- Entrée : l'EMA rapide passe au-dessus de l'EMA lente ET RSI < rsi_max
          ET (si trend_ema > 0) le prix est au-dessus de l'EMA de tendance : on n'achète
          que dans un marché haussier de fond
- Sortie : l'EMA rapide repasse sous l'EMA lente (+ stop-loss / take-profit gérés ailleurs)

Les signaux sont calculés sur la clôture d'une bougie : ils ne doivent être exécutés
qu'à l'ouverture de la bougie suivante (pas de regard dans le futur).
"""
import pandas as pd

from .indicators import ema, rsi


def warmup_bars(params: dict) -> int:
    return max(int(params["slow_ema"]), int(params["rsi_period"]), int(params.get("trend_ema", 0))) + 1


def generate_signals(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = ema(out["close"], int(params["fast_ema"]))
    out["ema_slow"] = ema(out["close"], int(params["slow_ema"]))
    out["rsi"] = rsi(out["close"], int(params["rsi_period"]))

    above = out["ema_fast"] > out["ema_slow"]
    prev_above = above.shift(1, fill_value=False)
    cross_up = above & ~prev_above
    cross_down = ~above & prev_above

    position = pd.Series(range(len(out)), index=out.index)
    valid = position >= warmup_bars(params)

    trend = int(params.get("trend_ema", 0))
    if trend > 0:
        out["ema_trend"] = ema(out["close"], trend)
        uptrend = out["close"] > out["ema_trend"]
    else:
        uptrend = pd.Series(True, index=out.index)

    out["entry"] = cross_up & (out["rsi"] < float(params["rsi_max"])) & uptrend & valid
    out["exit"] = cross_down & valid
    return out
