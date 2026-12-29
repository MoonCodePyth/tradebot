"""Stratégie : croisement d'EMA filtré par le RSI (long uniquement, spot).

- Entrée : l'EMA rapide passe au-dessus de l'EMA lente ET RSI < rsi_max
          ET (si trend_ema > 0) le prix est au-dessus de l'EMA de tendance : on n'achète
          que dans un marché haussier de fond
- Sortie : l'EMA rapide repasse sous l'EMA lente (+ stop-loss / take-profit gérés ailleurs)

Deux modes d'entrée (`entry_mode`) :
- "cross"  (historique) : on n'achète QUE sur la bougie exacte du croisement des EMA.
            Si la tendance de fond n'est pas encore validée à ce moment-là, l'occasion est perdue.
- "regime" : on achète dès que TOUTES les conditions deviennent vraies ensemble
            (EMA rapide > lente ET prix > EMA de tendance), peu importe laquelle arrive en
            dernier ; on ressort dès que l'une d'elles redevient fausse.

Les signaux sont calculés sur la clôture d'une bougie : ils ne doivent être exécutés
qu'à l'ouverture de la bougie suivante (pas de regard dans le futur).
"""
import numpy as np
import pandas as pd

from .indicators import ema, rsi


def warmup_bars(params: dict) -> int:
    if params.get("type") == "ml":
        return 0  # les probas n'existent qu'après les features (déjà NaN pendant le préchauffage)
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

    rsi_ok = out["rsi"] < float(params["rsi_max"])
    # Vente à découvert (allow_short) : symétrique de l'achat, en tendance de fond baissière.
    if params.get("allow_short") and params.get("type", "rules") == "rules":
        downtrend = (out["close"] < out["ema_trend"]) if trend > 0 else pd.Series(True, index=out.index)
        out["short_entry"] = cross_down & downtrend & valid
        out["short_exit"] = cross_up & valid
    else:
        out["short_entry"] = False
        out["short_exit"] = False
    if params.get("type") == "ml":
        # La colonne ml_proba est ajoutée en amont (walk-forward en backtest, modèle en live).
        proba = out["ml_proba"] if "ml_proba" in out else pd.Series(np.nan, index=out.index)
        entry = proba > float(params["entry_proba"])
        if params.get("use_trend_filter"):
            entry &= uptrend
        out["entry"] = entry
        out["exit"] = proba < float(params["exit_proba"])
    elif params.get("entry_mode", "cross") == "meanrev":
        # Retour à la moyenne (trades courts) : on achète une chute brutale (RSI bas)
        # dans une tendance de fond haussière, on revend au rebond (RSI revenu au milieu).
        out["entry"] = (out["rsi"] < float(params["rsi_entry"])) & uptrend & valid
        out["exit"] = (out["rsi"] > float(params["rsi_exit"])) & valid
    elif params.get("entry_mode", "cross") == "regime":
        regime = above & uptrend
        prev_regime = regime.shift(1, fill_value=False)
        out["entry"] = regime & ~prev_regime & rsi_ok & valid
        out["exit"] = ~regime & prev_regime & valid
    else:
        out["entry"] = cross_up & rsi_ok & uptrend & valid
        out["exit"] = cross_down & valid
    return out
