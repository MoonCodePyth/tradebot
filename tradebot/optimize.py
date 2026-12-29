"""Optimisation en grille sur la période d'ENTRAÎNEMENT uniquement,
puis verdict sur la période de TEST jamais vue (anti-surapprentissage).

Multi-crypto : UN SEUL jeu de paramètres pour toutes les paires, noté sur le portefeuille
entier. Des réglages qui marchent sur plusieurs cryptos à la fois sont bien plus robustes
que des réglages taillés sur mesure pour chacune."""
import itertools

import pandas as pd

from .backtest import run_portfolio, split_portfolio
from .strategy import warmup_bars


def grid_search(data: dict[str, pd.DataFrame], cfg: dict) -> tuple[pd.DataFrame, dict, dict]:
    grid = cfg["optimize"]
    base = dict(cfg["strategy"])
    trends = grid.get("trend_ema", [base.get("trend_ema", 0)])
    max_warm = warmup_bars({**base, "slow_ema": max(grid["slow_ema"]), "trend_ema": max(trends)})
    train, test, _ = split_portfolio(data, cfg["backtest"]["test_ratio"], max_warm)
    run = lambda d, p: run_portfolio(d, p, cfg["risk"], cfg["backtest"], cfg["timeframe"]).metrics

    rows = []
    for fast, slow, rsi_max, trend in itertools.product(grid["fast_ema"], grid["slow_ema"],
                                                         grid["rsi_max"], trends):
        if fast >= slow:
            continue
        params = {**base, "fast_ema": fast, "slow_ema": slow, "rsi_max": rsi_max, "trend_ema": trend}
        m = run(train, params)
        if m["nb_trades"] < grid.get("min_trades", 5):
            continue
        rows.append({"fast_ema": fast, "slow_ema": slow, "rsi_max": rsi_max, "trend_ema": trend, **m})

    if not rows:
        raise RuntimeError("Aucune combinaison n'a assez de trades sur l'entraînement.")
    table = pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
    top = table.iloc[0]
    # seuls les réglages de la grille sont convertis ; le reste (type, entry_mode…) est gardé tel quel
    best = {**base, "fast_ema": int(top["fast_ema"]), "slow_ema": int(top["slow_ema"]),
            "rsi_max": float(top["rsi_max"]), "trend_ema": int(top["trend_ema"])}

    verdict = {"meilleurs_params_sur_test": run(test, best),
               "params_config_sur_test": run(test, base)}
    return table, best, verdict
