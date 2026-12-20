"""Comparaison honnête de variantes de stratégie sur les vraies données.

Variantes testées :
  A. config actuelle       — paires de config.yaml, entrée "cross"
  B. entrée "regime"       — mêmes paires, entrée "regime"
  C. plus de paires        — toutes les paires candidates téléchargées, entrée "cross"
  D. regime + plus de paires

Classement par ROBUSTESSE : le plus petit des deux Sharpe (entraînement, test).
Une variante qui brille sur une seule période et s'effondre sur l'autre est éliminée :
c'est la meilleure protection contre le surapprentissage (et contre le choix "à l'œil"
d'une variante sur la période de test)."""
import pandas as pd

from .backtest import run_portfolio, split_portfolio
from .data import get_symbols, load_available
from .strategy import warmup_bars

COLS = ["rendement_%", "buy_and_hold_%", "max_drawdown_%", "sharpe", "profit_factor", "nb_trades"]


def run_research(cfg: dict) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], str]:
    base_syms = get_symbols(cfg)
    candidates = list(dict.fromkeys(base_syms + cfg.get("research", {}).get("candidates", [])))
    data_all = load_available(cfg, candidates)
    data_base = {s: d for s, d in data_all.items() if s in base_syms}
    if not data_base:
        raise SystemExit("Aucune donnée. Lance d'abord : python -m tradebot download")

    strat = dict(cfg["strategy"])
    variants = {
        "A. config actuelle": (data_base, {**strat, "entry_mode": "cross"}),
        "B. entrée regime": (data_base, {**strat, "entry_mode": "regime"}),
        "C. + paires (cross)": (data_all, {**strat, "entry_mode": "cross"}),
        "D. + paires (regime)": (data_all, {**strat, "entry_mode": "regime"}),
    }
    if len(data_all) == len(data_base):  # pas de paire candidate dispo → C et D inutiles
        variants = {k: v for k, v in variants.items() if k[0] in "AB"}

    warm = warmup_bars(strat)
    rows, per_pair = [], {}
    for name, (data, params) in variants.items():
        train, test, cut = split_portfolio(data, cfg["backtest"]["test_ratio"], warm)
        run = lambda d: run_portfolio(d, params, cfg["risk"], cfg["backtest"], cfg["timeframe"])
        r_train, r_test, r_full = run(train), run(test), run(data)
        row = {"variante": name, "paires": len(data)}
        row.update({f"test {c}": r_test.metrics[c] for c in COLS})
        row.update({"train sharpe": r_train.metrics["sharpe"],
                    "complet rendement_%": r_full.metrics["rendement_%"],
                    "complet max_dd_%": r_full.metrics["max_drawdown_%"]})
        row["robustesse"] = round(min(r_train.metrics["sharpe"], r_test.metrics["sharpe"]), 2)
        rows.append(row)
        per_pair[name] = pd.DataFrame(
            {s: {c: r.metrics[c] for c in ("rendement_%", "buy_and_hold_%", "profit_factor", "nb_trades")}
             for s, r in r_full.per_symbol.items()}).T

    table = pd.DataFrame(rows).set_index("variante").sort_values("robustesse", ascending=False)
    return table, per_pair, table.index[0]
