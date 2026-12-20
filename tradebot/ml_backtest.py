"""Comparaison stratégie actuelle vs machine learning, sur la même période hors échantillon.

La période hors échantillon (tout ce que le walk-forward a prédit sans l'avoir vu) est
coupée en deux moitiés. Robustesse = le plus petit Sharpe des deux moitiés : une variante
qui ne gagne que sur une moitié ne compte pas."""
import pandas as pd

from .backtest import run_portfolio
from .data import load_all
from .ml import ml_cfg, walk_forward
from .strategy import warmup_bars

COLS = ["rendement_%", "buy_and_hold_%", "max_drawdown_%", "sharpe", "profit_factor", "nb_trades", "exposition_%"]


def _slice(data: dict[str, pd.DataFrame], start, end, warm: int) -> dict[str, pd.DataFrame]:
    out = {}
    for s, df in data.items():
        i0 = max(0, df.index.searchsorted(start) - warm)
        i1 = df.index.searchsorted(end) if end is not None else len(df)
        part = df.iloc[i0:i1]
        if len(part) > 1:
            out[s] = part
    return out


def run_ml_backtest(cfg: dict):
    data = load_all(cfg)
    mc = ml_cfg(cfg)
    proba, oos_start, auc, folds = walk_forward(data, mc)
    with_proba = {s: df.assign(ml_proba=proba[s].reindex(df.index)) for s, df in data.items()}

    all_t = pd.DatetimeIndex(sorted(set().union(*(df.index for df in data.values()))))
    oos_t = all_t[all_t >= oos_start]
    mid = oos_t[len(oos_t) // 2]
    periods = {"hors échantillon": (oos_start, None), "1re moitié": (oos_start, mid), "2e moitié": (mid, None)}

    rules = {**cfg["strategy"], "type": "rules"}
    variants = {"Règles actuelles": (data, rules)}
    for thr in (0.50, 0.55, 0.60):
        variants[f"ML seuil {thr:.2f}"] = (with_proba, {**cfg["strategy"], **mc, "type": "ml",
                                                        "entry_proba": thr, "exit_proba": thr - 0.10,
                                                        "use_trend_filter": False})
    variants[f"ML {mc['entry_proba']:.2f} + filtre tendance"] = (
        with_proba, {**cfg["strategy"], **mc, "type": "ml", "use_trend_filter": True})

    # Même fenêtre pour toutes les variantes (préchauffage des règles inclus) : les probas ML
    # n'existent qu'à partir de oos_start, donc aucun trade ML possible pendant ce préchauffage.
    warm = warmup_bars(rules)
    rows = []
    for name, (d, params) in variants.items():
        res = {p: run_portfolio(_slice(d, a, b, warm), params, cfg["risk"], cfg["backtest"], cfg["timeframe"]).metrics
               for p, (a, b) in periods.items()}
        row = {"variante": name}
        row.update({c: res["hors échantillon"][c] for c in COLS})
        row["sharpe 1re moitié"] = res["1re moitié"]["sharpe"]
        row["sharpe 2e moitié"] = res["2e moitié"]["sharpe"]
        row["robustesse"] = round(min(row["sharpe 1re moitié"], row["sharpe 2e moitié"]), 2)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("variante")
    info = {"auc": auc, "oos_start": oos_start, "mid": mid, "folds": folds, "n_symbols": len(data)}
    return table, info
