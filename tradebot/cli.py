"""Ligne de commande : python -m tradebot <download|backtest|optimize|live>"""
import argparse
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

from .backtest import run_portfolio, split_portfolio
from .data import data_path, download_ohlcv, get_symbols, load_all, load_csv, save_csv
from .strategy import warmup_bars

REPORTS = Path("reports")


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def print_metrics(title: str, m: dict) -> None:
    print(f"\n=== {title} ===")
    for k, v in m.items():
        print(f"  {k:<16} {v}")


def plot_equity(res, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(res.equity.index, res.equity, label="Stratégie (portefeuille)", lw=1.4)
    ax.plot(res.buy_hold.index, res.buy_hold, label="Buy & hold (parts égales)", lw=1, alpha=0.6)
    ax.set_title(title)
    ax.set_ylabel("Capital")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def load_data(cfg, args) -> dict[str, pd.DataFrame]:
    if getattr(args, "data", None):
        return {Path(args.data).stem: load_csv(Path(args.data))}
    return load_all(cfg)


def symbol_table(res) -> pd.DataFrame:
    cols = ["rendement_%", "buy_and_hold_%", "max_drawdown_%", "nb_trades", "win_rate_%", "profit_factor"]
    return pd.DataFrame({s: {c: r.metrics[c] for c in cols} for s, r in res.per_symbol.items()}).T


def cmd_download(cfg, args):
    symbols = list(dict.fromkeys(get_symbols(cfg) + cfg.get("research", {}).get("candidates", [])))
    missing = []
    for symbol in symbols:
        print(f"\nTéléchargement {symbol} {cfg['timeframe']} depuis {cfg['backtest']['since']}…")
        try:
            df = download_ohlcv(cfg["exchange"], symbol, cfg["timeframe"], cfg["backtest"]["since"],
                                options=cfg.get("exchange_options"))
        except SystemExit as exc:  # paire absente de l'exchange → on continue avec les autres
            print(f"⏭️  {symbol} ignorée : {str(exc)[:120]}")
            missing.append(symbol)
            continue
        path = data_path(cfg, symbol)
        save_csv(df, path)
        print(f"✅ {len(df)} bougies → {path}")
    if missing:
        print(f"\nPaires indisponibles : {', '.join(missing)}")


def cmd_backtest(cfg, args):
    data = load_data(cfg, args)
    REPORTS.mkdir(exist_ok=True)
    warm = warmup_bars(cfg["strategy"])
    train, test, cut = split_portfolio(data, cfg["backtest"]["test_ratio"], warm)
    run = lambda d: run_portfolio(d, cfg["strategy"], cfg["risk"], cfg["backtest"], cfg["timeframe"])
    print(f"Paires : {', '.join(data)} | coupure entraînement/test : {cut:%Y-%m-%d}")
    for name, part in (("ENTRAÎNEMENT", train), ("TEST (jamais vu)", test), ("COMPLET", data)):
        res = run(part)
        start = cut if name.startswith("TEST") else res.equity.index[0]
        print_metrics(f"PORTEFEUILLE — {name} {start:%Y-%m-%d} → {res.equity.index[-1]:%Y-%m-%d}",
                      res.metrics)
        if name.startswith("TEST"):
            print("\n  Détail par paire (TEST) :")
            print(symbol_table(res).to_string().replace("\n", "\n  "))
    print("\n  Détail par paire (COMPLET) :")
    print(symbol_table(res).to_string().replace("\n", "\n  "))
    res.trades_frame().to_csv(REPORTS / "trades.csv", index=False)
    plot_equity(res, REPORTS / "equity.png", f"{', '.join(data)} {cfg['timeframe']} — stratégie vs buy & hold")
    print(f"\n📁 {REPORTS / 'trades.csv'} et {REPORTS / 'equity.png'}")


def cmd_optimize(cfg, args):
    from .optimize import grid_search

    data = load_data(cfg, args)
    table, best, verdict = grid_search(data, cfg)
    REPORTS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "optimisation.csv", index=False)
    print(f"Paires : {', '.join(data)} (un seul jeu de paramètres pour tout le portefeuille)")
    print("\nTop 10 sur l'ENTRAÎNEMENT :")
    print(table.head(10).to_string())
    print(f"\nMeilleurs paramètres (entraînement) : {best}")
    for k, m in verdict.items():
        print_metrics(k, m)
    print("\n👉 Si les meilleurs paramètres s'effondrent sur le test, c'est du surapprentissage.")
    print("   Ne copie dans config.yaml que des paramètres qui tiennent sur le test.")


def cmd_research(cfg, args):
    from .research import run_meanrev_research, run_research

    if cfg["strategy"].get("entry_mode") == "meanrev":
        table, best = run_meanrev_research(cfg)
        REPORTS.mkdir(exist_ok=True)
        table.to_csv(REPORTS / "research_court.csv")
        pd.set_option("display.width", 250)
        print("\n=== BOT TRADES COURTS : réglages classés par robustesse ===")
        print(table.to_string())
        b = table.loc[best]
        if b["robustesse"] > 0 and b["test profit_factor"] > 1:
            print(f"\n🏆 Réglage le plus robuste : {best} (~{b['trades/mois']} trades/mois)")
        else:
            print(f"\n⚖️  Aucun réglage n'est rentable de façon robuste (meilleur : {best}).")
            print("    → le retour à la moyenne en 1h ne bat pas les frais sur ces marchés.")
        return

    table, per_pair, best = run_research(cfg)
    REPORTS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "research.csv")
    pd.set_option("display.width", 250)
    print("\n=== COMPARAISON DES VARIANTES (classées par robustesse) ===")
    print(table.to_string())
    b = table.loc[best]
    if b["robustesse"] > 0 and b["test profit_factor"] > 1:
        print(f"\n🏆 Variante la plus robuste : {best}")
    else:
        print(f"\n⚖️  Aucune variante n'est rentable de façon robuste (meilleure : {best}).")
        print("    → garder la config actuelle, ou passer à la v3 (machine learning).")
    print("\nDétail par paire (période complète) :")
    print(per_pair[best].to_string())
    print("\n👉 Robustesse = le plus petit Sharpe entre entraînement et test.")
    print("   Une variante n'est intéressante que si sa robustesse est > 0 et son profit_factor test > 1.")
    print(f"📁 {REPORTS / 'research.csv'}")


def cmd_ml_backtest(cfg, args):
    from .ml_backtest import run_ml_backtest

    print("Walk-forward en cours (entraînements successifs, ~1 min)…")
    table, info = run_ml_backtest(cfg)
    REPORTS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "ml_backtest.csv")
    pd.set_option("display.width", 250)
    f = info["folds"]
    print(f"\n{info['n_symbols']} paires | {len(f)} réentraînements | période jamais vue : "
          f"{info['oos_start']:%Y-%m-%d} → aujourd'hui (coupée le {info['mid']:%Y-%m-%d})")
    auc = info["auc"]
    verdict = "aucun pouvoir prédictif" if auc < 0.52 else "faible mais réel" if auc < 0.56 else "intéressant"
    print(f"AUC hors échantillon : {auc:.3f}  (0.50 = hasard, 0.55+ = utile en trading) → {verdict}")
    print("\n=== RÈGLES vs MACHINE LEARNING (même période, jamais vue par le modèle) ===")
    print(table.to_string())
    ml_rows = table[table.index.str.startswith("ML") & (table["nb_trades"] >= 20)]
    if ml_rows.empty:
        print("\n⚖️  Aucune variante ML n'a fait assez de trades (≥ 20) pour être jugée. → on garde les règles.")
        return
    best = ml_rows["robustesse"].idxmax()
    b, base = table.loc[best], table.loc["Règles actuelles"]
    print()
    if b["robustesse"] > max(base["robustesse"], 0) and b["profit_factor"] > 1:
        print(f"🏆 {best} bat les règles de façon robuste (robustesse {b['robustesse']} vs {base['robustesse']}).")
        print("   → candidat pour le paper trading (python -m tradebot ml-train, puis strategy.type: ml).")
    else:
        print(f"⚖️  Le ML ne bat pas les règles de façon robuste (meilleur : {best}, robustesse {b['robustesse']}"
              f" vs {base['robustesse']} pour les règles).")
        print("   → on garde les règles en production.")
    print(f"📁 {REPORTS / 'ml_backtest.csv'}")


def cmd_ml_train(cfg, args):
    from .ml import ml_cfg, train_final

    bundle = train_final(load_all(cfg), ml_cfg(cfg))
    print(f"✅ Modèle entraîné sur {bundle['n_rows']} exemples ({len(bundle['symbols'])} paires), "
          f"jusqu'au {bundle['trained_until'][:10]} → {ml_cfg(cfg)['model_path']}")


def cmd_mt5_test(cfg, args):
    from .mt5 import smoke_test
    smoke_test(cfg)


def cmd_live(cfg, args):
    from .live import run_live
    run_live(cfg, once=args.once)


def main(argv=None):
    load_dotenv()
    p = argparse.ArgumentParser(prog="tradebot", description="Bot de trading crypto")
    p.add_argument("-c", "--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="télécharge l'historique")
    for name in ("backtest", "optimize"):
        sp = sub.add_parser(name)
        sp.add_argument("--data", help="CSV OHLCV alternatif")
        sp.add_argument("--short", action="store_true", help="autorise la vente à découvert (backtest)")
    sub.add_parser("research", help="compare les variantes de stratégie et de paires")
    sub.add_parser("ml-backtest", help="walk-forward : machine learning vs règles")
    sub.add_parser("ml-train", help="entraîne le modèle final pour le live")
    sub.add_parser("mt5-test", help="vérifie la connexion MT5 (ouvre et referme 0,01 lot)")
    lp = sub.add_parser("live", help="lance le bot (mode défini dans config.yaml)")
    lp.add_argument("--once", action="store_true", help="un seul tour de boucle (test)")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if getattr(args, "short", False):
        cfg["strategy"]["allow_short"] = True
        print("↕️  Vente à découvert autorisée pour ce backtest")
    {"download": cmd_download, "backtest": cmd_backtest,
     "optimize": cmd_optimize, "research": cmd_research,
     "ml-backtest": cmd_ml_backtest, "ml-train": cmd_ml_train,
     "mt5-test": cmd_mt5_test, "live": cmd_live}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
