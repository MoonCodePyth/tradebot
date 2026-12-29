import json

import numpy as np
import pandas as pd
import pytest
import yaml

from tradebot.backtest import run_backtest, run_portfolio, split_portfolio, split_train_test
from tradebot.broker import PaperBroker
from tradebot.indicators import ema, rsi
from tradebot.live import Bot
from tradebot.strategy import generate_signals

CFG = yaml.safe_load(open("config.yaml", encoding="utf-8"))
TF = CFG["timeframe"]


def synthetic(n=3000, seed=0, drift=0.0002, vol=0.01, start="2023-01-01", freq="4h", base=20_000):
    rng = np.random.default_rng(seed)
    close = base * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, vol / 2, n)) * close
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC", name="time")
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + spread,
                         "low": np.minimum(open_, close) - spread, "close": close,
                         "volume": 1.0}, index=idx)


def portfolio_data():
    return {"BTC/EUR": synthetic(seed=1, vol=0.02),
            "ETH/EUR": synthetic(seed=2, vol=0.025, base=2000),
            "SOL/EUR": synthetic(n=2000, seed=3, vol=0.03, base=100, start="2023-06-17")}


# ---------- indicateurs ----------
def test_rsi_bounds_and_extremes():
    assert rsi(pd.Series(np.arange(1, 100, dtype=float))).dropna().eq(100).all()
    assert rsi(synthetic()["close"]).dropna().between(0, 100).all()


def test_ema_constant():
    assert ema(pd.Series([5.0] * 50), 10).eq(5).all()


# ---------- pas de regard dans le futur ----------
def test_signals_do_not_use_future():
    df = synthetic()
    full = generate_signals(df, CFG["strategy"])
    cut = generate_signals(df.iloc[:2000], CFG["strategy"])
    pd.testing.assert_series_equal(full["entry"].iloc[:2000], cut["entry"])
    pd.testing.assert_series_equal(full["exit"].iloc[:2000], cut["exit"])


def test_trades_executed_after_signal():
    res = run_backtest(synthetic(vol=0.02), CFG["strategy"], CFG["risk"], CFG["backtest"], TF)
    entries = res.signals.index[res.signals["entry"]]
    assert res.trades
    for t in res.trades:
        assert t.entry_time > entries[entries < t.entry_time].max()


# ---------- réalisme ----------
def test_fees_reduce_performance():
    df = synthetic(vol=0.02)
    no_fee = {**CFG["backtest"], "fee": 0, "slippage": 0}
    a = run_backtest(df, CFG["strategy"], CFG["risk"], no_fee, TF).metrics["capital_final"]
    b = run_backtest(df, CFG["strategy"], CFG["risk"], CFG["backtest"], TF).metrics["capital_final"]
    assert b < a


def test_flat_market_no_trades():
    res = run_backtest(synthetic(vol=0.0, drift=0.0), CFG["strategy"], CFG["risk"], CFG["backtest"], TF)
    assert res.metrics["nb_trades"] == 0
    assert res.metrics["capital_final"] == CFG["backtest"]["initial_cash"]


def test_split_is_chronological():
    df = synthetic()
    train, test = split_train_test(df, 0.3, 30)
    assert train.index[-1] < test.index[30]


# ---------- portefeuille ----------
def test_portfolio_equals_sum_of_pockets():
    data = portfolio_data()
    res = run_portfolio(data, CFG["strategy"], CFG["risk"], CFG["backtest"], TF)
    pocket = CFG["backtest"]["initial_cash"] / 3
    expected = sum(r.metrics["capital_final"] for r in res.per_symbol.values())
    assert res.metrics["capital_final"] == pytest.approx(expected, abs=0.05)
    assert res.equity.iloc[0] == pytest.approx(3 * pocket)
    assert res.metrics["nb_trades"] == sum(len(r.trades) for r in res.per_symbol.values())
    assert {t.symbol for r in res.per_symbol.values() for t in r.trades} <= set(data)


def test_late_listed_pair_keeps_cash():
    data = portfolio_data()
    res = run_portfolio(data, CFG["strategy"], CFG["risk"], CFG["backtest"], TF)
    before_sol = res.equity.index < data["SOL/EUR"].index[0]
    btc_eth = (res.per_symbol["BTC/EUR"].equity + res.per_symbol["ETH/EUR"].equity).reindex(res.equity.index)
    pocket = CFG["backtest"]["initial_cash"] / 3
    np.testing.assert_allclose(res.equity[before_sol], btc_eth[before_sol] + pocket)


def test_portfolio_split_same_cut_date():
    train, test, cut = split_portfolio(portfolio_data(), 0.3, 10)
    for s in train:
        assert train[s].empty or train[s].index[-1] < cut
        assert test[s].index[10] >= cut or test[s].index[0] >= cut


# ---------- paper broker ----------
def test_paper_broker_multi_positions(tmp_path):
    b = PaperBroker(tmp_path / "s.json", 1000, fee=0.001, slippage=0)
    b.buy("BTC/EUR", 400, 100)
    b.buy("ETH/EUR", 300, 10)
    assert b.state.cash == pytest.approx(300)
    assert set(b.open_symbols()) == {"BTC/EUR", "ETH/EUR"}
    trade = b.sell_all("BTC/EUR", 110, "test")
    assert trade["pnl"] == pytest.approx(400 / 1.001 * 1.1 * 0.999 - 400)
    b2 = PaperBroker(tmp_path / "s.json", 1000, 0.001, 0)  # rechargement depuis le disque
    assert b2.open_symbols() == ["ETH/EUR"]
    assert b2.state.cash == pytest.approx(b.state.cash)


def test_old_state_file_is_migrated(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"cash": 50.0, "qty": 0.01, "entry_price": 90000.0,
                                "entry_time": "x", "entry_cost": 900.0, "realized_pnl": -3.0,
                                "halted": False, "last_candle": "2026-01-01", "trades": []}))
    b = PaperBroker(path, 1000, 0.001, 0)
    assert b.position("BTC/EUR").qty == 0.01
    assert b.state.realized_pnl == -3.0


# ---------- boucle live avec un faux exchange ----------
class FakeExchange:
    def __init__(self, data):
        self.data = data
        self.prices = {s: float(df["close"].iloc[-1]) for s, df in data.items()}
        last = max(df.index[-1] for df in data.values())
        self.now = int(last.timestamp() * 1000) + 4 * 3600_000 + 1

    def parse_timeframe(self, tf):
        return 4 * 3600

    def milliseconds(self):
        return self.now

    def fetch_tickers(self, symbols):
        return {s: {"last": self.prices[s]} for s in symbols}

    def fetch_ticker(self, s):
        return {"last": self.prices[s]}

    def fetch_ohlcv(self, s, tf, since=None, limit=300):
        d = self.data[s]
        if since is not None:
            d = d[d.index >= pd.Timestamp(since, unit="ms", tz="UTC")]
        d = d.iloc[:limit] if since is not None else d.iloc[-limit:]
        return [[int(t.timestamp() * 1000), *row] for t, row in zip(d.index, d.values.tolist())]


class FakeNotifier:
    def __init__(self):
        self.sent, self.inbox = [], []

    def send(self, text):
        self.sent.append(text)

    def poll_commands(self):
        cmds, self.inbox = self.inbox, []
        return cmds


def make_bot(tmp_path, data):
    cfg = {**CFG, "mode": "paper", "symbols": list(data),
           "telegram": {**CFG.get("telegram", {}), "snapshot_dir": str(tmp_path / "snap"), "others": {}}}
    broker = PaperBroker(tmp_path / "s.json", 1000, 0.001, 0.0005)
    bot = Bot(cfg, FakeExchange(data), broker, FakeNotifier())
    bot.daily_hour_utc = -1  # pas de résumé quotidien pendant les tests
    return bot


def cut_at_last_entry(df):
    sig = generate_signals(df, CFG["strategy"])
    return df.iloc[: np.flatnonzero(sig["entry"].to_numpy())[-1] + 1]


def test_live_multi_buys_with_equal_pockets(tmp_path):
    btc = cut_at_last_entry(synthetic(seed=1, vol=0.02))
    eth = cut_at_last_entry(synthetic(seed=2, vol=0.025, base=2000))
    shift = btc.index[-1] - eth.index[-1]
    eth.index = eth.index + shift  # même heure de dernière bougie
    bot = make_bot(tmp_path, {"BTC/EUR": btc, "ETH/EUR": eth})
    assert bot.step()
    pos = bot.broker.state.positions
    assert set(pos) == {"BTC/EUR", "ETH/EUR"}
    frac = CFG["risk"]["position_fraction"]
    assert pos["BTC/EUR"]["entry_cost"] == pytest.approx(1000 / 2 * frac)
    bot.step()  # même bougie → pas de double achat
    assert len(bot.broker.state.positions) == 2 and not bot.broker.state.trades


def test_live_kill_switch_sells_everything(tmp_path):
    btc = cut_at_last_entry(synthetic(seed=1, vol=0.02))
    bot = make_bot(tmp_path, {"BTC/EUR": btc})
    bot.step()
    assert bot.broker.position("BTC/EUR")
    bot.ex.prices["BTC/EUR"] *= 0.5  # krach de -50 %
    assert bot.step() is False
    assert bot.broker.state.halted and not bot.broker.state.positions


def test_telegram_status_and_trades(tmp_path):
    btc = cut_at_last_entry(synthetic(seed=1, vol=0.02))
    bot = make_bot(tmp_path, {"BTC/EUR": btc, "ETH/EUR": synthetic(seed=2, base=2000,
                   start=str(btc.index[-1] - pd.Timedelta(hours=4 * 2999)))})
    bot.notify.inbox = ["/status", "/trades", "/nimportequoi"]
    bot.step()
    status, trades, aide = bot.notify.sent[-3:]
    assert "Capital" in status and "BTC : EN POSITION" in status and "ETH" in status
    assert "Aucun trade" in trades
    assert "/status" in aide
    bot.ex.prices["BTC/EUR"] *= 0.9  # stop-loss → un trade terminé
    bot.notify.inbox = ["/trades"]
    bot.step()
    assert "❌ BTC" in bot.notify.sent[-1]


# ---------- mode d'entrée "regime" ----------
REGIME = {**CFG["strategy"], "entry_mode": "regime"}


def test_regime_does_not_use_future():
    df = synthetic(vol=0.02)
    full = generate_signals(df, REGIME)
    cut = generate_signals(df.iloc[:2000], REGIME)
    pd.testing.assert_series_equal(full["entry"].iloc[:2000], cut["entry"])
    pd.testing.assert_series_equal(full["exit"].iloc[:2000], cut["exit"])


def test_regime_entries_alternate_with_exits():
    sig = generate_signals(synthetic(vol=0.02), REGIME)
    events = sig.loc[sig["entry"] | sig["exit"], "entry"].tolist()
    # jamais deux entrées de suite sans sortie entre les deux (le RSI peut sauter une entrée)
    assert all(not (a and b) for a, b in zip(events, events[1:]))


def test_regime_catches_late_trend_confirmation():
    """Croisement des EMA alors que le prix est encore sous l'EMA de tendance,
    puis la tendance se confirme : 'cross' rate l'occasion, 'regime' la prend."""
    p = {**CFG["strategy"], "fast_ema": 3, "slow_ema": 6, "trend_ema": 30, "rsi_max": 101}
    close = np.r_[np.linspace(100, 60, 60), np.linspace(60, 62, 10), np.linspace(62, 120, 60)]
    idx = pd.date_range("2024-01-01", periods=len(close), freq="4h", tz="UTC", name="time")
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=idx)
    cross = generate_signals(df, {**p, "entry_mode": "cross"})
    regime = generate_signals(df, {**p, "entry_mode": "regime"})
    assert regime["entry"].sum() >= 1
    assert regime["entry"].idxmax() >= cross["ema_fast"].gt(cross["ema_slow"]).idxmax()
    assert cross["entry"].sum() == 0  # le croisement a eu lieu sous l'EMA de tendance


# ---------- machine learning (v3) ----------
from tradebot.ml import FEATURES, make_features, make_labels, predict_last, train_final, walk_forward

ML = {"horizon_bars": 6, "target_return": 0.01, "entry_proba": 0.55, "exit_proba": 0.45,
      "use_trend_filter": False, "min_train_bars": 800, "retrain_every_bars": 300}


def momentum_series(n=4000, seed=0, base=100, start="2023-01-01"):
    """Rendements autocorrélés : il y a un vrai signal à apprendre."""
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = 0.5 * r[i - 1] + rng.normal(0, 0.01)
    close = base * np.exp(np.cumsum(r))
    idx = pd.date_range(start, periods=n, freq="4h", tz="UTC", name="time")
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.002,
                         "low": np.minimum(open_, close) * 0.998, "close": close, "volume": 1.0}, index=idx)


def test_features_do_not_use_future():
    df = synthetic(vol=0.02)
    full, cut = make_features(df), make_features(df.iloc[:2000])
    pd.testing.assert_frame_equal(full.iloc[:2000], cut)


def test_labels_look_forward_only_for_target():
    df = synthetic()
    y = make_labels(df, 6, 0.01)
    assert y.iloc[-6:].isna().all() and y.iloc[:-6].notna().all()
    fwd = df["close"].shift(-6) / df["close"] - 1
    assert ((fwd > 0.01).astype(float)[:-6] == y[:-6]).all()


def test_walk_forward_embargo_and_out_of_sample():
    data = {"A/EUR": momentum_series(seed=1), "B/EUR": momentum_series(seed=2, base=50)}
    proba, oos_start, auc, folds = walk_forward(data, ML)
    assert folds
    for f in folds:
        # au moins `horizon` bougies entre la fin de l'entraînement et la période prédite
        assert f["fold_start"] - f["train_end"] >= pd.Timedelta(hours=4 * ML["horizon_bars"])
    assert proba["A/EUR"][proba["A/EUR"].index < oos_start].isna().all()
    assert proba["A/EUR"][proba["A/EUR"].index >= oos_start].notna().mean() > 0.9


def test_model_learns_real_signal_but_not_noise():
    signal = {"A/EUR": momentum_series(seed=1), "B/EUR": momentum_series(seed=2, base=50)}
    noise = {"A/EUR": synthetic(seed=1, vol=0.01), "B/EUR": synthetic(seed=2, vol=0.01, base=50)}
    auc_signal = walk_forward(signal, ML)[2]
    auc_noise = walk_forward(noise, ML)[2]
    assert auc_signal > 0.55          # il apprend quand il y a quelque chose à apprendre
    assert abs(auc_noise - 0.5) < 0.05  # et n'invente rien sur du hasard pur


def test_ml_signals_from_proba():
    df = synthetic(n=300)
    p = pd.Series(np.nan, index=df.index)
    p.iloc[100], p.iloc[150] = 0.70, 0.30
    sig = generate_signals(df.assign(ml_proba=p), {**CFG["strategy"], **ML, "type": "ml"})
    assert sig["entry"].sum() == 1 and sig["entry"].iloc[100]
    assert sig["exit"].sum() == 1 and sig["exit"].iloc[150]


def test_live_with_ml_model(tmp_path):
    data = {"A/EUR": momentum_series(seed=1), "B/EUR": momentum_series(seed=2, base=50)}
    mc = {**ML, "model_path": str(tmp_path / "m.joblib")}
    bundle = train_final(data, mc)
    assert bundle["features"] == FEATURES and 0 <= predict_last(bundle, data["A/EUR"]) <= 1
    cfg = {**CFG, "mode": "paper", "symbols": list(data), "ml": {**mc, "entry_proba": 0.0},  # 0.0 → achète forcément
           "strategy": {**CFG["strategy"], "type": "ml"},
           "telegram": {"snapshot_dir": str(tmp_path / "snap"), "others": {}}}
    bot = Bot(cfg, FakeExchange(data), PaperBroker(tmp_path / "s.json", 1000, 0.001, 0), FakeNotifier())
    bot.daily_hour_utc = -1
    assert bot.step()
    assert set(bot.broker.state.positions) == {"A/EUR", "B/EUR"}
    assert bot.last_analysis["A/EUR"]["proba"] is not None
    bot.notify.inbox = ["/status"]
    bot.step()
    assert "Tradebot (ML)" in bot.notify.sent[-1]


def test_notifier_prefix_and_commands_switch(monkeypatch):
    from tradebot.notifier import Notifier
    monkeypatch.setenv("TELEGRAM_TOKEN", "x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    sent = []
    n = Notifier("ML", commands=False)
    n._api = lambda method, payload=None, timeout=10: sent.append((method, payload)) or {"result": []}
    n.send("hello")
    assert sent[-1][1]["text"] == "[ML] hello"
    assert n.poll_commands() == [] and all(m == "sendMessage" for m, _ in sent)  # ne lit jamais les commandes
    yaml.safe_load(open("config-ml.yaml", encoding="utf-8"))["strategy"]["type"] == "ml"


# ---------- bot trades courts (retour à la moyenne) ----------
COURT = yaml.safe_load(open("config-court.yaml", encoding="utf-8"))


def test_meanrev_signals_and_no_future():
    df = synthetic(n=8000, vol=0.01, freq="1h")
    sig = generate_signals(df, COURT["strategy"])
    assert sig["entry"].any()
    assert (sig.loc[sig["entry"], "rsi"] < COURT["strategy"]["rsi_entry"]).all()
    assert (sig.loc[sig["entry"], "close"] > sig.loc[sig["entry"], "ema_trend"]).all()
    cut = generate_signals(df.iloc[:2000], COURT["strategy"])
    pd.testing.assert_series_equal(sig["entry"].iloc[:2000], cut["entry"])


def test_backtest_max_hold_exit():
    risk = {**COURT["risk"], "stop_loss": None, "take_profit": None, "max_hold_bars": 5}
    strat = {**COURT["strategy"], "rsi_exit": 101}  # jamais de sortie par signal
    res = run_backtest(synthetic(n=8000, vol=0.01, freq="1h"), strat, risk, CFG["backtest"], "1h")
    assert res.trades
    for t in res.trades[:-1]:
        assert t.reason == "duree_max" and t.exit_time - t.entry_time == pd.Timedelta(hours=5)


def test_live_max_hold_sells(tmp_path):
    btc = cut_at_last_entry(synthetic(seed=1, vol=0.02))
    bot = make_bot(tmp_path, {"BTC/EUR": btc})
    bot.risk = {**bot.risk, "max_hold_bars": 2, "stop_loss": None, "take_profit": None}
    bot.step()
    assert bot.broker.position("BTC/EUR")
    bot.ex.now = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000) + 3 * 4 * 3600_000  # 3 bougies plus tard
    bot.check_stops("BTC/EUR", bot.ex.prices["BTC/EUR"])
    assert not bot.broker.position("BTC/EUR")
    assert bot.broker.state.trades[-1]["reason"] == "duree_max"


def test_status_includes_other_bots(tmp_path):
    btc = cut_at_last_entry(synthetic(seed=1, vol=0.02))
    # deux "autres bots" qui écrivent leur état dans leurs propres dossiers
    for name in ("ml", "court"):
        other = make_bot(tmp_path / name, {"BTC/EUR": btc})
        other.cfg["telegram"]["snapshot_dir"] = str(tmp_path / f"state-{name}")
        other.step()
        assert (tmp_path / f"state-{name}" / "status.txt").exists()
    main = make_bot(tmp_path / "main", {"BTC/EUR": btc})
    main.cfg["telegram"]["others"] = {"ML": str(tmp_path / "state-ml"), "COURT": str(tmp_path / "state-court"),
                                      "FANTOME": str(tmp_path / "absent")}
    main.notify.inbox = ["/status"]
    main.step()
    msgs = main.notify.sent[-4:]
    assert msgs[0].startswith("📊") and msgs[1].startswith("[ML] 📊") and msgs[2].startswith("[COURT] 📊")
    assert "aucune donnée" in msgs[3]
    main.notify.inbox = ["/trades"]
    main.step()
    assert main.notify.sent[-2].startswith("[COURT]")


def test_restart_shows_analysis_without_second_order(tmp_path):
    btc = cut_at_last_entry(synthetic(seed=1, vol=0.02))
    bot = make_bot(tmp_path, {"BTC/EUR": btc})
    bot.step()
    assert bot.broker.position("BTC/EUR")
    bot.broker.sell_all("BTC/EUR", bot.ex.prices["BTC/EUR"], "test")  # position fermée à la main
    # redémarrage : nouveau bot, même fichier d'état, même bougie (signal d'achat toujours vrai)
    bot2 = make_bot(tmp_path, {"BTC/EUR": btc})
    bot2.step()
    assert "BTC/EUR" in bot2.last_analysis       # /status est rempli tout de suite
    assert not bot2.broker.position("BTC/EUR")   # mais aucun 2e achat sur la même bougie


# ---------- ordres limites (bot trades courts) ----------
def _bars(rows):
    idx = pd.date_range("2025-01-01", periods=len(rows), freq="1h", tz="UTC", name="time")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1.0)


def test_backtest_limit_entry_fills_only_if_price_comes_back(monkeypatch):
    import tradebot.backtest as bt_mod
    # signal d'achat sur la bougie 0 (clôture 100), aucun autre signal
    def fake_signals(df, strat):
        out = df.copy()
        out["entry"] = [True] + [False] * (len(df) - 1)
        out["exit"] = False
        return out
    monkeypatch.setattr(bt_mod, "generate_signals", fake_signals)
    risk = {"position_fraction": 1.0, "stop_loss": None, "take_profit": 0.03}
    bt = {"initial_cash": 1000, "fee": 0.001, "slippage": 0.0005, "execution": "limit", "fee_maker": 0.0008}
    # cas 1 : la bougie suivante redescend à 100 → exécuté à 100, puis TP à 103 en limite
    filled = bt_mod.run_backtest(_bars([[99, 101, 99, 100], [101, 102, 99.5, 101], [102, 104, 101, 103]]),
                                 {}, risk, bt, "1h")
    t = filled.trades[0]
    assert t.entry_price == 100 and t.reason == "take_profit" and t.exit_price == pytest.approx(103)
    assert t.pnl == pytest.approx(1000 / (100 * 1.0008) * 103 * (1 - 0.0008) - 1000)
    # cas 2 : le prix ne revient jamais à 100 → ordre annulé, aucun trade
    missed = bt_mod.run_backtest(_bars([[99, 101, 99, 100], [101, 103, 100.5, 102], [102, 104, 101, 103]]),
                                 {}, risk, bt, "1h")
    assert missed.trades == []


def test_live_paper_limit_order_fill_and_expiry(tmp_path):
    btc = cut_at_last_entry(synthetic(seed=1, vol=0.02))
    bot = make_bot(tmp_path, {"BTC/EUR": btc})
    bot.limit_mode = True
    bot.broker.fee_maker = 0.0008
    bot.step()
    order = bot.broker.state.pending["BTC/EUR"]           # ordre posé, pas encore exécuté
    assert not bot.broker.position("BTC/EUR")
    bot.ex.prices["BTC/EUR"] = order["limit"] * 1.01        # le prix remonte : l'ordre attend
    bot.notify.inbox = ["/status"]; bot.step()
    assert not bot.broker.position("BTC/EUR")
    assert "ordre limite d'achat en attente" in bot.notify.sent[-1]
    bot.ex.prices["BTC/EUR"] = order["limit"] * 0.999       # le prix revient sous la limite
    bot.step()
    pos = bot.broker.position("BTC/EUR")
    assert pos and pos.entry_price == pytest.approx(order["limit"]) and not bot.broker.state.pending
    # ordre jamais touché → annulé après expiration
    bot2 = make_bot(tmp_path / "b2", {"BTC/EUR": btc}); bot2.limit_mode = True
    bot2.step()
    bot2.ex.prices["BTC/EUR"] = bot2.broker.state.pending["BTC/EUR"]["limit"] * 1.05
    bot2.ex.now += 3 * 4 * 3600_000
    bot2.process_pending(bot2.ex.prices)
    assert not bot2.broker.state.pending and not bot2.broker.position("BTC/EUR")


# ---------- bot matières premières (Yahoo Finance) ----------
MAT = yaml.safe_load(open("config-matieres.yaml", encoding="utf-8"))


class FakeYahooTicker:
    def __init__(self, symbol):
        self.symbol = symbol
        idx = pd.date_range("2024-01-01", periods=10, freq="D", tz="America/New_York")
        self.df = pd.DataFrame({"Open": range(10), "High": range(1, 11), "Low": range(10),
                                "Close": [float(x) + 0.5 for x in range(10)], "Volume": 100}, index=idx)
        self.fast_info = {"last_price": 42.0}

    def history(self, **kw):
        return self.df


def fake_yfinance(monkeypatch):
    import sys, types
    mod = types.SimpleNamespace(Ticker=FakeYahooTicker)
    monkeypatch.setitem(sys.modules, "yfinance", mod)


def test_yahoo_adapter_daily_bars_and_prices(monkeypatch):
    fake_yfinance(monkeypatch)
    from tradebot.data import make_exchange, to_frame
    ex = make_exchange("yahoo")
    rows = ex.fetch_ohlcv("GC=F", "1d", since=ex.parse8601("2024-01-05"))
    df = to_frame(rows)
    assert len(df) == 6 and df.index[0] == pd.Timestamp("2024-01-05", tz="UTC")  # jour de cotation à 00:00 UTC
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert ex.fetch_tickers(["GC=F", "CL=F"])["CL=F"]["last"] == 42.0
    assert "N'IMPORTE/QUOI" in ex.markets and ex.parse_timeframe("1d") == 86_400
    with pytest.raises(SystemExit):
        make_exchange("yahoo", sandbox=True)  # jamais d'ordres réels via Yahoo


def test_tickers_without_slash_and_labels():
    from tradebot.data import get_symbols
    assert get_symbols(MAT)[0] == "GC=F" and len(get_symbols(MAT)) == 9
    assert MAT["labels"]["HO=F"] == "Gasoil"


def test_commodities_backtest_runs_on_daily_data():
    data = {s: synthetic(n=3000, seed=i, vol=0.015, freq="D", base=50 + i, start="2010-01-01")
            for i, s in enumerate(["GC=F", "CL=F", "NG=F"])}
    res = run_portfolio(data, MAT["strategy"], MAT["risk"], MAT["backtest"], "1d")
    assert res.metrics["nb_trades"] > 0
    assert all(t.reason != "take_profit" for r in res.per_symbol.values() for t in r.trades)  # TP désactivé


def test_live_labels_and_refetch_throttle(tmp_path):
    gold = cut_at_last_entry(synthetic(seed=1, vol=0.02))
    bot = make_bot(tmp_path, {"GC=F": gold})
    bot.labels = {"GC=F": "Or"}
    calls = {"n": 0}
    real = bot.ex.fetch_ohlcv
    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)
    bot.ex.fetch_ohlcv = counting
    bot.notify.inbox = ["/status"]
    bot.step()
    assert "🟢 Or : EN POSITION" in bot.notify.sent[-1]
    n_after_first = calls["n"]
    # marché fermé (week-end) : l'heure avance mais aucune nouvelle bougie n'arrive
    bot.ex.now += 3 * 4 * 3600_000
    for _ in range(5):
        bot.step()
    assert calls["n"] - n_after_first <= 1  # au plus un essai, pas un appel par minute


def test_optimize_keeps_text_settings():
    from tradebot.optimize import grid_search
    cfg = {**MAT, "optimize": {**MAT["optimize"], "fast_ema": [10, 20], "slow_ema": [50], "trend_ema": [0], "min_trades": 1}}
    data = {s: synthetic(n=2500, seed=i, vol=0.015, freq="D", base=50, start="2010-01-01") for i, s in enumerate(["GC=F", "CL=F"])}
    _, best, _ = grid_search(data, cfg)
    assert best["type"] == "rules" and best["entry_mode"] == "cross" and isinstance(best["fast_ema"], int)


def test_short_selling_profits_in_downtrend_and_is_off_by_default():
    n = 1500
    close = 100 * np.exp(np.linspace(0, -1.2, n) + 0.02 * np.sin(np.arange(n) / 15))  # baisse longue
    idx = pd.date_range("2010-01-01", periods=n, freq="D", tz="UTC", name="time")
    df = pd.DataFrame({"open": np.r_[close[0], close[:-1]], "high": close * 1.005, "low": close * 0.995,
                       "close": close, "volume": 1.0}, index=idx)
    strat = {**MAT["strategy"], "fast_ema": 10, "slow_ema": 30, "trend_ema": 100}
    risk = {**MAT["risk"], "stop_loss": 0.2}
    long_only = run_backtest(df, strat, risk, MAT["backtest"], "1d")
    with_short = run_backtest(df, {**strat, "allow_short": True}, risk, MAT["backtest"], "1d")
    assert all(t.side == "long" for t in long_only.trades)
    shorts = [t for t in with_short.trades if t.side == "short"]
    assert shorts and sum(t.pnl for t in shorts) > 0
    assert with_short.metrics["capital_final"] > long_only.metrics["capital_final"]
    # cohérence comptable : capital final = capital initial + somme des gains/pertes des trades
    assert with_short.metrics["capital_final"] == pytest.approx(1000 + sum(t.pnl for t in with_short.trades), abs=0.05)


def test_short_stop_loss_is_above_entry():
    # hausse, début de baisse (vente à découvert), puis flambée brutale qui doit déclencher le stop
    close = np.r_[np.linspace(100, 120, 150), np.linspace(120, 105, 30), [106, 132], np.linspace(130, 90, 60)]
    n = len(close)
    idx = pd.date_range("2015-01-01", periods=n, freq="D", tz="UTC", name="time")
    df = pd.DataFrame({"open": np.r_[close[0], close[:-1]], "high": close * 1.01, "low": close * 0.99,
                       "close": close, "volume": 1.0}, index=idx)
    strat = {**MAT["strategy"], "fast_ema": 5, "slow_ema": 20, "trend_ema": 0, "allow_short": True}
    res = run_backtest(df, strat, {**MAT["risk"], "stop_loss": 0.05}, MAT["backtest"], "1d")
    stops = [t for t in res.trades if t.side == "short" and t.reason == "stop_loss"]
    assert stops and all(t.exit_price > t.entry_price for t in stops)


# ---------- MetaTrader 5 (avec un faux module MT5 : les tests tournent sans Windows) ----------
class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_TRADE_MODE_REAL = 0, 2
    TRADE_ACTION_DEAL, ORDER_TYPE_BUY, ORDER_TYPE_SELL = 1, 0, 1
    ORDER_TIME_GTC, ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 0, 1, 2
    TRADE_RETCODE_DONE = 10009
    TIMEFRAME_D1, TIMEFRAME_H4, TIMEFRAME_H1 = 16408, 16388, 16385

    def __init__(self, trade_mode=0):
        from types import SimpleNamespace as NS
        self.NS = NS
        self.acc = NS(login=123, trade_mode=trade_mode, balance=10000.0, equity=10000.0,
                      margin_free=9000.0, currency="EUR", server="MetaQuotes-Demo")
        self.requests, self.open = [], {}
        self.next_ticket = 1000

    def initialize(self, **kw): return True
    def shutdown(self): pass
    def last_error(self): return (0, "ok")
    def account_info(self): return self.acc
    def symbol_select(self, s, on): return True
    def symbol_info(self, s):
        return self.NS(volume_min=0.01, volume_step=0.01, volume_max=100, trade_contract_size=100,
                       digits=2, filling_mode=2)
    def symbol_info_tick(self, s): return self.NS(bid=3999.0, ask=4000.0)
    def copy_rates_range(self, s, tf, a, b):
        return [{"time": 1_700_000_000 + i * 86400, "open": 1.0, "high": 2.0, "low": 0.5,
                 "close": 1.5, "tick_volume": 10} for i in range(5)]
    def order_send(self, req):
        self.requests.append(req)
        if req["type"] == self.ORDER_TYPE_BUY:
            self.next_ticket += 1
            self.open[self.next_ticket] = self.NS(ticket=self.next_ticket, volume=req["volume"], magic=req["magic"])
            return self.NS(retcode=10009, price=req["price"], order=self.next_ticket, comment="done")
        self.open.pop(req["position"], None)
        return self.NS(retcode=10009, price=req["price"], order=0, comment="done")
    def positions_get(self, symbol=None, ticket=None):
        vals = list(self.open.values())
        return [p for p in vals if ticket is None or p.ticket == ticket]
    def history_deals_get(self, position=None): return [self.NS(profit=-12.5, commission=-0.5, swap=0.0)]


MT5CFG = yaml.safe_load(open("config-mt5.yaml", encoding="utf-8"))


def test_mt5_refuses_real_account(monkeypatch):
    from tradebot.mt5 import connect
    monkeypatch.delenv("I_UNDERSTAND_REAL_MONEY", raising=False)
    with pytest.raises(SystemExit, match="RÉEL"):
        connect(FakeMT5(trade_mode=FakeMT5.ACCOUNT_TRADE_MODE_REAL))
    mt5, acc = connect(FakeMT5())
    assert acc.login == 123


def test_mt5_broker_order_with_broker_stop_and_magic(tmp_path):
    from tradebot.mt5 import MAGIC, MT5Broker
    fake = FakeMT5()
    b = MT5Broker(fake, MT5CFG, tmp_path / "s.json")
    o = b.buy("XAUUSD", 0, 0)
    req = fake.requests[-1]
    assert req["volume"] == 0.01 and req["magic"] == MAGIC and req["type_filling"] == fake.ORDER_FILLING_IOC
    assert req["sl"] == pytest.approx(4000.0 * 0.9)          # stop-loss envoyé au courtier
    pos = b.state.positions["XAUUSD"]
    assert pos["qty"] == pytest.approx(1.0) and pos["ticket"] == o["ticket"]   # 0,01 lot = 1 once
    t = b.sell_all("XAUUSD", 3990, "signal")
    close = fake.requests[-1]
    assert close["type"] == fake.ORDER_TYPE_SELL and close["position"] == o["ticket"]
    assert t["pnl"] == pytest.approx(-13.0)                   # P&L réel du courtier (profit + commission)


def test_mt5_sync_detects_broker_stop(tmp_path):
    from tradebot.mt5 import MT5Broker
    fake = FakeMT5()
    b = MT5Broker(fake, MT5CFG, tmp_path / "s.json")
    o = b.buy("XAGUSD", 0, 0)
    fake.open.pop(o["ticket"])                                 # le stop-loss a été touché chez le courtier
    assert b.sync() == ["XAGUSD"] and not b.state.positions
    assert b.state.trades[-1]["reason"] == "stop_loss_courtier"


def test_mt5_exchange_rates_and_prices():
    from tradebot.data import to_frame
    from tradebot.mt5 import MT5Exchange
    ex = MT5Exchange(FakeMT5())
    df = to_frame(ex.fetch_ohlcv("XAUUSD", "1d", limit=5))
    assert len(df) == 5 and df["close"].iloc[0] == 1.5
    assert ex.fetch_ticker("XAUUSD")["last"] == pytest.approx(3999.5)
