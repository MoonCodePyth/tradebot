"""Boucle de trading multi-crypto en continu (paper, testnet ou live).

- toutes les `poll_seconds` : prix de toutes les paires → kill switch, stop-loss, take-profit
- dès qu'une nouvelle bougie est clôturée sur une paire : signaux → entrée / sortie
- capital réparti en poches égales, une par paire (comme dans le backtest)
"""
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from .broker import BaseBroker, ExchangeBroker, PaperBroker
from .data import fetch_recent, get_symbols, make_exchange
from .notifier import Notifier
from .strategy import generate_signals

log = logging.getLogger("tradebot")


def setup_logging() -> None:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("logs/bot.log", encoding="utf-8")],
    )


def build_broker(cfg: dict):
    mode, symbols = cfg["mode"], get_symbols(cfg)
    opts = cfg.get("exchange_options")
    if cfg["exchange"] == "mt5":  # compte MetaTrader 5 (Windows) : démo par défaut, réel verrouillé
        from .mt5 import MT5Broker, MT5Exchange, connect
        mt5, acc = connect()
        log.info("MT5 : compte %s (%s), solde %.2f %s", acc.login,
                 "démo" if acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO else "RÉEL", acc.balance, acc.currency)
        return MT5Exchange(mt5), MT5Broker(mt5, cfg, Path("state/mt5_state.json"))
    if mode == "paper":
        ex = make_exchange(cfg["exchange"], options=opts)
        broker = PaperBroker(Path("state/paper_state.json"), cfg["live"]["paper_initial_cash"],
                             cfg["backtest"]["fee"], cfg["backtest"]["slippage"],
                             cfg["backtest"].get("fee_maker"))
        return ex, broker
    if mode in ("testnet", "live"):
        if mode == "live" and os.getenv("I_UNDERSTAND_REAL_MONEY") != "yes":
            raise SystemExit("Mode live refusé : mets I_UNDERSTAND_REAL_MONEY=yes dans .env si tu es sûr.")
        key, secret = os.getenv("EXCHANGE_API_KEY"), os.getenv("EXCHANGE_API_SECRET")
        if not (key and secret):
            raise SystemExit("EXCHANGE_API_KEY / EXCHANGE_API_SECRET manquants dans .env")
        ex = make_exchange(cfg["exchange"], sandbox=(mode == "testnet"), api_key=key, secret=secret,
                           password=os.getenv("EXCHANGE_API_PASSWORD"), options=opts)
        return ex, ExchangeBroker(ex, symbols, Path(f"state/{mode}_state.json"))
    raise SystemExit(f"mode inconnu : {mode}")


class Bot:
    def __init__(self, cfg: dict, exchange, broker: BaseBroker, notifier: Notifier):
        self.cfg, self.ex, self.broker, self.notify = cfg, exchange, broker, notifier
        self.symbols = get_symbols(cfg)
        self.tf = cfg["timeframe"]
        self.tf_ms = exchange.parse_timeframe(self.tf) * 1000
        self.risk = cfg["risk"]
        self.limit_mode = cfg["backtest"].get("execution", "market") == "limit"
        if self.limit_mode and (cfg["mode"] != "paper" or cfg["exchange"] == "mt5"):
            raise SystemExit("execution: limit n'est disponible qu'en mode paper pour l'instant.")
        self.ml = None
        self.params = dict(cfg["strategy"])
        if self.params.get("type") == "ml":
            from .ml import load_model, ml_cfg
            mc = ml_cfg(cfg)
            self.ml = load_model(mc["model_path"])
            self.params = {**self.params, **mc}
            log.info("Modèle ML chargé (entraîné jusqu'au %s, %d exemples)",
                     self.ml["trained_until"][:10], self.ml["n_rows"])
        self.last_analysis: dict[str, dict] = {}   # dernière analyse par paire (pour /status)
        self.last_prices: dict[str, float] = {}
        self.daily_hour_utc = int(cfg.get("telegram", {}).get("daily_summary_hour_utc", 18))
        self.last_daily: str | None = None
        self.labels: dict = cfg.get("labels") or {}
        self._last_fetch: dict[str, float] = {}

    # ---------- données ----------
    def fetch_prices(self) -> dict[str, float]:
        try:
            tickers = self.ex.fetch_tickers(self.symbols)
            prices = {s: float(tickers[s]["last"]) for s in self.symbols if s in tickers}
            if len(prices) == len(self.symbols):
                return prices
        except Exception as exc:
            log.debug("fetch_tickers KO (%s), repli paire par paire", exc)
        return {s: float(self.ex.fetch_ticker(s)["last"]) for s in self.symbols}

    def last_closed_open_ms(self) -> int:
        """Heure d'ouverture de la dernière bougie clôturée."""
        now = self.ex.milliseconds()
        return now // self.tf_ms * self.tf_ms - self.tf_ms

    # ---------- garde-fous ----------
    def check_kill_switch(self, prices: dict[str, float]) -> bool:
        s = self.broker.state
        total = s.realized_pnl + self.broker.unrealized_pnl(prices)
        if total <= -abs(self.risk["max_total_loss_quote"]):
            for sym in list(self.broker.open_symbols()):
                try:
                    self.broker.sell_all(sym, prices[sym], "kill_switch")
                except Exception as exc:
                    log.exception("Vente d'urgence %s impossible : %s", sym, exc)
            s.halted = True
            self.broker.save()
            self.notify.send(f"🛑 KILL SWITCH : perte totale {total:.2f}. Bot arrêté, positions soldées.")
            return True
        return False

    def check_stops(self, symbol: str, price: float) -> None:
        pos = self.broker.position(symbol)
        if not pos:
            return
        if self.risk.get("stop_loss") and price <= pos.entry_price * (1 - self.risk["stop_loss"]):
            t = self.broker.sell_all(symbol, price, "stop_loss")
            self.notify.send(f"🔻 STOP-LOSS {symbol} @ {price:.4f} | PnL {t['pnl']:.2f}")
        elif self.risk.get("take_profit") and price >= pos.entry_price * (1 + self.risk["take_profit"]):
            if self.limit_mode:  # take-profit posé à l'avance en ordre limite : exécuté à son prix, frais maker
                price = pos.entry_price * (1 + self.risk["take_profit"])
            t = self.broker.sell_all(symbol, price, "take_profit", maker=self.limit_mode)
            self.notify.send(f"🎯 TAKE-PROFIT {symbol} @ {price:.4f} | PnL {t['pnl']:.2f}")
        elif self.risk.get("max_hold_bars"):
            held_ms = self.ex.milliseconds() - datetime.fromisoformat(pos.entry_time).timestamp() * 1000
            if held_ms >= self.risk["max_hold_bars"] * self.tf_ms:
                t = self.broker.sell_all(symbol, price, "duree_max")
                self.notify.send(f"⏱️ DURÉE MAX {symbol} @ {price:.4f} | PnL {t['pnl']:.2f}")

    def process_pending(self, prices: dict[str, float]) -> None:
        """Ordres limites d'achat : exécutés si le prix revient au niveau voulu, sinon annulés
        à la fin de la bougie suivante (comme dans le backtest)."""
        now = self.ex.milliseconds()
        for symbol, o in list(self.broker.state.pending.items()):
            price = prices.get(symbol)
            if price is not None and price <= o["limit"] and not self.broker.position(symbol):
                self.broker.buy(symbol, o["budget"], o["limit"], maker=True)
                self.notify.send(f"📥 ACHAT (limite) {symbol} @ {o['limit']:.4f} | budget {o['budget']:.2f}")
            elif now < o["expires_ms"]:
                continue
            else:
                log.info("%s | ordre limite à %.4f annulé (prix pas revenu)", symbol, o["limit"])
            self.broker.state.pending.pop(symbol, None)
            self.broker.save()

    # ---------- stratégie ----------
    def entry_budget(self, prices: dict[str, float]) -> float:
        frac = self.risk["position_fraction"]
        available = self.broker.available_quote()
        if self.cfg["mode"] == "paper":
            pocket = (available + self.broker.positions_value(prices)) / len(self.symbols)
            return min(pocket * frac, available)
        return min(self.risk["max_quote_per_trade"], available * frac)

    def on_new_candle(self, symbol: str, prices: dict[str, float]) -> None:
        df = fetch_recent(self.ex, symbol, self.tf, self.cfg["live"]["history_bars"])
        if df.empty:
            return
        candle_ms = int(df.index[-1].timestamp() * 1000)
        already_done = self.broker.state.last_candle.get(symbol, 0) >= candle_ms
        if already_done and symbol in self.last_analysis:
            return  # bougie déjà traitée et déjà affichée
        proba = None
        if self.ml is not None:
            from .ml import predict_last
            proba = predict_last(self.ml, df)
            df = df.assign(ml_proba=float("nan"))
            df.iloc[-1, df.columns.get_loc("ml_proba")] = proba
        sig = generate_signals(df, self.params).iloc[-1]
        self.last_analysis[symbol] = {"proba": proba,
            "time": df.index[-1].strftime("%d/%m %H:%M"), "close": float(sig.close),
            "ema_fast": float(sig.ema_fast), "ema_slow": float(sig.ema_slow), "rsi": float(sig.rsi),
            "ema_trend": float(sig.ema_trend) if "ema_trend" in sig else None,
        }
        log.info("%s | bougie %s | close %.4f | EMA %.4f/%.4f | RSI %.1f%s | entry=%s exit=%s",
                 symbol, df.index[-1].strftime("%Y-%m-%d %H:%M"), sig.close, sig.ema_fast,
                 sig.ema_slow, sig.rsi, f" | proba {proba:.3f}" if proba is not None else "",
                 sig.entry, sig.exit)

        if already_done:
            return  # après un redémarrage : analyse pour /status seulement, jamais un 2e ordre

        price = prices[symbol]
        if self.broker.position(symbol) and sig.exit:
            t = self.broker.sell_all(symbol, price, "signal")
            self.notify.send(f"📤 VENTE {symbol} @ {price:.4f} | PnL {t['pnl']:.2f}")
        elif not self.broker.position(symbol) and sig.entry:
            budget = self.entry_budget(prices)
            if self.limit_mode:
                limit = float(sig.close) * (1 - float(self.cfg["backtest"].get("limit_offset", 0.0)))
                self.broker.state.pending[symbol] = {"limit": limit, "budget": budget,
                                                     "expires_ms": candle_ms + 2 * self.tf_ms}
                log.info("%s | ordre limite d'achat posé à %.4f (budget %.2f)", symbol, limit, budget)
            else:
                self.broker.buy(symbol, budget, price)
                self.notify.send(f"📥 ACHAT {symbol} @ {price:.4f} | budget {budget:.2f}")

        self.broker.state.last_candle[symbol] = candle_ms
        self.broker.save()

    def step(self) -> bool:
        """Un tour de boucle. Renvoie False si le bot doit s'arrêter."""
        if self.broker.state.halted:
            log.error("Bot en état HALTED (kill switch). Supprime le fichier state pour relancer.")
            return False
        prices = self.fetch_prices()
        self.last_prices = prices
        if self.check_kill_switch(prices):
            return False

        self.process_pending(prices)
        if hasattr(self.broker, "sync"):  # MT5 : stop-loss touché côté courtier pendant que le bot dormait
            for sym in self.broker.sync():
                self.notify.send(f"🔻 STOP-LOSS (courtier) {self.label(sym)} : position fermée par MT5")
        expected = self.last_closed_open_ms()
        for symbol in self.symbols:
            try:  # une paire en erreur ne doit pas bloquer les autres
                self.check_stops(symbol, prices[symbol])
                due = self.broker.state.last_candle.get(symbol, 0) < expected
                recent = time.time() - self._last_fetch.get(symbol, 0) < 300  # 5 min entre deux essais
                if symbol not in self.last_analysis or (due and not recent):
                    self._last_fetch[symbol] = time.time()
                    self.on_new_candle(symbol, prices)
            except Exception as exc:
                log.exception("%s : %s", symbol, exc)

        self.handle_commands()
        self.maybe_daily_summary()
        self.write_snapshot()

        s = self.broker.state
        held = ", ".join(f"{self.label(sym)} {p['qty']:.5g}" for sym, p in s.positions.items()) or "aucune"
        log.info("Positions : %s | PnL réalisé %.2f | latent %.2f%s", held, s.realized_pnl,
                 self.broker.unrealized_pnl(prices),
                 f" | cash {s.cash:.2f}" if self.cfg["mode"] == "paper" else "")
        return True


    def label(self, symbol: str) -> str:
        """Nom lisible : 'BTC' pour BTC/EUR, 'Or' pour GC=F (section labels de la config)."""
        return self.labels.get(symbol) or symbol.split("/")[0]

    # ---------- Telegram : /status, /trades, résumé quotidien ----------
    @staticmethod
    def _fmt(x: float) -> str:
        return f"{x:,.2f}".replace(",", " ") if x >= 10 else f"{x:.4f}"

    def status_text(self) -> str:
        s, prices = self.broker.state, self.last_prices
        strat = "ML" if self.ml is not None else "règles"
        lines = [f"📊 Tradebot ({strat}) — {self.cfg['mode']} — {datetime.now(timezone.utc):%d/%m %H:%M} UTC"]
        unreal = self.broker.unrealized_pnl(prices)
        if self.cfg["mode"] == "paper":
            equity = s.cash + self.broker.positions_value(prices)
            initial = self.cfg["live"]["paper_initial_cash"]
            lines.append(f"💰 Capital : {equity:.2f} € ({(equity / initial - 1) * 100:+.2f} %) | cash {s.cash:.2f} €")
        lines.append(f"📈 PnL réalisé : {s.realized_pnl:+.2f} € | latent : {unreal:+.2f} € | trades : {len(s.trades)}")
        lines.append("")
        for sym in self.symbols:
            name = self.label(sym)
            price = prices.get(sym)
            pos = self.broker.position(sym)
            if pos and price:
                pnl_pct = (price / pos.entry_price - 1) * 100
                lines.append(f"🟢 {name} : EN POSITION | achat {self._fmt(pos.entry_price)} → {self._fmt(price)} ({pnl_pct:+.2f} %)")
                continue
            if sym in s.pending:
                lines.append(f"🧷 {name} : ordre limite d'achat en attente à {self._fmt(s.pending[sym]['limit'])}")
                continue
            a = self.last_analysis.get(sym)
            if not a:
                lines.append(f"⚪ {name} : {self._fmt(price) if price else '?'} | pas encore analysé")
                continue
            trend_ok = a["ema_trend"] is None or a["close"] > a["ema_trend"]
            cross_ok = a["ema_fast"] > a["ema_slow"]
            if self.params.get("entry_mode") == "meanrev":
                why = (f"tendance baissière (prix < EMA{self.params.get('trend_ema', 0)})" if not trend_ok
                       else f"attend une chute (RSI {a['rsi']:.0f}, achat sous {self.params['rsi_entry']})")
            elif a.get("proba") is not None:
                thr = self.params["entry_proba"]
                why = f"proba de hausse {a['proba'] * 100:.0f} % (achat au-dessus de {thr * 100:.0f} %)"
                if self.params.get("use_trend_filter") and not trend_ok:
                    why += ", tendance baissière"
            elif not trend_ok:
                why = f"tendance baissière (prix < EMA{self.cfg['strategy'].get('trend_ema', 0)} {self._fmt(a['ema_trend'])})"
            elif not cross_ok:
                gap = (a["ema_slow"] / a["ema_fast"] - 1) * 100
                why = f"attend le croisement (EMA rapide {gap:.2f} % sous la lente)"
            else:
                why = "tendance OK, attend un nouveau croisement"
            lines.append(f"⏳ {name} : {self._fmt(a['close'])} | RSI {a['rsi']:.0f} | {why}")
        return "\n".join(lines)

    def trades_text(self, n: int = 5) -> str:
        trades = self.broker.state.trades[-n:]
        if not trades:
            return "Aucun trade terminé pour l'instant."
        lines = [f"🧾 {len(trades)} derniers trades :"]
        for t in reversed(trades):
            icon = "✅" if t["pnl"] > 0 else "❌"
            lines.append(f"{icon} {self.label(t['symbol'])} {t['entry_time'][:10]} → {t['exit_time'][:10]} | "
                         f"{t['pnl']:+.2f} € ({t['reason']})")
        return "\n".join(lines)

    # ---------- partage d'état entre bots ----------
    # Chaque bot écrit son état dans state/ ; le bot principal lit celui des autres
    # (dossiers montés en lecture seule) pour répondre à /status et /trades pour tous.
    def write_snapshot(self) -> None:
        d = Path(self.cfg.get("telegram", {}).get("snapshot_dir", "state"))
        try:
            d.mkdir(parents=True, exist_ok=True)
            for name, text in (("status.txt", self.status_text()), ("trades.txt", self.trades_text())):
                tmp = d / (name + ".tmp")
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(d / name)
        except Exception as exc:  # ne jamais bloquer le trading pour un fichier d'affichage
            log.warning("Snapshot impossible : %s", exc)

    def others_text(self, filename: str) -> list[str]:
        out = []
        for label, folder in (self.cfg.get("telegram", {}).get("others") or {}).items():
            f = Path(folder) / filename
            if not f.exists():
                out.append(f"[{label}] ⚠️ aucune donnée (bot pas encore démarré ?)")
                continue
            age_min = (time.time() - f.stat().st_mtime) / 60
            text = f.read_text(encoding="utf-8")
            if age_min > 10:
                text = f"⚠️ dernière mise à jour il y a {age_min:.0f} min : le bot ne répond peut-être plus\n" + text
            out.append(f"[{label}] {text}")
        return out

    def handle_commands(self) -> None:
        for cmd in self.notify.poll_commands():
            if cmd in ("/status", "/start"):
                self.notify.send(self.status_text())
                for text in self.others_text("status.txt"):
                    self.notify.send(text)
            elif cmd == "/trades":
                self.notify.send(self.trades_text())
                for text in self.others_text("trades.txt"):
                    self.notify.send(text)
            else:
                self.notify.send("Commandes : /status (état des bots), /trades (derniers trades de chaque bot)")

    def maybe_daily_summary(self) -> None:
        now = datetime.now(timezone.utc)
        today = now.strftime("%Y-%m-%d")
        if now.hour == self.daily_hour_utc and self.last_daily != today:
            self.last_daily = today
            self.notify.send("🌙 Résumé du jour\n" + self.status_text())


def run_live(cfg: dict, once: bool = False) -> None:
    setup_logging()
    ex, broker = build_broker(cfg)
    tg = cfg.get("telegram") or {}
    bot = Bot(cfg, ex, broker, Notifier(tg.get("name", ""), tg.get("commands", True)))
    bot.notify.send(f"🤖 Tradebot démarré | mode={cfg['mode']} | {', '.join(bot.symbols)} | {cfg['timeframe']}")
    errors = 0
    while True:
        try:
            if not bot.step():
                break
            errors = 0
        except KeyboardInterrupt:
            log.info("Arrêt manuel.")
            break
        except Exception as exc:
            errors += 1
            log.exception("Erreur (%d d'affilée) : %s", errors, exc)
            if errors in (3, 10, 50):
                bot.notify.send(f"⚠️ {errors} erreurs d'affilée : {exc}")
        if once:
            break
        time.sleep(cfg["live"]["poll_seconds"] * min(2 ** max(errors - 1, 0), 10))
