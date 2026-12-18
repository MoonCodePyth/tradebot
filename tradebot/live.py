"""Boucle de trading multi-crypto en continu (paper, testnet ou live).

- toutes les `poll_seconds` : prix de toutes les paires → kill switch, stop-loss, take-profit
- dès qu'une nouvelle bougie est clôturée sur une paire : signaux → entrée / sortie
- capital réparti en poches égales, une par paire (comme dans le backtest)
"""
import logging
import os
import time
from pathlib import Path

from .broker import BaseBroker, ExchangeBroker, PaperBroker
from .data import drop_incomplete, get_symbols, make_exchange, to_frame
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
    if mode == "paper":
        ex = make_exchange(cfg["exchange"], options=opts)
        broker = PaperBroker(Path("state/paper_state.json"), cfg["live"]["paper_initial_cash"],
                             cfg["backtest"]["fee"], cfg["backtest"]["slippage"])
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
            t = self.broker.sell_all(symbol, price, "take_profit")
            self.notify.send(f"🎯 TAKE-PROFIT {symbol} @ {price:.4f} | PnL {t['pnl']:.2f}")

    # ---------- stratégie ----------
    def entry_budget(self, prices: dict[str, float]) -> float:
        frac = self.risk["position_fraction"]
        available = self.broker.available_quote()
        if self.cfg["mode"] == "paper":
            pocket = (available + self.broker.positions_value(prices)) / len(self.symbols)
            return min(pocket * frac, available)
        return min(self.risk["max_quote_per_trade"], available * frac)

    def on_new_candle(self, symbol: str, prices: dict[str, float]) -> None:
        rows = self.ex.fetch_ohlcv(symbol, self.tf, limit=self.cfg["live"]["history_bars"])
        df = drop_incomplete(to_frame(rows), self.tf_ms, self.ex.milliseconds())
        if df.empty:
            return
        candle_ms = int(df.index[-1].timestamp() * 1000)
        if self.broker.state.last_candle.get(symbol, 0) >= candle_ms:
            return  # bougie déjà traitée
        sig = generate_signals(df, self.cfg["strategy"]).iloc[-1]
        log.info("%s | bougie %s | close %.4f | EMA %.4f/%.4f | RSI %.1f | entry=%s exit=%s",
                 symbol, df.index[-1].strftime("%Y-%m-%d %H:%M"), sig.close, sig.ema_fast,
                 sig.ema_slow, sig.rsi, sig.entry, sig.exit)

        price = prices[symbol]
        if self.broker.position(symbol) and sig.exit:
            t = self.broker.sell_all(symbol, price, "signal")
            self.notify.send(f"📤 VENTE {symbol} @ {price:.4f} | PnL {t['pnl']:.2f}")
        elif not self.broker.position(symbol) and sig.entry:
            budget = self.entry_budget(prices)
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
        if self.check_kill_switch(prices):
            return False

        expected = self.last_closed_open_ms()
        for symbol in self.symbols:
            try:  # une paire en erreur ne doit pas bloquer les autres
                self.check_stops(symbol, prices[symbol])
                if self.broker.state.last_candle.get(symbol, 0) < expected:
                    self.on_new_candle(symbol, prices)
            except Exception as exc:
                log.exception("%s : %s", symbol, exc)

        s = self.broker.state
        held = ", ".join(f"{sym.split('/')[0]} {p['qty']:.5g}" for sym, p in s.positions.items()) or "aucune"
        log.info("Positions : %s | PnL réalisé %.2f | latent %.2f%s", held, s.realized_pnl,
                 self.broker.unrealized_pnl(prices),
                 f" | cash {s.cash:.2f}" if self.cfg["mode"] == "paper" else "")
        return True


def run_live(cfg: dict, once: bool = False) -> None:
    setup_logging()
    ex, broker = build_broker(cfg)
    bot = Bot(cfg, ex, broker, Notifier())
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
