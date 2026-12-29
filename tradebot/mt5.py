"""Connexion à MetaTrader 5 (Windows uniquement) : données + ordres sur un compte MT5.

Utilise la bibliothèque Python officielle `MetaTrader5`, qui pilote le terminal MT5 installé
sur le même PC Windows (le terminal doit être ouvert et connecté au compte).

Garde-fous :
- refuse un compte RÉEL tant que I_UNDERSTAND_REAL_MONEY=yes n'est pas dans .env ;
- taille de position FIXE par symbole (mt5.lots dans la config, 0,01 lot par défaut) ;
- stop-loss envoyé AVEC l'ordre : il reste actif chez le courtier même si le PC s'éteint ;
- le bot ne touche qu'à SES positions (numéro "magic"), jamais à tes trades manuels."""
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .broker import BaseBroker, Position, _now

MAGIC = 20261229  # signature des ordres du bot
_TF = {"1d": 86_400, "4h": 14_400, "1h": 3_600}


def _mt5():
    try:
        import MetaTrader5 as mt5
    except ImportError as exc:
        raise SystemExit("Le module MetaTrader5 est introuvable. Il ne fonctionne que sous Windows : "
                         "pip install MetaTrader5 (dans le Python Windows, pas dans WSL).") from exc
    return mt5


def connect(mt5=None):
    """Ouvre la connexion au terminal MT5 avec les identifiants de .env."""
    mt5 = mt5 or _mt5()
    login, password, server = os.getenv("MT5_LOGIN"), os.getenv("MT5_PASSWORD"), os.getenv("MT5_SERVER")
    kwargs = {}
    if login and password and server:
        kwargs = {"login": int(login), "password": password, "server": server}
    if not mt5.initialize(**kwargs):
        raise SystemExit(f"Connexion MT5 impossible : {mt5.last_error()}. "
                         "Le terminal MetaTrader 5 (Windows) est-il ouvert et connecté ?")
    acc = mt5.account_info()
    if acc is None:
        raise SystemExit(f"Aucun compte MT5 connecté : {mt5.last_error()}")
    if acc.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO and os.getenv("I_UNDERSTAND_REAL_MONEY") != "yes":
        mt5.shutdown()
        raise SystemExit(f"Le compte MT5 {acc.login} est un compte RÉEL : refusé. "
                         "Utilise un compte démo, ou mets I_UNDERSTAND_REAL_MONEY=yes dans .env si tu es sûr.")
    return mt5, acc


class MT5Exchange:
    """Données de marché MT5 avec l'interface ccxt attendue par le bot."""
    id = "mt5"

    def __init__(self, mt5):
        self.mt5 = mt5
        self.markets = {}

    def load_markets(self):
        return self.markets

    @staticmethod
    def parse_timeframe(tf: str) -> int:
        if tf not in _TF:
            raise SystemExit(f"MT5 : timeframe {tf} non supporté (choix : {', '.join(_TF)})")
        return _TF[tf]

    @staticmethod
    def milliseconds() -> int:
        return int(time.time() * 1000)

    @staticmethod
    def parse8601(s: str) -> int:
        return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)

    def _select(self, symbol: str):
        if not self.mt5.symbol_select(symbol, True):
            raise ValueError(f"MT5 : symbole {symbol} introuvable sur ce serveur (vérifie son nom exact dans MT5)")

    def fetch_ohlcv(self, symbol: str, timeframe: str, since: int | None = None, limit: int | None = None):
        self._select(symbol)
        tf = {"1d": self.mt5.TIMEFRAME_D1, "4h": self.mt5.TIMEFRAME_H4, "1h": self.mt5.TIMEFRAME_H1}[timeframe]
        start = datetime.fromtimestamp((since or (self.milliseconds() - 1000 * _TF[timeframe] * (limit or 300))) / 1000,
                                       tz=timezone.utc)
        rates = self.mt5.copy_rates_range(symbol, tf, start, datetime.now(timezone.utc))
        if rates is None:
            return []
        return [[int(r["time"]) * 1000, float(r["open"]), float(r["high"]), float(r["low"]),
                 float(r["close"]), float(r["tick_volume"])] for r in rates]

    def fetch_ticker(self, symbol: str) -> dict:
        self._select(symbol)
        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None:
            raise ValueError(f"MT5 : pas de prix pour {symbol}")
        return {"symbol": symbol, "last": (tick.bid + tick.ask) / 2, "bid": tick.bid, "ask": tick.ask}

    def fetch_tickers(self, symbols: list[str]) -> dict:
        return {s: self.fetch_ticker(s) for s in symbols}


class MT5Broker(BaseBroker):
    """Ordres au marché sur le compte MT5, à taille fixe, avec stop-loss côté courtier."""

    def __init__(self, mt5, cfg: dict, state_path: Path):
        super().__init__(state_path)
        self.mt5 = mt5
        mc = cfg.get("mt5") or {}
        self.lots: dict = mc.get("lots") or {}
        self.default_lot = float(mc.get("default_lot", 0.01))
        self.deviation = int(mc.get("deviation_points", 20))
        self.stop_loss = cfg["risk"].get("stop_loss")

    def available_quote(self) -> float:
        return float(self.mt5.account_info().margin_free)

    def _filling(self, info) -> int:
        fm = getattr(info, "filling_mode", 0)
        if fm & 1:
            return self.mt5.ORDER_FILLING_FOK
        if fm & 2:
            return self.mt5.ORDER_FILLING_IOC
        return self.mt5.ORDER_FILLING_RETURN

    def _volume(self, symbol: str, info) -> float:
        vol = float(self.lots.get(symbol, self.default_lot))
        step = info.volume_step or 0.01
        vol = max(info.volume_min, round(round(vol / step) * step, 8))
        return min(vol, info.volume_max)

    def _send(self, request: dict):
        res = self.mt5.order_send(request)
        if res is None or res.retcode != self.mt5.TRADE_RETCODE_DONE:
            raise ValueError(f"Ordre MT5 refusé : {getattr(res, 'retcode', None)} {getattr(res, 'comment', self.mt5.last_error())}")
        return res

    def buy(self, symbol: str, budget: float, price: float, maker: bool = False) -> dict:
        mt5 = self.mt5
        mt5.symbol_select(symbol, True)
        info, tick = mt5.symbol_info(symbol), mt5.symbol_info_tick(symbol)
        volume = self._volume(symbol, info)
        req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": volume,
               "type": mt5.ORDER_TYPE_BUY, "price": tick.ask, "deviation": self.deviation,
               "magic": MAGIC, "comment": "tradebot", "type_time": mt5.ORDER_TIME_GTC,
               "type_filling": self._filling(info)}
        if self.stop_loss:
            req["sl"] = round(tick.ask * (1 - self.stop_loss), info.digits)
        res = self._send(req)
        fill = float(res.price or tick.ask)
        units = volume * info.trade_contract_size
        ticket = next((p.ticket for p in (mt5.positions_get(symbol=symbol) or ()) if p.magic == MAGIC), res.order)
        self.state.positions[symbol] = {**asdict(Position(units, fill, _now(), units * fill)),
                                        "ticket": int(ticket), "volume": volume}
        self.save()
        return {"side": "buy", "symbol": symbol, "volume": volume, "price": fill, "ticket": ticket}

    def sell_all(self, symbol: str, price: float, reason: str, maker: bool = False) -> dict:
        mt5 = self.mt5
        pos = self.state.positions[symbol]
        live = [p for p in (mt5.positions_get(ticket=pos["ticket"]) or ())]
        if live:  # encore ouverte chez le courtier : on la ferme
            info, tick = mt5.symbol_info(symbol), mt5.symbol_info_tick(symbol)
            res = self._send({"action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": live[0].volume,
                              "type": mt5.ORDER_TYPE_SELL, "position": pos["ticket"], "price": tick.bid,
                              "deviation": self.deviation, "magic": MAGIC, "comment": f"tradebot {reason}",
                              "type_time": mt5.ORDER_TIME_GTC, "type_filling": self._filling(info)})
            exit_px = float(res.price or tick.bid)
        else:  # déjà fermée par le stop-loss côté courtier
            exit_px, reason = price, "stop_loss_courtier"
        deals = mt5.history_deals_get(position=pos["ticket"]) or ()
        pnl = sum(float(d.profit) + float(getattr(d, "commission", 0)) + float(getattr(d, "swap", 0)) for d in deals)
        proceeds = pos["entry_cost"] + pnl  # P&L réel du courtier, dans la devise du compte
        return self._record_exit(symbol, exit_px, proceeds, reason)

    def sync(self) -> list[str]:
        """Positions du bot fermées côté courtier (stop-loss touché pendant que le bot dormait)."""
        closed = []
        for symbol, pos in list(self.state.positions.items()):
            if not (self.mt5.positions_get(ticket=pos.get("ticket")) or ()):
                self.sell_all(symbol, pos["entry_price"], "stop_loss_courtier")
                closed.append(symbol)
        return closed


def smoke_test(cfg: dict) -> None:
    """Ouvre puis referme une micro-position pour vérifier que tout est branché."""
    mt5, acc = connect()
    symbol = cfg["symbols"][0]
    mode = "DÉMO" if acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO else "RÉEL"
    print(f"✅ Connecté au compte {acc.login} ({mode}) | solde {acc.balance:.2f} {acc.currency} | serveur {acc.server}")
    ex = MT5Exchange(mt5)
    print(f"✅ Prix {symbol} : {ex.fetch_ticker(symbol)['last']:.3f}")
    print(f"✅ {len(ex.fetch_ohlcv(symbol, cfg['timeframe'], limit=50))} bougies {cfg['timeframe']} récupérées")
    broker = MT5Broker(mt5, cfg, Path("state/mt5_test_state.json"))
    o = broker.buy(symbol, 0, 0)
    print(f"✅ Achat test : {o['volume']} lot {symbol} @ {o['price']} (ticket {o['ticket']})")
    time.sleep(3)
    t = broker.sell_all(symbol, o["price"], "test")
    print(f"✅ Position test refermée @ {t['exit_price']} | résultat {t['pnl']:+.2f} {acc.currency}")
    Path("state/mt5_test_state.json").unlink(missing_ok=True)
    mt5.shutdown()
    print("🎉 MT5 est prêt : regarde l'onglet Historique dans l'appli, l'aller-retour y apparaît.")
