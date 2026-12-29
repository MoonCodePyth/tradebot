"""Exécution des ordres, multi-crypto.

L'état des positions du BOT est stocké dans un fichier JSON : le bot ne vend jamais
plus que ce qu'il a lui-même acheté (important sur un compte démo pré-rempli, et sur un
vrai compte où tu as peut-être d'autres avoirs)."""
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Position:
    qty: float
    entry_price: float
    entry_time: str
    entry_cost: float


@dataclass
class BotState:
    cash: float = 0.0                                   # utilisé seulement en mode paper
    positions: dict = field(default_factory=dict)       # symbole -> Position (en dict)
    realized_pnl: float = 0.0
    halted: bool = False
    last_candle: dict = field(default_factory=dict)     # symbole -> dernière bougie traitée
    pending: dict = field(default_factory=dict)         # symbole -> ordre limite d'achat en attente
    trades: list = field(default_factory=list)


def _migrate(raw: dict) -> dict:
    """Convertit un ancien fichier d'état mono-crypto (v1.x)."""
    if "positions" in raw:
        return raw
    positions = {}
    if raw.get("qty"):
        positions["BTC/EUR"] = {"qty": raw["qty"], "entry_price": raw["entry_price"],
                                "entry_time": raw["entry_time"], "entry_cost": raw.get("entry_cost", 0.0)}
    return {"cash": raw.get("cash", 0.0), "positions": positions,
            "realized_pnl": raw.get("realized_pnl", 0.0), "halted": raw.get("halted", False),
            "last_candle": {}, "trades": raw.get("trades", [])}


class BaseBroker:
    def __init__(self, state_path: Path):
        self.state_path = Path(state_path)
        self.state = self._load()

    def _load(self) -> BotState:
        if self.state_path.exists():
            return BotState(**_migrate(json.loads(self.state_path.read_text())))
        return BotState()

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self.state), indent=2))
        tmp.replace(self.state_path)  # écriture atomique

    # ---------- lecture ----------
    def position(self, symbol: str) -> Position | None:
        p = self.state.positions.get(symbol)
        if not p:
            return None
        return Position(p["qty"], p["entry_price"], p["entry_time"], p["entry_cost"])  # champs en plus (MT5) ignorés

    def open_symbols(self) -> list[str]:
        return list(self.state.positions)

    def unrealized_pnl(self, prices: dict[str, float]) -> float:
        return sum(p["qty"] * prices[s] - p["entry_cost"]
                   for s, p in self.state.positions.items() if s in prices)

    def positions_value(self, prices: dict[str, float]) -> float:
        return sum(p["qty"] * prices[s] for s, p in self.state.positions.items() if s in prices)

    # ---------- écriture ----------
    def _record_entry(self, symbol: str, qty: float, price: float, cost: float) -> None:
        self.state.positions[symbol] = asdict(Position(qty, price, _now(), cost))
        self.save()

    def _record_exit(self, symbol: str, price: float, proceeds: float, reason: str) -> dict:
        p = self.state.positions.pop(symbol)
        pnl = proceeds - p["entry_cost"]
        trade = {"symbol": symbol, "entry_time": p["entry_time"], "entry_price": p["entry_price"],
                 "exit_time": _now(), "exit_price": price, "qty": p["qty"],
                 "pnl": round(pnl, 4), "reason": reason}
        self.state.trades.append(trade)
        self.state.realized_pnl += pnl
        self.save()
        return trade

    # à implémenter
    def available_quote(self) -> float: ...
    def buy(self, symbol: str, budget: float, price: float) -> dict: ...
    def sell_all(self, symbol: str, price: float, reason: str) -> dict: ...


class PaperBroker(BaseBroker):
    """Simulation locale : vrais prix, faux argent, frais et slippage simulés."""

    def __init__(self, state_path: Path, initial_cash: float, fee: float, slippage: float,
                 fee_maker: float | None = None):
        super().__init__(state_path)
        self.fee, self.slip = fee, slippage
        self.fee_maker = fee if fee_maker is None else fee_maker
        if not self.state_path.exists():
            self.state.cash = initial_cash
            self.save()

    def available_quote(self) -> float:
        return self.state.cash

    def buy(self, symbol: str, budget: float, price: float, maker: bool = False) -> dict:
        """maker=True : ordre limite exécuté à `price` (frais maker, pas de slippage)."""
        budget = min(budget, self.state.cash)
        px = price if maker else price * (1 + self.slip)
        qty = budget / (px * (1 + (self.fee_maker if maker else self.fee)))
        self.state.cash -= budget
        self._record_entry(symbol, qty, px, budget)
        return {"side": "buy", "symbol": symbol, "qty": qty, "price": px, "cost": budget}

    def sell_all(self, symbol: str, price: float, reason: str, maker: bool = False) -> dict:
        px = price if maker else price * (1 - self.slip)
        proceeds = self.state.positions[symbol]["qty"] * px * (1 - (self.fee_maker if maker else self.fee))
        self.state.cash += proceeds
        return self._record_exit(symbol, px, proceeds, reason)


class ExchangeBroker(BaseBroker):
    """Ordres au marché sur un exchange via ccxt (démo ou réel)."""

    def __init__(self, exchange, symbols: list[str], state_path: Path):
        super().__init__(state_path)
        self.ex = exchange
        self.ex.load_markets()
        missing = [s for s in symbols if s not in self.ex.markets]
        if missing:
            raise SystemExit(f"Paires introuvables sur l'exchange : {missing}")
        self.quote = symbols[0].split("/")[1]

    def available_quote(self) -> float:
        return float(self.ex.fetch_balance()["free"].get(self.quote, 0.0))

    def _check_min(self, symbol: str, amount: float, price: float) -> None:
        lim = self.ex.market(symbol).get("limits", {})
        min_amt = (lim.get("amount") or {}).get("min") or 0
        min_cost = (lim.get("cost") or {}).get("min") or 0
        if amount <= 0 or amount < min_amt or amount * price < min_cost:
            raise ValueError(f"Ordre trop petit sur {symbol} : {amount} (min {min_amt}, coût min {min_cost})")

    def buy(self, symbol: str, budget: float, price: float) -> dict:
        amount = float(self.ex.amount_to_precision(symbol, budget / price))
        self._check_min(symbol, amount, price)
        order = self.ex.create_market_buy_order(symbol, amount)
        filled = float(order.get("filled") or amount)
        avg = float(order.get("average") or price)
        cost = float(order.get("cost") or filled * avg)
        self._record_entry(symbol, filled, avg, cost)
        return order

    def sell_all(self, symbol: str, price: float, reason: str, maker: bool = False) -> dict:
        base = symbol.split("/")[0]
        free_base = float(self.ex.fetch_balance()["free"].get(base, 0.0))
        qty = self.state.positions[symbol]["qty"]
        amount = float(self.ex.amount_to_precision(symbol, min(qty, free_base)))
        self._check_min(symbol, amount, price)
        order = self.ex.create_market_sell_order(symbol, amount)
        avg = float(order.get("average") or price)
        proceeds = float(order.get("cost") or amount * avg)
        fee_cost = sum(float(f.get("cost") or 0) for f in order.get("fees") or []
                       if f and f.get("currency") == self.quote)
        return self._record_exit(symbol, avg, proceeds - fee_cost, reason)
