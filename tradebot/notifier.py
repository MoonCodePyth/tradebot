"""Notifications et commandes Telegram (optionnelles).
Sans TELEGRAM_TOKEN / TELEGRAM_CHAT_ID dans .env → simple log, aucune commande."""
import json
import logging
import os
import urllib.parse
import urllib.request

log = logging.getLogger("tradebot")


class Notifier:
    def __init__(self, name: str = "", commands: bool = True):
        self.name = name                # préfixe des messages, ex. "[ML]"
        self.commands = commands        # un seul bot par token peut lire les commandes
        self.token = os.getenv("TELEGRAM_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.offset: int | None = None  # prochain update Telegram à lire

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def _api(self, method: str, payload: dict | None = None, timeout: int = 10) -> dict:
        url = f"https://api.telegram.org/bot{self.token}/{method}"
        data = json.dumps(payload or {}).encode()
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    def send(self, text: str) -> None:
        if self.name:
            text = f"[{self.name}] {text}"
        log.info("NOTIF | %s", text.replace("\n", " | "))
        if not self.enabled:
            return
        try:
            self._api("sendMessage", {"chat_id": self.chat_id, "text": text})
        except Exception as exc:  # une notif ratée ne doit jamais tuer le bot
            log.warning("Telegram KO : %s", exc)

    def poll_commands(self) -> list[str]:
        """Renvoie les commandes reçues depuis le dernier appel (ex. ['/status']).
        Seuls les messages venant de TON chat sont pris en compte."""
        if not (self.enabled and self.commands):
            return []
        try:
            if self.offset is None:  # au démarrage : on ignore les vieux messages
                res = self._api("getUpdates", {"offset": -1, "timeout": 0})
                ups = res.get("result", [])
                self.offset = ups[-1]["update_id"] + 1 if ups else 0
                return []
            res = self._api("getUpdates", {"offset": self.offset, "timeout": 0})
        except Exception as exc:
            log.warning("Telegram getUpdates KO : %s", exc)
            return []
        commands = []
        for up in res.get("result", []):
            self.offset = up["update_id"] + 1
            msg = up.get("message") or {}
            if str((msg.get("chat") or {}).get("id")) != str(self.chat_id):
                continue  # quelqu'un d'autre écrit au bot → ignoré
            text = (msg.get("text") or "").strip()
            if text.startswith("/"):
                commands.append(text.split()[0].split("@")[0].lower())
        return commands
