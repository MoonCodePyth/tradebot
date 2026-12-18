"""Notifications Telegram (optionnelles). Sans TELEGRAM_TOKEN dans .env → simple log."""
import json
import logging
import os
import urllib.request

log = logging.getLogger("tradebot")


class Notifier:
    def __init__(self):
        self.token = os.getenv("TELEGRAM_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")

    def send(self, text: str) -> None:
        log.info("NOTIF | %s", text)
        if not (self.token and self.chat_id):
            return
        try:
            data = json.dumps({"chat_id": self.chat_id, "text": text}).encode()
            req = urllib.request.Request(
                f"https://api.telegram.org/bot{self.token}/sendMessage",
                data=data, headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()
        except Exception as exc:  # une notif ratée ne doit jamais tuer le bot
            log.warning("Telegram KO : %s", exc)
