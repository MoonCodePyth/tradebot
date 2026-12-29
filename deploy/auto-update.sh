#!/usr/bin/env bash
# Auto-mise à jour des bots depuis GitHub (lancé par cron toutes les 10 min sur le serveur).
# Nouveau commit sur main → reconstruction → tests dans le conteneur → redémarrage.
# Si les tests échouent : retour automatique à la version précédente. Notification Telegram.
#
# Installation (une fois, sur le serveur) :
#   line="*/10 * * * * flock -n /tmp/tradebot-update.lock $HOME/tradebot/deploy/auto-update.sh >> $HOME/tradebot/logs/auto-update.log 2>&1"
#   { crontab -l 2>/dev/null | grep -v auto-update.sh || true; echo "$line"; } | crontab -
set -uo pipefail
cd "$(dirname "$0")/.."

git fetch -q --depth 1 origin main || exit 0
OLD=$(git rev-parse HEAD)
NEW=$(git rev-parse origin/main)
[ "$OLD" = "$NEW" ] && exit 0

notify() {
  { set +x; } 2>/dev/null  # jamais de token dans les traces, même lancé avec bash -x
  local token chat
  token=$(grep '^TELEGRAM_TOKEN=' .env | cut -d= -f2- | tr -d ' ')
  chat=$(grep '^TELEGRAM_CHAT_ID=' .env | cut -d= -f2- | tr -d ' ')
  [ -n "$token" ] && [ -n "$chat" ] && curl -s -o /dev/null "https://api.telegram.org/bot${token}/sendMessage" \
    --data-urlencode "chat_id=${chat}" --data-urlencode "text=$1"
}

echo "$(date -u +%FT%TZ) mise à jour ${OLD:0:7} → ${NEW:0:7}"
git reset -q --hard "$NEW"   # ne touche ni .env, ni state*/, ni data/, ni models/ (ignorés par git)
mkdir -p state state-ml state-court state-matieres logs logs-ml logs-court logs-matieres data models

if docker compose build -q && docker compose run --rm --no-deps tradebot python -m pytest -q; then
  docker compose up -d --force-recreate --remove-orphans  # recrée : les config*.yaml modifiées sont relues
  notify "🔄 Bots mis à jour : $(git log -1 --format=%s)"
else
  git reset -q --hard "$OLD"
  docker compose build -q && docker compose up -d --remove-orphans
  notify "❌ Mise à jour refusée (tests en échec), bots restés sur la version précédente : $(git log -1 --format=%s "$NEW")"
fi
