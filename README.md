# 🤖 Tradebot

Bot de trading **multi-crypto** open source en Python, gratuit de bout en bout :
données → stratégie → backtest réaliste → optimisation anti-surapprentissage → paper trading → testnet → (réel).

> ⚠️ Projet technique et pédagogique, pas un conseil financier. La plupart des stratégies simples
> **ne battent pas** le buy & hold une fois les frais comptés. Le bot est conçu pour te le prouver honnêtement.

## Architecture

```
tradebot/
├── config.yaml          # tous les réglages (aucun secret)
├── .env.example         # modèle des secrets (clés API, Telegram)
├── tradebot/
│   ├── data.py          # téléchargement OHLCV via ccxt → data/*.csv
│   ├── indicators.py    # EMA, RSI
│   ├── strategy.py      # croisement EMA + filtre RSI → signaux entry/exit
│   ├── backtest.py      # moteur événementiel : frais, slippage, SL/TP, métriques
│   ├── optimize.py      # grille sur l'entraînement, verdict sur le test
│   ├── research.py      # comparaison de variantes (paires, mode d'entrée)
│   ├── ml.py            # features, cible, walk-forward, modèle (v3)
│   ├── ml_backtest.py   # règles vs ML hors échantillon
│   ├── broker.py        # PaperBroker (simulation) / ExchangeBroker (ccxt)
│   ├── live.py          # boucle continue + garde-fous
│   ├── notifier.py      # alertes Telegram
│   └── cli.py           # python -m tradebot …
├── tests/               # 28 tests pytest (anti-lookahead, frais, broker, boucle live…)
├── Dockerfile
└── docker-compose.yml
```

## Multi-crypto

Les paires sont listées dans `config.yaml` (`symbols:`), toutes dans la même devise (EUR).
- Le capital est découpé en **poches égales**, une par paire, en backtest comme en live.
- L'optimisation cherche **un seul jeu de paramètres** pour tout le portefeuille : plus robuste
  que des réglages sur mesure par crypto (qui collent au passé).
- Le kill switch surveille la perte **totale** du portefeuille et solde toutes les positions.
- Une paire en erreur (ordre trop petit, API) n'empêche pas les autres de tourner.
- Sur OKX, ta clé API doit autoriser **chaque** crypto de la liste (champ « Crypto »).

## Machine learning (v3)

Stratégie alternative (`strategy.type: ml`) : un modèle de gradient boosting (scikit-learn),
appris sur **toutes les paires à la fois**, prédit la probabilité d'une hausse de plus de 1 %
dans les 24h. Achat au-dessus de `ml.entry_proba`, vente sous `ml.exit_proba`, avec les mêmes
stop-loss, take-profit et kill switch que les règles.

Garde-fous spécifiques au ML :
- **Walk-forward** : entraînement sur le passé, prédiction de la période suivante, réentraînement
  tous les ~90 jours ; aucune prédiction n'est faite sur des données vues à l'entraînement.
- **Embargo** de 24h entre fin d'entraînement et période prédite (la cible regarde 24h devant).
- **Modèle très régularisé** (arbres de profondeur 2) : un modèle plus riche apprenait par cœur
  (AUC 0.90 en entraînement, 0.49 hors échantillon).
- **Tests de contrôle** : le modèle doit trouver un signal planté (AUC ≈ 0.61) et ne rien trouver
  sur du hasard pur (AUC ≈ 0.50, zéro trade).

```bash
python -m tradebot ml-backtest   # règles vs ML sur la même période jamais vue
python -m tradebot ml-train      # modèle final → models/ml_model.joblib
```

## Trois bots en parallèle (paper trading)

| Service Docker | Config | Stratégie | Bougies |
|---|---|---|---|
| `tradebot` | `config.yaml` | Règles : croisement EMA + filtre de tendance (bot principal, commandes Telegram) | 4h |
| `tradebot-ml` | `config-ml.yaml` | Machine learning, seuil 0.60 (messages `[ML]`) | 4h |
| `tradebot-court` | `config-court.yaml` | Retour à la moyenne : achète une chute (RSI < 30) en tendance haussière, revend au rebond, SL -2 %, TP +3 %, 24h max ; achat et take-profit en **ordres limites** (frais maker, pas de slippage) (messages `[COURT]`) | 1h |

| `tradebot-matieres` | `config-matieres.yaml` | Suivi de tendance (EMA 20/100 + tendance 200 jours) sur 9 matières premières : or, argent, cuivre, platine, WTI, Brent, gasoil, essence, gaz naturel ; prix Yahoo Finance (messages `[MATIÈRES]`) | 1 jour |

Chacun a son argent fictif (`state/`, `state-ml/`, `state-court/`) : on compare en conditions réelles.

## MetaTrader 5 (PC Windows)

`config-mt5.yaml` envoie les ordres de la stratégie journalière (or, argent) sur un compte MT5.
Le terminal MetaTrader 5 **Windows** doit être ouvert et connecté ; le bot tourne dans le Python
Windows (`pip install -r requirements.txt MetaTrader5`).

- compte **démo** obligatoire (refus d'un compte réel sans `I_UNDERSTAND_REAL_MONEY=yes`) ;
- taille fixe (0,01 lot par défaut), stop-loss transmis au courtier avec chaque ordre ;
- le bot ne touche qu'à ses propres positions (numéro « magic ») ;
- `python -m tradebot -c config-mt5.yaml mt5-test` : ouvre et referme 0,01 lot pour vérifier la connexion.

## Déploiement automatique

Sur le serveur, `deploy/auto-update.sh` tourne toutes les 10 minutes (cron). À chaque nouveau commit
sur `main` : reconstruction de l'image, **tests lancés dans le conteneur**, puis redémarrage des bots.
Si un test échoue, retour automatique à la version précédente. Notification Telegram dans les deux cas.
Les secrets (`.env`), soldes (`state*/`), données et modèles ne sont jamais touchés.

## Garde-fous intégrés

| Risque | Protection |
|---|---|
| Regard dans le futur | signal sur la clôture, exécution à l'ouverture suivante, testé |
| Backtest trop beau | frais + slippage, stop testé avant take-profit dans la même bougie |
| Surapprentissage | 30 % les plus récents réservés au test, jamais optimisés |
| Grosse perte | stop-loss, plafond par trade, **kill switch** sur perte totale |
| Vendre tes propres cryptos | le bot ne vend que ce qu'il a acheté (état JSON) |
| Argent réel par erreur | mode `live` bloqué sans `I_UNDERSTAND_REAL_MONEY=yes` |
| Crash / redémarrage | état sauvegardé de façon atomique, reprise automatique |
| Plantage réseau | erreurs catchées, backoff, alerte Telegram |

## Commandes

```bash
python -m tradebot download     # historique depuis backtest.since
python -m tradebot backtest     # métriques train / test / complet + reports/equity.png
python -m tradebot optimize     # grille → reports/optimisation.csv
python -m tradebot live --once  # un seul tour (test)
python -m tradebot live         # boucle continue (mode défini dans config.yaml)
python -m pytest -q             # tests
```

## Mise en route

### 1. Installation (WSL / Ubuntu)
```bash
cd tradebot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q             # doit afficher 28 passed
cp .env.example .env
```

### 2. Données et backtest
```bash
python -m tradebot download
python -m tradebot backtest
python -m tradebot optimize
```
Lis **la section TEST** : c'est la seule qui compte. Compare `rendement_%` avec `buy_and_hold_%`,
regarde `max_drawdown_%` et `profit_factor` (> 1,3 = intéressant, < 1 = perdant).

### 3. Paper trading (aucune clé, vrais prix)
`mode: paper` dans config.yaml, puis `python -m tradebot live`. Laisse tourner **au moins 2 à 4 semaines**.
Suivi : `tail -f logs/bot.log` et `state/paper_state.json`.

### 4. Mode démo OKX (vrais ordres, argent fictif)
Binance n'est plus autorisé en France depuis le 1er juillet 2026 (pas d'agrément MiCA).
Le bot utilise OKX, agréé MiCA, mais tout exchange ccxt fonctionne (`exchange: kraken`, `coinbase`, `bitvavo`…).
1. Crée ton compte OKX (vérification d'identité obligatoire).
2. Passe en **Demo trading**, puis crée une clé API *de démo* (droits lecture + trade, pas de retrait) avec une passphrase.
3. Remplis `.env` : `EXCHANGE_API_KEY`, `EXCHANGE_API_SECRET`, `EXCHANGE_API_PASSWORD`.
4. `mode: testnet` → `python -m tradebot live --once`, puis `python -m tradebot live`.
5. Si la connexion échoue
   : le bot utilise `exchange: myokx` (OKX Europe) ; essaie `okx` si ton compte est sur okx.com.

### 5. Telegram (optionnel)
@BotFather → `/newbot` → token. Envoie un message à ton bot, récupère ton chat id via @userinfobot.
Remplis `TELEGRAM_TOKEN` et `TELEGRAM_CHAT_ID`.

### 6. Hébergement 24 h/24
```bash
docker compose up -d --build
docker compose logs -f
```
Sur ton PC ou sur une VM gratuite (Oracle Cloud Always Free). Pense à vérifier que l'exchange
accepte les requêtes depuis la région de la VM.

### 7. Argent réel (si et seulement si)
Seulement si le paper/testnet confirme le backtest sur plusieurs semaines. Clé API **sans droit de retrait**,
idéalement restreinte à l'IP du serveur, sur une plateforme agréée MiCA (liste blanche AMF), petit `max_quote_per_trade`, `max_total_loss_quote` serré,
`mode: live` + `I_UNDERSTAND_REAL_MONEY=yes`. Côté fiscalité française : les plus-values crypto se déclarent
(formulaire 2086) et les comptes d'exchanges étrangers aussi (3916-bis).
Vérifie l'agrément de ta plateforme sur la liste blanche de l'AMF avant d'y déposer un euro.

## Pistes d'amélioration (portfolio ML)
- Ajouter un modèle ML (LightGBM sur features techniques) dans `strategy.py`, validé en walk-forward
- Walk-forward multi-fenêtres au lieu d'un seul split
- Dashboard Streamlit branché sur `state/` et `logs/`
- Base de données (SQLite/Postgres) pour l'historique des trades
- CI GitHub Actions qui lance `pytest` à chaque push
