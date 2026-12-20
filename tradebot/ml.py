"""Stratégie machine learning.

Un seul modèle (gradient boosting) appris sur TOUTES les paires à la fois : il prédit la
probabilité que le prix monte de plus de `target_return` dans les `horizon_bars` bougies
suivantes. Les features ne regardent QUE le passé ; seule la cible regarde le futur, et
elle ne sert qu'à l'entraînement.

Validation walk-forward : on entraîne sur le passé, on prédit la période suivante, on
avance, on réentraîne… Avec un "embargo" de `horizon_bars` bougies entre la fin de
l'entraînement et le début de la prédiction, pour qu'aucune cible d'entraînement ne
chevauche la période prédite (sinon le modèle "verrait" le futur)."""
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .indicators import ema, rsi

DEFAULTS = {
    "horizon_bars": 6,          # 6 bougies de 4h = 24h
    "target_return": 0.01,      # cible : +1 % sur l'horizon
    "entry_proba": 0.55,
    "exit_proba": 0.45,
    "use_trend_filter": False,
    "min_train_bars": 2190,     # 1 an de bougies 4h avant la 1re prédiction
    "retrain_every_bars": 540,  # réentraînement tous les ~90 jours
    "model_path": "models/ml_model.joblib",
}


def ml_cfg(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("ml") or {})}


# ---------------------------------------------------------------- features / cible
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    logret = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    for n in (1, 3, 6, 12, 24, 48):
        f[f"ret_{n}"] = c.pct_change(n)
    f["vol_12"] = logret.rolling(12).std()
    f["vol_48"] = logret.rolling(48).std()
    f["vol_ratio"] = f["vol_12"] / f["vol_48"]
    f["rsi_14"] = rsi(c, 14) / 100
    for n in (20, 50, 200):
        f[f"dist_ema_{n}"] = c / ema(c, n) - 1
    f["ema_8_50"] = ema(c, 8) / ema(c, 50) - 1
    prev_c = c.shift(1)
    true_range = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    f["atr_pct"] = true_range.rolling(14).mean() / c
    lo48, hi48 = l.rolling(48).min(), h.rolling(48).max()
    f["range_pos_48"] = (c - lo48) / (hi48 - lo48)
    f["dist_high_200"] = c / h.rolling(200).max() - 1
    f["dist_low_200"] = c / l.rolling(200).min() - 1
    v_std = v.rolling(48).std()
    f["volume_z"] = ((v - v.rolling(48).mean()) / v_std).where(v_std > 0, 0.0)
    return f.replace([np.inf, -np.inf], np.nan)


FEATURES = list(make_features(pd.DataFrame(
    {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]})).columns)


def make_labels(df: pd.DataFrame, horizon: int, target: float) -> pd.Series:
    fwd = df["close"].shift(-horizon) / df["close"] - 1
    y = (fwd > target).astype(float)
    return y.where(fwd.notna())


def new_model() -> HistGradientBoostingClassifier:
    # Volontairement simple et très régularisé : sur des données de marché bruitées,
    # un modèle trop riche apprend le bruit.
    # Arbres de profondeur 2, apprentissage lent, forte pénalité, la moitié des features
    # tirée au hasard à chaque arbre : testé contre des réglages plus riches, qui
    # apprenaient par cœur (AUC 0.90 sur l'entraînement, 0.49 sur des données nouvelles).
    return HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.03, max_depth=2, min_samples_leaf=500,
        l2_regularization=20.0, max_features=0.5, random_state=42)


def build_dataset(data: dict[str, pd.DataFrame], mc: dict) -> pd.DataFrame:
    frames = []
    for sym, df in data.items():
        d = make_features(df)
        d["_y"] = make_labels(df, mc["horizon_bars"], mc["target_return"])
        d["_sym"] = sym
        frames.append(d)
    return pd.concat(frames).sort_index(kind="stable")


# ---------------------------------------------------------------- walk-forward
def walk_forward(data: dict[str, pd.DataFrame], mc: dict):
    """Renvoie (probas hors échantillon par paire, début de la période hors échantillon,
    AUC hors échantillon, liste des plis)."""
    ds = build_dataset(data, mc)
    times = ds.index.unique().sort_values()
    H, start, step = mc["horizon_bars"], mc["min_train_bars"], mc["retrain_every_bars"]
    if len(times) <= start + H:
        raise SystemExit(f"Pas assez d'historique : {len(times)} bougies, il en faut > {start + H}.")

    t = ds.index.tz_convert(None).to_numpy()  # dates UTC sans fuseau, comparables aux bornes ci-dessous
    X = ds[FEATURES].to_numpy()
    y = ds["_y"].to_numpy()
    proba = np.full(len(ds), np.nan)
    folds = []
    for k in range(start, len(times), step):
        fold_start = times[k]
        fold_end = times[k + step] if k + step < len(times) else None
        train_end = times[k - H]  # embargo : la cible d'une ligne d'entraînement finit avant fold_start
        tr = (t < train_end.tz_convert(None).to_datetime64()) & ~np.isnan(y)
        te = (t >= fold_start.tz_convert(None).to_datetime64()) & (True if fold_end is None else t < fold_end.tz_convert(None).to_datetime64())
        if tr.sum() < 500 or te.sum() == 0:
            continue
        model = new_model().fit(X[tr], y[tr])
        proba[te] = model.predict_proba(X[te])[:, 1]
        folds.append({"train_end": train_end, "fold_start": fold_start, "fold_end": fold_end,
                      "n_train": int(tr.sum()), "n_test": int(te.sum())})

    ds["_proba"] = proba
    ok = ~np.isnan(proba) & ~np.isnan(y)  # tableaux numpy : l'index (dates) a des doublons entre paires
    auc = float(roc_auc_score(y[ok], proba[ok])) if ok.any() and len(np.unique(y[ok])) > 1 else float("nan")
    per_symbol = {s: g["_proba"] for s, g in ds.groupby("_sym")}
    return per_symbol, times[start], auc, folds


# ---------------------------------------------------------------- modèle final
def train_final(data: dict[str, pd.DataFrame], mc: dict) -> dict:
    ds = build_dataset(data, mc).dropna(subset=["_y"])
    model = new_model().fit(ds[FEATURES].to_numpy(), ds["_y"].to_numpy())
    bundle = {"model": model, "features": FEATURES, "horizon_bars": mc["horizon_bars"],
              "target_return": mc["target_return"], "symbols": sorted(data),
              "trained_until": str(ds.index.max()), "n_rows": len(ds),
              "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path = Path(mc["model_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def load_model(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Modèle introuvable ({p}). Lance d'abord : python -m tradebot ml-train")
    return joblib.load(p)


def predict_last(bundle: dict, df: pd.DataFrame) -> float:
    """Probabilité pour la dernière bougie clôturée de df."""
    feats = make_features(df)[bundle["features"]].iloc[[-1]]
    return float(bundle["model"].predict_proba(feats.to_numpy())[:, 1][0])
