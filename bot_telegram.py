import html
import json
import math
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# =====================================================================
# CONFIGURATION COMPTE PROP FIRM (The5ers Growth 5K)
# =====================================================================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

CAPITAL = 5000.0
CONVERT_EUR = True           # True = € | False = $ (bascule à False le jour de l'achat The5ers en USD)
RISK_GOLD_PCT = 0.50         # 0.50 % = 25 €/$/trade sur 5K
RISK_BTC_PCT = 0.70          # 0.70 % = 35 €/$/trade sur 5K
BTC_MAX_LEV = 0.60           # 0.60x pour The5ers Growth | 2.0x pour High Stakes

# Règles strictes prop firm
MAX_DRAWDOWN = 300.0         # 6 % fixe -> plancher 4 700
DAILY_LOSS_LIMIT = 150.0     # 3 % / jour (liquidation prop firm)
DAILY_SAFETY_STOP = 120.0    # Coupe-circuit interne avant -150
PROFIT_TARGET = 500.0        # +10 % -> objectif 5 500
MAX_OPEN_TRADES = 2          # Max 1 Or + 1 BTC simultanés

# Frais, spread et slippage simulés (aller-retour)
GOLD_FEE_PER_OZ = 0.30       # $ / once aller-retour
BTC_FEE_PCT = 0.0008         # 0.08 % du notionnel aller-retour

# Paramètres opérationnels
REPORT_HOUR_PARIS = 22
ERROR_ALERT_AFTER = 4        # Alerte Telegram après 4 échecs consécutifs (~1 h)
MAX_ENTRY_AGE_MIN = 25       # Refuse les nouvelles entrées périmées
MAX_CATCHUP_IDLE = 4         # Rattrapage max sans position ouverte
MAX_CATCHUP_OPEN = 96        # Rattrapage max (24 h) avec position ouverte
MAX_HISTORY = 200
STATE_FILE = "state.json"
CHART_FILE = "trade_chart.png"

# Paramètres de la stratégie BTC (valeurs d'origine validées)
BTC_MAX_DAY_TRADES = 2
BTC_MIN_SQ_BARS = 6
BTC_ADX_MIN = 14.0
BTC_RVOL_MIN = 1.15
BTC_TRAIL_ATR = 2.5
BTC_TRAIL_NOTIF_ATR = 0.15

TZ_NY = ZoneInfo("America/New_York")
TZ_PARIS = ZoneInfo("Europe/Paris")
CUR = "€" if CONVERT_EUR else "$"


# =====================================================================
# TELEGRAM (TEXTE + PHOTO)
# =====================================================================
def telegram_enabled() -> bool:
    return bool(TELEGRAM_TOKEN and TELEGRAM_CHAT_ID and "COLLE_TON" not in TELEGRAM_TOKEN)


def send_telegram(msg: str) -> bool:
    if not telegram_enabled():
        print("[Telegram simulé]\n" + msg)
        return True
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        r = requests.post(
            url,
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": msg,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        if not r.ok:
            print(f"[Telegram sendMessage] {r.status_code}: {r.text[:250]}")
            return False
        return True
    except Exception as exc:
        print(f"[Telegram sendMessage] exception: {exc}")
        return False


def send_telegram_photo(image_path: str, caption: str) -> bool:
    safe_caption = caption[:1000]
    if not telegram_enabled():
        print(f"[Telegram Photo simulée: {image_path}]\n{safe_caption}")
        return True
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    try:
        with open(image_path, "rb") as img:
            r = requests.post(
                url,
                data={
                    "chat_id": TELEGRAM_CHAT_ID,
                    "caption": safe_caption,
                    "parse_mode": "HTML",
                },
                files={"photo": img},
                timeout=30,
            )
        if not r.ok:
            print(f"[Telegram sendPhoto] {r.status_code}: {r.text[:250]}")
            return send_telegram(safe_caption)
        return True
    except Exception as exc:
        print(f"[Telegram sendPhoto] exception: {exc}")
        return send_telegram(safe_caption)


# =====================================================================
# ÉTAT (state.json) — ÉCRITURE ATOMIQUE ET MIGRATION DOUCE
# =====================================================================
def default_state() -> dict:
    today_p = datetime.now(TZ_PARIS).strftime("%Y-%m-%d")
    return {
        "gold": {
            "pos": 0,
            "be": False,
            "week_key": "",
            "week_done": False,
            "week_trades": 0,
            "sig_day": "",
            "last_bar": "",
            "last_price": 0.0,
            "err": 0,
            "err_notified": False,
        },
        "btc": {
            "pos": 0,
            "be": False,
            "day_key": "",
            "day_trades": 0,
            "last_bar": "",
            "last_price": 0.0,
            "err": 0,
            "err_notified": False,
        },
        "account": {
            "start_capital": float(CAPITAL),
            "balance": float(CAPITAL),
            "peak_balance": float(CAPITAL),
            "max_dd": 0.0,
            "total_pnl": 0.0,
            "total_r": 0.0,
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "breakevens": 0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "day_paris": today_p,
            "day_start_balance": float(CAPITAL),
            "day_pnl": 0.0,
            "day_r": 0.0,
            "day_locked": False,
            "status": "ACTIVE",
            "last_daily_report": "",
            "today_trades": [],
            "history": [],
        },
    }


def ensure_state(raw: dict) -> dict:
    base = default_state()
    if not isinstance(raw, dict):
        return base
    for section in ("gold", "btc", "account"):
        if isinstance(raw.get(section), dict):
            for k, v in base[section].items():
                if k not in raw[section]:
                    raw[section][k] = v
        else:
            raw[section] = base[section]
    return raw


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return ensure_state(json.load(f))
        except Exception as exc:
            print(f"[STATE] Erreur lecture {STATE_FILE} ({exc}), réinitialisation.")
    return default_state()


def save_state(state: dict) -> None:
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp, STATE_FILE)


def track_error(state: dict, key: str, label: str, exc: Exception | None) -> bool:
    """Envoie une alerte Telegram unique après ERROR_ALERT_AFTER échecs d'affilée."""
    s = state[key]
    if exc is None:
        if int(s.get("err", 0)) != 0 or bool(s.get("err_notified", False)):
            s["err"] = 0
            s["err_notified"] = False
            return True
        return False

    s["err"] = int(s.get("err", 0)) + 1
    if s["err"] >= ERROR_ALERT_AFTER and not bool(s.get("err_notified", False)):
        err_txt = html.escape(str(exc)[:200])
        sent = send_telegram(
            f"⚠️ <b>{html.escape(label)}</b> : {s['err']} échecs d'affilée.\n"
            f"<code>{err_txt}</code>"
        )
        if sent:
            s["err_notified"] = True
    return True


# =====================================================================
# INDICATEURS MATHÉMATIQUES (IDENTIQUES PINE SCRIPT V6)
# =====================================================================
def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def rma(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(alpha=1.0 / length, adjust=False).mean()


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return rma(tr, length)


def tr_sma(df: pd.DataFrame, length: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(length).mean()


def linreg_last(series: pd.Series, length: int = 20) -> pd.Series:
    x = np.arange(length, dtype=float)
    x_mean = x.mean()
    denom = ((x - x_mean) ** 2).sum()

    def calc(vals):
        y_mean = vals.mean()
        slope = ((x - x_mean) * (vals - y_mean)).sum() / denom
        intercept = y_mean - slope * x_mean
        return intercept + slope * (length - 1)

    return series.rolling(length).apply(calc, raw=True)


def dmi_adx(df: pd.DataFrame, length: int = 14):
    up = df["High"].diff()
    down = -df["Low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    atr_v = atr(df, length).replace(0, np.nan)
    di_p = 100.0 * rma(plus_dm, length) / atr_v
    di_m = 100.0 * rma(minus_dm, length) / atr_v
    dx = 100.0 * (di_p - di_m).abs() / (di_p + di_m).replace(0, np.nan)
    adx = rma(dx.fillna(0.0), length)
    return di_p.fillna(0.0), di_m.fillna(0.0), adx.fillna(0.0)


# =====================================================================
# DONNÉES DE MARCHÉ (NORMALISÉES EN UTC, BOUGIES CLÔTURÉES UNIQUEMENT)
# =====================================================================
def normalize_df(df: pd.DataFrame, tf_minutes: int) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    keep = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    df = df[keep].dropna(subset=["Open", "High", "Low", "Close"])
    if df.empty:
        return df
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    now_utc = datetime.now(timezone.utc)
    last_ts = df.index[-1].to_pydatetime()
    if (now_utc - last_ts).total_seconds() < tf_minutes * 60 - 15:
        df = df.iloc[:-1]
    return df


def get_eurusd() -> float:
    if not CONVERT_EUR:
        return 1.0
    try:
        hist = yf.Ticker("EURUSD=X").history(period="5d", interval="1h")
        if hist is not None and not hist.empty:
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)
            val = float(hist["Close"].iloc[-1])
            if math.isfinite(val) and 0.7 < val < 1.8:
                return val
    except Exception as exc:
        print(f"[FX] Fallback EURUSD=1.08 ({exc})")
    return 1.08


def get_gold_data():
    df15 = normalize_df(yf.Ticker("GC=F").history(period="1mo", interval="15m"), 15)
    df1h = normalize_df(yf.Ticker("GC=F").history(period="60d", interval="1h"), 60)
    spot_offset = 0.0
    try:
        spot = yf.Ticker("XAUUSD=X").fast_info.get("lastPrice")
        if spot is not None and not df15.empty:
            last_c = float(df15["Close"].iloc[-1])
            cand = float(spot) - last_c
            if math.isfinite(cand) and abs(cand) < last_c * 0.05:
                spot_offset = cand
    except Exception:
        spot_offset = 0.0
    return df15, df1h, spot_offset


def get_kraken_ohlc(interval_min: int) -> pd.DataFrame:
    url = f"https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval={interval_min}"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    r = resp.json()
    if r.get("error"):
        raise RuntimeError(f"Kraken API error: {r['error']}")
    res = r["result"]
    key = next(k for k in res.keys() if k != "last")
    cols = ["Time", "Open", "High", "Low", "Close", "VWAP", "Volume", "Count"]
    df = pd.DataFrame(res[key], columns=cols)
    df["Time"] = pd.to_datetime(df
