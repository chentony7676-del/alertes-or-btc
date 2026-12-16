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
            f"Dernière erreur : <code>{err_txt}</code>"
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
    df["Time"] = pd.to_datetime(df["Time"], unit="s", utc=True)
    df.set_index("Time", inplace=True)
    for c in ("Open", "High", "Low", "Close", "Volume"):
        df[c] = df[c].astype(float)
    return normalize_df(df[["Open", "High", "Low", "Close", "Volume"]], interval_min)


def get_new_bars(df: pd.DataFrame, last_bar_str: str, has_open_pos: bool):
    if df.empty:
        return [], False
    if not last_bar_str:
        return [], True
    try:
        last_ts = pd.Timestamp(last_bar_str)
        last_ts = last_ts.tz_localize("UTC") if last_ts.tz is None else last_ts.tz_convert("UTC")
    except Exception:
        return [], True
    newer = df.index[df.index > last_ts]
    if len(newer) == 0:
        return [], False
    cap = MAX_CATCHUP_OPEN if has_open_pos else MAX_CATCHUP_IDLE
    return list(newer[-cap:]), False


# =====================================================================
# RÈGLES PROP FIRM, PNL ET JOURNAL DE PAPER TRADING
# =====================================================================
def open_trade_count(state: dict) -> int:
    return int(int(state["gold"].get("pos", 0)) != 0) + int(int(state["btc"].get("pos", 0)) != 0)


def floating_pnl_acc(pos_dict: dict, asset: str, cur_price: float, fx_rate: float) -> float:
    d = int(pos_dict["pos"])
    entry = float(pos_dict["entry"])
    lots = float(pos_dict["lots"])
    if asset == "XAUUSD":
        return (lots * 100.0 * ((cur_price - entry) * d - GOLD_FEE_PER_OZ)) / fx_rate
    fee_usd = ((entry + cur_price) * 0.5) * BTC_FEE_PCT
    return (lots * ((cur_price - entry) * d - fee_usd)) / fx_rate


def other_position_float(state: dict, other_key: str, asset: str, fx_rate: float) -> float:
    p = state[other_key]
    if int(p.get("pos", 0)) == 0 or "lots" not in p or "entry" not in p:
        return 0.0
    raw_px = float(p.get("last_price", 0.0))
    cur_px = raw_px if raw_px > 0 else float(p["entry"])
    return floating_pnl_acc(p, asset, cur_px, fx_rate)


def worst_open_pnl(state: dict, fx_rate: float) -> float:
    """Perte latente max si chaque position ouverte touche son SL actuel (frais inclus, plafonnée à 0)."""
    total = 0.0
    g = state["gold"]
    if int(g.get("pos", 0)) != 0 and "lots" in g and "sl" in g and "entry" in g:
        d = int(g["pos"])
        pnl_usd = float(g["lots"]) * 100.0 * (
            (float(g["sl"]) - float(g["entry"])) * d - GOLD_FEE_PER_OZ
        )
        total += min(0.0, pnl_usd / fx_rate)
    b = state["btc"]
    if int(b.get("pos", 0)) != 0 and "lots" in b and "sl" in b and "entry" in b:
        d = int(b["pos"])
        entry = float(b["entry"])
        sl = float(b["sl"])
        fee_usd = ((entry + sl) * 0.5) * BTC_FEE_PCT
        pnl_usd = float(b["lots"]) * ((sl - entry) * d - fee_usd)
        total += min(0.0, pnl_usd / fx_rate)
    return total


def can_open_trade(state: dict, planned_risk_acc: float, fx_rate: float) -> tuple[bool, str]:
    acc = state["account"]
    if acc["status"] != "ACTIVE":
        return False, f"compte {acc['status']}"
    if acc["day_locked"]:
        return False, "limite journalière de sécurité atteinte"
    if open_trade_count(state) >= MAX_OPEN_TRADES:
        return False, "nombre max de positions simultanées atteint"

    w_open = worst_open_pnl(state, fx_rate)
    worst_day_pnl = float(acc["day_pnl"]) + w_open - planned_risk_acc
    if worst_day_pnl <= -DAILY_SAFETY_STOP:
        return False, f"risque cumulé jour ({worst_day_pnl:+.0f} {CUR}) proche de -{DAILY_LOSS_LIMIT:.0f} {CUR}"

    floor = float(acc["start_capital"]) - MAX_DRAWDOWN
    worst_bal = float(acc["balance"]) + w_open - planned_risk_acc
    if worst_bal <= floor:
        return False, f"risque drawdown max (pire cas {worst_bal:.0f} {CUR} sous {floor:.0f} {CUR})"

    return True, "OK"


def record_trade_open(
    state: dict,
    trade_id: str,
    asset: str,
    side_txt: str,
    lots: float,
    entry: float,
    sl: float,
    tp,
    risk_acc: float,
) -> None:
    acc = state["account"]
    acc["today_trades"].append(
        {
            "id": trade_id,
            "asset": asset,
            "side": side_txt,
            "lots": round(float(lots), 2),
            "entry": float(entry),
            "sl": float(sl),
            "tp": float(tp) if tp is not None else None,
            "risk": round(float(risk_acc), 2),
            "status": "OPEN",
            "open_time": datetime.now(TZ_PARIS).strftime("%H:%M"),
            "exit": None,
            "reason": "",
            "pnl": 0.0,
            "r": 0.0,
            "close_time": "",
        }
    )


def record_trade_close(
    state: dict,
    trade_id: str,
    asset: str,
    side_txt: str,
    lots: float,
    entry: float,
    exit_px: float,
    risk_acc: float,
    pnl_acc: float,
    r_res: float,
    reason: str,
) -> None:
    acc = state["account"]
    pnl_acc = round(float(pnl_acc), 2)
    r_res = round(float(r_res), 2)

    acc["balance"] = round(float(acc["balance"]) + pnl_acc, 2)
    acc["total_pnl"] = round(float(acc["balance"]) - float(acc["start_capital"]), 2)
    acc["total_r"] = round(float(acc["total_r"]) + r_res, 2)
    acc["day_pnl"] = round(float(acc["day_pnl"]) + pnl_acc, 2)
    acc["day_r"] = round(float(acc["day_r"]) + r_res, 2)
    acc["total_trades"] = int(acc["total_trades"]) + 1

    if r_res > 0.05:
        acc["wins"] = int(acc["wins"]) + 1
    elif r_res < -0.05:
        acc["losses"] = int(acc["losses"]) + 1
    else:
        acc["breakevens"] = int(acc["breakevens"]) + 1

    if pnl_acc > 0:
        acc["gross_profit"] = round(float(acc["gross_profit"]) + pnl_acc, 2)
    elif pnl_acc < 0:
        acc["gross_loss"] = round(float(acc["gross_loss"]) + abs(pnl_acc), 2)

    if acc["balance"] > float(acc["peak_balance"]):
        acc["peak_balance"] = float(acc["balance"])

    dd_from_peak = float(acc["peak_balance"]) - float(acc["balance"])
    dd_from_start = float(acc["start_capital"]) - float(acc["balance"])
    cur_dd = max(dd_from_peak, dd_from_start, 0.0)
    if cur_dd > float(acc["max_dd"]):
        acc["max_dd"] = round(cur_dd, 2)

    close_hm = datetime.now(TZ_PARIS).strftime("%H:%M")
    matched = False
    for t in acc["today_trades"]:
        if t.get("id") == trade_id:
            t.update(
                {
                    "status": "CLOSED",
                    "exit": float(exit_px),
                    "reason": reason,
                    "pnl": pnl_acc,
                    "r": r_res,
                    "close_time": close_hm,
                }
            )
            matched = True
            break
    if not matched:
        acc["today_trades"].append(
            {
                "id": trade_id,
                "asset": asset,
                "side": side_txt,
                "lots": round(float(lots), 2),
                "entry": float(entry),
                "exit": float(exit_px),
                "risk": round(float(risk_acc), 2),
                "status": "CLOSED",
                "open_time": "veille",
                "close_time": close_hm,
                "reason": reason,
                "pnl": pnl_acc,
                "r": r_res,
            }
        )

    acc["history"].append(
        {
            "date": datetime.now(TZ_PARIS).strftime("%Y-%m-%d %H:%M"),
            "asset": asset,
            "side": side_txt,
            "lots": round(float(lots), 2),
            "entry": float(entry),
            "exit": float(exit_px),
            "reason": reason,
            "pnl": pnl_acc,
            "r": r_res,
            "balance": float(acc["balance"]),
        }
    )
    acc["history"] = acc["history"][-MAX_HISTORY:]

    # Verrous prop firm
    if acc["day_pnl"] <= -DAILY_SAFETY_STOP and not acc["day_locked"]:
        acc["day_locked"] = True
        send_telegram(
            f"🛑 <b>COUPE-CIRCUIT JOURNALIER ACTIVÉ</b>\n"
            f"Perte du jour : <b>{acc['day_pnl']:+.2f} {CUR}</b>\n"
            f"Plus aucun trade aujourd'hui pour protéger la limite de -{DAILY_LOSS_LIMIT:.0f} {CUR}."
        )

    floor = float(acc["start_capital"]) - MAX_DRAWDOWN
    target = float(acc["start_capital"]) + PROFIT_TARGET
    if acc["balance"] <= floor and acc["status"] == "ACTIVE":
        acc["status"] = "FAILED"
        send_telegram(
            f"⛔ <b>CHALLENGE ÉCHOUÉ (SIMULATION)</b>\n"
            f"Solde : <b>{acc['balance']:.2f} {CUR}</b> (plancher {floor:.0f} {CUR})\n"
            f"Supprime <code>state.json</code> sur GitHub pour relancer un cycle propre à {CAPITAL:.0f} {CUR}."
        )
    elif acc["balance"] >= target and acc["status"] == "ACTIVE":
        acc["status"] = "PASSED"
        send_telegram(
            f"🏆 <b>OBJECTIF PROP FIRM ATTEINT (SIMULATION)</b>\n"
            f"Solde : <b>{acc['balance']:.2f} {CUR}</b> (+{PROFIT_TARGET:.0f} {CUR})\n"
            f"Trades : {acc['total_trades']} | DD max : -{acc['max_dd']:.2f} {CUR}"
        )


def prop_stats_block(acc: dict) -> str:
    n = int(acc["total_trades"])
    wr = (int(acc["wins"]) / n * 100.0) if n > 0 else 0.0
    if float(acc["gross_loss"]) > 0:
        pf_str = f"{float(acc['gross_profit']) / float(acc['gross_loss']):.2f}"
    elif float(acc["gross_profit"]) > 0:
        pf_str = "∞"
    else:
        pf_str = "-"
    dd_left = float(acc["balance"]) - (float(acc["start_capital"]) - MAX_DRAWDOWN)
    target_left = max(0.0, (float(acc["start_capital"]) + PROFIT_TARGET) - float(acc["balance"]))
    return (
        f"Solde : <b>{acc['balance']:.2f} {CUR}</b> ({acc['total_pnl']:+.2f} {CUR} | {acc['total_r']:+.2f} R)\n"
        f"Win Rate : <b>{wr:.1f}%</b> ({acc['wins']}G / {acc['losses']}P / {acc['breakevens']}BE) | PF : {pf_str}\n"
        f"DD max : -{acc['max_dd']:.2f} {CUR} | Marge -{MAX_DRAWDOWN:.0f} : <b>{dd_left:.2f} {CUR}</b>\n"
        f"Objectif +{PROFIT_TARGET:.0f} : reste {target_left:.2f} {CUR} | Statut : <b>{acc['status']}</b>"
    )


# =====================================================================
# GÉNÉRATION DU GRAPHIQUE BOUGIES M15 (sendPhoto)
# =====================================================================
def generate_trade_chart(
    df15: pd.DataFrame,
    exit_ts,
    offset: float,
    asset: str,
    side_dir: int,
    lots: float,
    entry: float,
    init_sl: float,
    final_sl: float,
    tp,
    exit_px: float,
    entry_bar_str: str,
    r_res: float,
    pnl_acc: float,
    reason: str,
    ma_col: str,
    ma_label: str,
    dec: int,
    out_path: str = CHART_FILE,
) -> bool:
    try:
        sub_all = df15[df15.index <= exit_ts]
        if len(sub_all) < 10:
            return False

        # Localisation de la bougie d'entrée dans la série complète
        entry_in_window = False
        entry_abs_pos = max(0, len(sub_all) - 15)
        if entry_bar_str:
            try:
                et = pd.Timestamp(entry_bar_str)
                et = et.tz_localize("UTC") if et.tz is None else et.tz_convert("UTC")
                pos_arr = np.where(sub_all.index >= et)[0]
                if len(pos_arr) > 0:
                    entry_abs_pos = int(pos_arr[0])
                    entry_in_window = True
            except Exception:
                pass

        # Fenêtre adaptative : 60 bougies min, élargie jusqu'à 120 pour inclure l'entrée
        win_start = min(max(0, len(sub_all) - 60), max(0, entry_abs_pos - 6))
        win_start = max(win_start, len(sub_all) - 120)
        window = sub_all.iloc[win_start:].copy()
        n = len(window)
        xs = np.arange(n)
        entry_in_window = entry_in_window and (entry_abs_pos >= win_start)
        entry_idx = max(0, entry_abs_pos - win_start)
        exit_idx = n - 1

        opens = (window["Open"].values + offset).astype(float)
        highs = (window["High"].values + offset).astype(float)
        lows = (window["Low"].values + offset).astype(float)
        closes = (window["Close"].values + offset).astype(float)
        ma_vals = (window[ma_col].values + offset).astype(float) if ma_col in window.columns else None

        fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=150)
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")

        # Zones TP (vert) / SL (rouge)
        zone_x = entry_idx - 0.3
        zone_w = max(exit_idx - entry_idx + 0.8, 1.0)
        ax.add_patch(
            Rectangle(
                (zone_x, min(entry, init_sl)),
                zone_w,
                abs(entry - init_sl),
                facecolor="#ef4444",
                alpha=0.16,
                edgecolor="none",
                zorder=1,
            )
        )
        green_target = (
            float(tp)
            if tp is not None
            else (
                exit_px
                if (exit_px - entry) * side_dir > 0
                else entry + side_dir * abs(entry - init_sl)
            )
        )
        ax.add_patch(
            Rectangle(
                (zone_x, min(entry, green_target)),
                zone_w,
                abs(green_target - entry),
                facecolor="#22c55e",
                alpha=0.15,
                edgecolor="none",
                zorder=1,
            )
        )

        # Bougies japonaises
        price_span = max(float(np.max(highs) - np.min(lows)), 10 ** (-dec))
        min_body = price_span * 0.004
        for i in range(n):
            bull = closes[i] >= opens[i]
            col = "#22c55e" if bull else "#ef4444"
            ax.plot([xs[i], xs[i]], [lows[i], highs[i]], color=col, linewidth=0.9, zorder=2)
            ax.add_patch(
                Rectangle(
                    (xs[i] - 0.30, min(opens[i], closes[i])),
                    0.60,
                    max(abs(closes[i] - opens[i]), min_body),
                    facecolor=col,
                    edgecolor=col,
                    linewidth=0.5,
                    zorder=3,
                )
            )

        if ma_vals is not None:
            ax.plot(xs, ma_vals, color="#38bdf8", linewidth=1.2, alpha=0.85, label=ma_label, zorder=4)

        # Lignes de niveaux
        ax.axhline(entry, color="#e2e8f0", linestyle="--", linewidth=0.9, alpha=0.8, zorder=4)
        ax.axhline(init_sl, color="#ef4444", linestyle=":", linewidth=1.0, alpha=0.85, zorder=4)
        if abs(final_sl - init_sl) > (10 ** (-dec)):
            ax.axhline(final_sl, color="#f59e0b", linestyle="--", linewidth=1.0, alpha=0.9, zorder=4)
        if tp is not None:
            ax.axhline(float(tp), color="#22c55e", linestyle=":", linewidth=1.0, alpha=0.85, zorder=4)

        # Marqueurs Entrée / Sortie
        e_marker = "^" if side_dir == 1 else "v"
        ax.scatter(
            [entry_idx],
            [entry],
            marker=e_marker,
            s=110,
            color="#38bdf8",
            edgecolor="#ffffff",
            linewidth=0.8,
            zorder=6,
            label="Entrée" if entry_in_window else "Entrée (antérieure)",
        )
        x_color = "#22c55e" if pnl_acc >= 0 else "#ef4444"
        ax.scatter(
            [exit_idx],
            [exit_px],
            marker="X",
            s=120,
            color=x_color,
            edgecolor="#ffffff",
            linewidth=0.8,
            zorder=6,
            label="Sortie",
        )

        # Bornes verticales et étiquettes droites sans chevauchement
        all_levels = [float(np.min(lows)), float(np.max(highs)), entry, init_sl, final_sl, exit_px]
        if tp is not None:
            all_levels.append(float(tp))
        y_min, y_max = min(all_levels), max(all_levels)
        pad = max((y_max - y_min) * 0.08, 10 ** (-dec) * 10)

        tags = [
            (entry, f"E {entry:.{dec}f}", "#e2e8f0"),
            (exit_px, f"Out {exit_px:.{dec}f}", x_color),
        ]
        if abs(final_sl - init_sl) > (10 ** (-dec)):
            tags.append((final_sl, f"SL* {final_sl:.{dec}f}", "#f59e0b"))
            tags.append((init_sl, f"SL0 {init_sl:.{dec}f}", "#ef4444"))
        else:
            tags.append((init_sl, f"SL {init_sl:.{dec}f}", "#ef4444"))
        if tp is not None:
            tags.append((float(tp), f"TP {float(tp):.{dec}f}", "#22c55e"))

        tags.sort(key=lambda t: t[0])
        min_gap = max((y_max - y_min) * 0.06, 10 ** (-dec) * 5)
        placed = []
        for val, txt, col in tags:
            y_lbl = val
            if placed and (y_lbl - placed[-1][0]) < min_gap:
                y_lbl = placed[-1][0] + min_gap
            placed.append((y_lbl, txt, col))

        y_top = max(y_max + pad, placed[-1][0] + min_gap * 0.8)
        ax.set_ylim(y_min - pad, y_top)
        ax.set_xlim(-1.0, n + max(10.0, n * 0.19))

        x_tag = n + max(0.5, n * 0.012)
        for y_lbl, txt, col in placed:
            ax.text(
                x_tag,
                y_lbl,
                txt,
                color=col,
                fontsize=7.2,
                va="center",
                ha="left",
                fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor="#1e293b",
                    edgecolor=col,
                    linewidth=0.6,
                ),
            )

        # Axe temps en heure de Paris
        paris_times = window.index.tz_convert(TZ_PARIS)
        step = max(1, n // 6)
        ticks = list(range(0, n, step))
        if (n - 1) not in ticks:
            ticks.append(n - 1)
        ax.set_xticks(ticks)
        ax.set_xticklabels(
            [paris_times[i].strftime("%d/%m\n%H:%M") for i in ticks],
            color="#94a3b8",
            fontsize=7.5,
        )
        ax.tick_params(axis="y", colors="#94a3b8", labelsize=8)
        ax.grid(color="#1e293b", linestyle="-", linewidth=0.6, alpha=0.8)
        for spine in ax.spines.values():
            spine.set_color("#334155")

        side_str = "BUY" if side_dir == 1 else "SELL"
        res_col = "#22c55e" if pnl_acc >= 0 else "#ef4444"
        fig.suptitle(
            f"{asset} M15  •  {side_str} {lots:.2f} lot  •  {r_res:+.2f} R  ({pnl_acc:+.2f} {CUR})",
            color=res_col,
            fontsize=12.5,
            fontweight="bold",
            y=0.97,
        )
        ax.set_title(f"Motif : {reason}  |  Heure de Paris", color="#94a3b8", fontsize=8.5, pad=8)
        ax.legend(
            loc="upper left",
            facecolor="#1e293b",
            edgecolor="#334155",
            labelcolor="#e2e8f0",
            fontsize=7.5,
            ncol=3,
        )

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(out_path, facecolor="#0f172a", dpi=150)
        plt.close(fig)
        return True
    except Exception as exc:
        print(f"[CHART] Erreur génération graphique: {exc}")
        plt.close("all")
        return False


def remove_chart(path: str = CHART_FILE) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


# =====================================================================
# MOTEUR 1 : OR (XAUUSD M15 — 15h00 à 17h00 Paris, coupure 18h00)
# =====================================================================
def close_gold_position(
    state: dict,
    df15: pd.DataFrame,
    ts,
    offset: float,
    exit_px: float,
    why: str,
    fx_rate: float,
) -> None:
    g = state["gold"]
    d = int(g["pos"])
    entry = float(g["entry"])
    init_sl = float(g.get("init_sl", g["sl"]))
    final_sl = float(g["sl"])
    tp = float(g["tp"])
    lots = float(g["lots"])
    sl_dist = float(g["sl_dist"])
    trade_id = g.get("trade_id", str(uuid.uuid4())[:8])

    pnl_usd = lots * 100.0 * ((exit_px - entry) * d - GOLD_FEE_PER_OZ)
    pnl_acc = pnl_usd / fx_rate
    risk_acc = (lots * 100.0 * sl_dist) / fx_rate
    r_res = pnl_acc / risk_acc if risk_acc > 0 else 0.0
    side_txt = "BUY" if d == 1 else "SELL"

    g["week_trades"] = int(g.get("week_trades", 0)) + 1
    if r_res < -0.10 or g["week_trades"] >= 2:
        g["week_done"] = True

    record_trade_close(
        state,
        trade_id,
        "XAUUSD",
        side_txt,
        lots,
        entry,
        round(exit_px, 2),
        risk_acc,
        pnl_acc,
        r_res,
        why,
    )

    acc = state["account"]
    icon = "🟢" if pnl_acc >= 0 else "🔴"
    caption = (
        f"{icon} <b>XAUUSD | SORTIE ({side_txt})</b>\n"
        f"Motif : {html.escape(why)}\n"
        f"Lot : <code>{lots:.2f}</code> | Entrée : <code>{entry:.2f}</code> | Sortie : <code>{exit_px:.2f}</code>\n"
        f"Résultat : <b>{pnl_acc:+.2f} {CUR} ({r_res:+.2f} R)</b>\n"
        f"Action MT5 : vérifie que la position est fermée.\n\n"
        f"{prop_stats_block(acc)}"
    )
    ok = generate_trade_chart(
        df15,
        ts,
        offset,
        "XAUUSD",
        d,
        lots,
        entry,
        init_sl,
        final_sl,
        tp,
        round(exit_px, 2),
        g.get("entry_bar", ""),
        r_res,
        pnl_acc,
        why,
        "ema20",
        "EMA 20",
        2,
    )
    try:
        if ok:
            send_telegram_photo(CHART_FILE, caption)
        else:
            send_telegram(caption)
    finally:
        remove_chart()

    g["pos"] = 0
    g["be"] = False


def process_gold(state: dict, fx_rate: float) -> bool:
    changed = False
    g = state["gold"]
    acc = state["account"]
    now_utc = datetime.now(timezone.utc)
    now_ny = now_utc.astimezone(TZ_NY)
    week_key = f"{now_ny.isocalendar().year}-W{now_ny.isocalendar().week}"

    if g.get("week_key") != week_key:
        g["week_key"] = week_key
        g["week_done"] = False
        g["week_trades"] = 0
        changed = True

    df15, df1h, offset = get_gold_data()
    if len(df15) < 60 or len(df1h) < 105:
        return changed

    df15 = df15.copy()
    df15["ema20"] = ema(df15["Close"], 20)
    df15["ema50"] = ema(df15["Close"], 50)
    df15["atrSma"] = tr_sma(df15, 14)
    df15["atrAvg"] = df15["atrSma"].rolling(20).mean()
    df1h = df1h.copy()
    df1h["ema100"] = ema(df1h["Close"], 100)

    has_open = int(g.get("pos", 0)) != 0
    new_bars, init_only = get_new_bars(df15, g.get("last_bar", ""), has_open)
    if init_only:
        g["last_bar"] = str(df15.index[-1])
        g["last_price"] = round(float(df15["Close"].iloc[-1]) + offset, 2)
        return True
    if not new_bars:
        return changed

    for ts in new_bars:
        idx = df15.index.get_loc(ts)
        if idx < 2:
            g["last_bar"] = str(ts)
            changed = True
            continue
        bar = df15.iloc[idx]
        prev = df15.iloc[idx - 1]
        g["last_bar"] = str(ts)
        g["last_price"] = round(float(bar["Close"]) + offset, 2)
        changed = True

        bar_close_utc = ts + pd.Timedelta(minutes=15)
        bar_close_ny = bar_close_utc.to_pydatetime().astimezone(TZ_NY)
        hm_ny = bar_close_ny.hour * 60 + bar_close_ny.minute
        day_key = bar_close_ny.strftime("%Y-%m-%d")

        # 1. Suivi d'une position ouverte
        if int(g.get("pos", 0)) != 0:
            d = int(g["pos"])
            entry = float(g["entry"])
            sl = float(g["sl"])
            tp = float(g["tp"])
            atr_e = float(g["atr"])
            bar_low = float(bar["Low"]) + offset
            bar_high = float(bar["High"]) + offset
            bar_close = float(bar["Close"]) + offset

            hit_sl = (bar_low <= sl) if d == 1 else (bar_high >= sl)
            hit_tp = (bar_high >= tp) if d == 1 else (bar_low <= tp)
            time_up = hm_ny >= 720 or g.get("sig_day") != day_key

            cur_float = floating_pnl_acc(g, "XAUUSD", bar_close, fx_rate)
            other_float = other_position_float(state, "btc", "BTCUSD", fx_rate)
            dd_breach = (float(acc["balance"]) + cur_float + other_float) <= (
                float(acc["start_capital"]) - MAX_DRAWDOWN
            )
            day_breach = (float(acc["day_pnl"]) + cur_float + other_float) <= -DAILY_LOSS_LIMIT

            if hit_sl or hit_tp or time_up or dd_breach or day_breach:
                if hit_sl:
                    exit_px, why = sl, ("Break-Even touché" if g.get("be") else "Stop-Loss touché")
                elif hit_tp:
                    exit_px, why = tp, "Objectif TP atteint"
                elif dd_breach:
                    exit_px, why = bar_close, f"Liquidation Drawdown max (-{MAX_DRAWDOWN:.0f})"
                elif day_breach:
                    exit_px, why = bar_close, f"Liquidation Perte jour (-{DAILY_LOSS_LIMIT:.0f})"
                else:
                    exit_px, why = bar_close, "Coupure 18h00 Paris"
                close_gold_position(state, df15, ts, offset, exit_px, why, fx_rate)
                continue

            if not g.get("be", False):
                be_hit = (bar_high >= entry + 1.5 * atr_e) if d == 1 else (bar_low <= entry - 1.5 * atr_e)
                if be_hit:
                    new_sl = round(entry + d * 0.30, 2)
                    g["be"] = True
                    g["sl"] = new_sl
                    send_telegram(
                        f"🛡 <b>XAUUSD | BREAK-EVEN</b>\n"
                        f"Action MT5 : déplace ton SL à <code>{new_sl:.2f}</code> (risque 0 {CUR})"
                    )
            continue

        # 2. Détection d'entrée (uniquement sur la dernière bougie fraîche)
        is_latest = ts == df15.index[-1]
        bar_age_min = (now_utc - bar_close_utc.to_pydatetime()).total_seconds() / 60.0
        if not is_latest or bar_age_min > MAX_ENTRY_AGE_MIN:
            continue

        # Bougies 1H strictement clôturées (zéro look-ahead)
        h1_sub = df1h[df1h.index + pd.Timedelta(minutes=60) <= bar_close_utc]
        if len(h1_sub) < 100:
            continue
        ema100_1h = float(h1_sub["ema100"].iloc[-1])

        atr_now = float(bar["atrSma"])
        atr_avg = float(bar["atrAvg"])
        if not (math.isfinite(atr_now) and math.isfinite(atr_avg) and atr_now > 0 and atr_avg > 0):
            continue

        in_win = (540 <= hm_ny <= 660) and (bar_close_ny.weekday() < 5)
        vol_ok = atr_now <= 1.8 * atr_avg
        c_close = float(bar["Close"])
        c_low = float(bar["Low"])
        c_high = float(bar["High"])
        c_ema20 = float(bar["ema20"])
        c_ema50 = float(bar["ema50"])
        p_high = float(prev["High"])
        p_low = float(prev["Low"])

        long_sig = (
            c_close > ema100_1h
            and c_close > c_ema50
            and vol_ok
            and c_low <= c_ema20
            and c_close > c_ema20
            and c_close > p_high
        )
        short_sig = (
            c_close < ema100_1h
            and c_close < c_ema50
            and vol_ok
            and c_high >= c_ema20
            and c_close < c_ema20
            and c_close < p_low
        )

        if in_win and not g.get("week_done", False) and g.get("sig_day") != day_key and (long_sig or short_sig):
            d = 1 if long_sig else -1
            sl_dist = max(1.5 * atr_now, 0.10)
            risk_base = min(float(acc["balance"]), float(CAPITAL))
            target_usd = (risk_base * RISK_GOLD_PCT / 100.0) * fx_rate
            lots = round(math.floor((target_usd / sl_dist) / 100.0 / 0.01) * 0.01, 2)
            if lots < 0.01:
                continue

            risk_acc = (lots * 100.0 * sl_dist) / fx_rate
            allowed, block_why = can_open_trade(state, risk_acc, fx_rate)
            if not allowed:
                g["sig_day"] = day_key
                send_telegram(
                    f"⏸ <b>SIGNAL XAUUSD BLOQUÉ (RÈGLE PROP FIRM)</b>\n"
                    f"Motif : {html.escape(block_why)}"
                )
                continue

            entry = round(c_close + offset, 2)
            sl = round(entry - d * sl_dist, 2)
            tp = round(entry + d * 4.5 * atr_now, 2)
            be_px = round(entry + d * 1.5 * atr_now, 2)
            gain_acc = (lots * 100.0 * 4.5 * atr_now) / fx_rate
            side_txt = "BUY" if d == 1 else "SELL"
            side_lbl = "🟢 BUY (ACHAT)" if d == 1 else "🔴 SELL (VENTE)"
            trade_id = str(uuid.uuid4())[:8]

            g.update(
                {
                    "pos": d,
                    "be": False,
                    "sig_day": day_key,
                    "entry": float(entry),
                    "sl": float(sl),
                    "init_sl": float(sl),
                    "tp": float(tp),
                    "atr": float(atr_now),
                    "sl_dist": float(sl_dist),
                    "lots": float(lots),
                    "trade_id": trade_id,
                    "entry_bar": str(ts),
                }
            )
            record_trade_open(state, trade_id, "XAUUSD", side_txt, lots, entry, sl, tp, risk_acc)

            send_telegram(
                f"🚨 <b>SIGNAL OR (XAUUSD M15)</b>\n"
                f"Sens : <b>{side_lbl}</b>\n"
                f"Lot MT5 : <code>{lots:.2f}</code>\n"
                f"Entrée : ~<code>{entry:.2f}</code>\n"
                f"Stop-Loss : <code>{sl:.2f}</code> (-{risk_acc:.2f} {CUR})\n"
                f"Take-Profit : <code>{tp:.2f}</code> (+{gain_acc:.2f} {CUR} | 3R)\n"
                f"Seuil BE : {be_px:.2f} | Clôture max : 18h00 Paris\n"
                f"<i>Appuie sur un chiffre pour copier dans MT5.</i>"
            )
    return changed


# =====================================================================
# MOTEUR 2 : BITCOIN (BTCUSD M15 — 24/7, paramètres d'origine validés)
# =====================================================================
def close_btc_position(
    state: dict,
    df15: pd.DataFrame,
    ts,
    exit_px: float,
    why: str,
    fx_rate: float,
) -> None:
    b = state["btc"]
    d = int(b["pos"])
    entry = float(b["entry"])
    init_sl = float(b.get("init_sl", b["sl"]))
    final_sl = float(b["sl"])
    lots = float(b["lots"])
    sl_dist = float(b["sl_dist"])
    trade_id = b.get("trade_id", str(uuid.uuid4())[:8])

    fee_usd = ((entry + exit_px) * 0.5) * BTC_FEE_PCT
    pnl_usd = lots * ((exit_px - entry) * d - fee_usd)
    pnl_acc = pnl_usd / fx_rate
    risk_acc = (lots * sl_dist) / fx_rate
    r_res = pnl_acc / risk_acc if risk_acc > 0 else 0.0
    side_txt = "BUY" if d == 1 else "SELL"

    record_trade_close(
        state,
        trade_id,
        "BTCUSD",
        side_txt,
        lots,
        entry,
        round(exit_px, 1),
        risk_acc,
        pnl_acc,
        r_res,
        why,
    )

    acc = state["account"]
    icon = "🟢" if pnl_acc >= 0 else "🔴"
    caption = (
        f"{icon} <b>BTCUSD | SORTIE ({side_txt})</b>\n"
        f"Motif : {html.escape(why)}\n"
        f"Lot : <code>{lots:.2f}</code> | Entrée : <code>{entry:.1f}</code> | Sortie : <code>{exit_px:.1f}</code>\n"
        f"Résultat : <b>{pnl_acc:+.2f} {CUR} ({r_res:+.2f} R)</b>\n"
        f"Action MT5 : vérifie que la position est fermée.\n\n"
        f"{prop_stats_block(acc)}"
    )
    ok = generate_trade_chart(
        df15,
        ts,
        0.0,
        "BTCUSD",
        d,
        lots,
        entry,
        init_sl,
        final_sl,
        None,
        round(exit_px, 1),
        b.get("entry_bar", ""),
        r_res,
        pnl_acc,
        why,
        "basis",
        "SMA 20",
        1,
    )
    try:
        if ok:
            send_telegram_photo(CHART_FILE, caption)
        else:
            send_telegram(caption)
    finally:
        remove_chart()

    b["pos"] = 0
    b["be"] = False


def process_btc(state: dict, fx_rate: float) -> bool:
    changed = False
    b = state["btc"]
    acc = state["account"]
    now_utc = datetime.now(timezone.utc)
    day_key_now = now_utc.strftime("%Y-%m-%d")

    if b.get("day_key") != day_key_now:
        b["day_key"] = day_key_now
        b["day_trades"] = 0
        changed = True

    df15 = get_kraken_ohlc(15)
    df1h = get_kraken_ohlc(60)
    df4h = get_kraken_ohlc(240)
    if len(df15) < 50 or len(df1h) < 60 or len(df4h) < 205:
        return changed

    # Formule de compression d'origine : 2.0 * std(20) < 1.5 * ATR(20)
    df15 = df15.copy()
    df15["atr14"] = atr(df15, 14)
    df15["basis"] = df15["Close"].rolling(20).mean()
    df15["dev"] = 2.0 * df15["Close"].rolling(20).std(ddof=0)
    df15["kcR"] = 1.5 * atr(df15, 20)
    df15["sqOn"] = df15["dev"] < df15["kcR"]

    mid_hl = (df15["High"].rolling(20).max() + df15["Low"].rolling(20).min()) / 2.0
    df15["mom"] = linreg_last(df15["Close"] - (mid_hl + df15["basis"]) / 2.0, 20)
    df15["diP"], df15["diM"], df15["adx"] = dmi_adx(df15, 14)
    df15["volAvg"] = df15["Volume"].rolling(20).mean()

    df1h = df1h.copy()
    df1h["ema50"] = ema(df1h["Close"], 50)
    df4h = df4h.copy()
    df4h["ema200"] = ema(df4h["Close"], 200)

    has_open = int(b.get("pos", 0)) != 0
    new_bars, init_only = get_new_bars(df15, b.get("last_bar", ""), has_open)
    if init_only:
        b["last_bar"] = str(df15.index[-1])
        b["last_price"] = round(float(df15["Close"].iloc[-1]), 1)
        return True
    if not new_bars:
        return changed

    for ts in new_bars:
        idx = df15.index.get_loc(ts)
        if idx < 25:
            b["last_bar"] = str(ts)
            changed = True
            continue
        bar = df15.iloc[idx]
        prev = df15.iloc[idx - 1]
        b["last_bar"] = str(ts)
        b["last_price"] = round(float(bar["Close"]), 1)
        changed = True
        bar_close_utc = ts + pd.Timedelta(minutes=15)

        # 1. Suivi d'une position BTC ouverte
        if int(b.get("pos", 0)) != 0:
            d = int(b["pos"])
            entry = float(b["entry"])
            sl = float(b["sl"])
            atr_e = float(b["atr"])
            bar_low = float(bar["Low"])
            bar_high = float(bar["High"])
            bar_close = float(bar["Close"])

            hit_sl = (bar_low <= sl) if d == 1 else (bar_high >= sl)
            cur_float = floating_pnl_acc(b, "BTCUSD", bar_close, fx_rate)
            other_float = other_position_float(state, "gold", "XAUUSD", fx_rate)
            dd_breach = (float(acc["balance"]) + cur_float + other_float) <= (
                float(acc["start_capital"]) - MAX_DRAWDOWN
            )
            day_breach = (float(acc["day_pnl"]) + cur_float + other_float) <= -DAILY_LOSS_LIMIT

            if hit_sl or dd_breach or day_breach:
                if hit_sl:
                    exit_px, why = sl, ("Trailing / BE touché" if b.get("be") else "Stop-Loss touché")
                elif dd_breach:
                    exit_px, why = bar_close, f"Liquidation Drawdown max (-{MAX_DRAWDOWN:.0f})"
                else:
                    exit_px, why = bar_close, f"Liquidation Perte jour (-{DAILY_LOSS_LIMIT:.0f})"
                close_btc_position(state, df15, ts, exit_px, why, fx_rate)
                continue

            ext = max(float(b.get("ext", entry)), bar_high) if d == 1 else min(float(b.get("ext", entry)), bar_low)
            b["ext"] = ext
            was_be = bool(b.get("be", False))

            if (d == 1 and ext >= entry + atr_e) or (d == -1 and ext <= entry - atr_e):
                b["be"] = True
                cand_sl = (
                    max(entry + 0.1 * atr_e, ext - BTC_TRAIL_ATR * atr_e)
                    if d == 1
                    else min(entry - 0.1 * atr_e, ext + BTC_TRAIL_ATR * atr_e)
                )
                new_sl = round(max(sl, cand_sl) if d == 1 else min(sl, cand_sl), 1)
                if not was_be:
                    b["sl"] = new_sl
                    b["sl_notif"] = new_sl
                    send_telegram(
                        f"🛡 <b>BTCUSD | BREAK-EVEN</b>\n"
                        f"Action MT5 : déplace ton SL à <code>{new_sl:.1f}</code>\n"
                        f"<i>Trailing {BTC_TRAIL_ATR} ATR activé.</i>"
                    )
                elif (d == 1 and new_sl > sl) or (d == -1 and new_sl < sl):
                    b["sl"] = new_sl
                    last_notif = float(b.get("sl_notif", sl))
                    if abs(new_sl - last_notif) >= atr_e * BTC_TRAIL_NOTIF_ATR:
                        b["sl_notif"] = new_sl
                        send_telegram(
                            f"📈 <b>BTCUSD | TRAILING STOP</b>\n"
                            f"Action MT5 : déplace ton SL à <code>{new_sl:.1f}</code>"
                        )
            continue

        # 2. Détection d'entrée (bougie la plus récente et fraîche)
        is_latest = ts == df15.index[-1]
        bar_age_min = (now_utc - bar_close_utc.to_pydatetime()).total_seconds() / 60.0
        if not is_latest or bar_age_min > MAX_ENTRY_AGE_MIN:
            continue

        sq_cnt_prev = 0
        for val in reversed(df15["sqOn"].iloc[:idx].tolist()):
            if bool(val):
                sq_cnt_prev += 1
            else:
                break

        # Bougies 1H et 4H strictement clôturées (zéro look-ahead)
        h1_sub = df1h[df1h.index + pd.Timedelta(minutes=60) <= bar_close_utc]
        h4_sub = df4h[df4h.index + pd.Timedelta(minutes=240) <= bar_close_utc]
        if len(h1_sub) < 50 or len(h4_sub) < 200:
            continue
        ema50_1h = float(h1_sub["ema50"].iloc[-1])
        ema200_4h = float(h4_sub["ema200"].iloc[-1])

        atr_now = float(bar["atr14"])
        mom_now = float(bar["mom"])
        mom_prev = float(prev["mom"])
        if not (math.isfinite(atr_now) and atr_now > 0 and math.isfinite(mom_now) and math.isfinite(mom_prev)):
            continue

        released = (sq_cnt_prev >= BTC_MIN_SQ_BARS) and (not bool(bar["sqOn"]))
        vol_avg = float(bar["volAvg"])
        vol_now = float(bar["Volume"])
        rvol_ok = (not math.isfinite(vol_avg)) or vol_avg <= 0 or (vol_now >= BTC_RVOL_MIN * vol_avg)
        adx_ok = float(bar["adx"]) >= BTC_ADX_MIN and float(bar["adx"]) > float(prev["adx"])
        c_close = float(bar["Close"])
        c_basis = float(bar["basis"])

        long_sig = (
            released
            and mom_now > 0
            and mom_now > mom_prev
            and c_close > c_basis
            and c_close > ema50_1h
            and c_close > ema200_4h
            and adx_ok
            and float(bar["diP"]) > float(bar["diM"])
            and rvol_ok
        )
        short_sig = (
            released
            and mom_now < 0
            and mom_now < mom_prev
            and c_close < c_basis
            and c_close < ema50_1h
            and c_close < ema200_4h
            and adx_ok
            and float(bar["diM"]) > float(bar["diP"])
            and rvol_ok
        )

        if int(b.get("day_trades", 0)) < BTC_MAX_DAY_TRADES and (long_sig or short_sig):
            d = 1 if long_sig else -1
            entry = round(c_close, 1)
            sl_dist = max(1.5 * atr_now, 10.0)
            risk_base = min(float(acc["balance"]), float(CAPITAL))
            target_usd = (risk_base * RISK_BTC_PCT / 100.0) * fx_rate
            raw_lots = target_usd / sl_dist
            # Plafond levier 95 % calculé sur le solde réel (évite les rejets MT5 en drawdown)
            cap_lots = (0.95 * BTC_MAX_LEV * float(acc["balance"]) * fx_rate) / entry
            lots = round(math.floor(min(raw_lots, cap_lots) / 0.01) * 0.01, 2)
            if lots < 0.01:
                continue

            risk_acc = (lots * sl_dist) / fx_rate
            allowed, block_why = can_open_trade(state, risk_acc, fx_rate)
            if not allowed:
                send_telegram(
                    f"⏸ <b>SIGNAL BTCUSD BLOQUÉ (RÈGLE PROP FIRM)</b>\n"
                    f"Motif : {html.escape(block_why)}"
                )
                continue

            sl = round(entry - d * sl_dist, 1)
            be_px = round(entry + d * atr_now, 1)
            side_txt = "BUY" if d == 1 else "SELL"
            side_lbl = "🟢 BUY (ACHAT)" if d == 1 else "🔴 SELL (VENTE)"
            trade_id = str(uuid.uuid4())[:8]

            b.update(
                {
                    "pos": d,
                    "be": False,
                    "ext": float(entry),
                    "day_trades": int(b.get("day_trades", 0)) + 1,
                    "entry": float(entry),
                    "sl": float(sl),
                    "init_sl": float(sl),
                    "sl_notif": float(sl),
                    "atr": float(atr_now),
                    "sl_dist": float(sl_dist),
                    "lots": float(lots),
                    "trade_id": trade_id,
                    "entry_bar": str(ts),
                }
            )
            record_trade_open(state, trade_id, "BTCUSD", side_txt, lots, entry, sl, None, risk_acc)

            send_telegram(
                f"⚡ <b>SIGNAL BITCOIN (BTCUSD M15)</b>\n"
                f"Sens : <b>{side_lbl}</b>\n"
                f"Lot MT5 : <code>{lots:.2f}</code> (levier max {BTC_MAX_LEV:.2f}x)\n"
                f"Entrée : ~<code>{entry:.1f}</code>\n"
                f"Stop-Loss : <code>{sl:.1f}</code> (-{risk_acc:.2f} {CUR})\n"
                f"Take-Profit : Libre (Trailing {BTC_TRAIL_ATR} ATR)\n"
                f"Seuil BE : {be_px:.1f}\n"
                f"<i>Appuie sur un chiffre pour copier dans MT5.</i>"
            )
    return changed


# =====================================================================
# BILAN JOURNALIER (22h00 PARIS — SILENCE TOTAL SI 0 TRADE)
# =====================================================================
def send_daily_report(state: dict, day_label: str) -> bool:
    acc = state["account"]
    trades = acc.get("today_trades", [])
    has_open = open_trade_count(state) > 0
    if len(trades) == 0 and not has_open:
        return True

    lines = [f"📊 <b>BILAN DU JOUR — {day_label}</b>\n"]
    seen_ids = set()
    for t in trades:
        seen_ids.add(t.get("id"))
        if t["status"] == "CLOSED":
            ic = "🟢" if t["pnl"] >= 0 else "🔴"
            lines.append(
                f"{ic} <b>{t['asset']} {t['side']}</b> {t['lots']:.2f} lot "
                f"(risque {t['risk']:.0f} {CUR}) → <b>{t['pnl']:+.2f} {CUR} ({t['r']:+.2f} R)</b> "
                f"[{html.escape(t['reason'])}]"
            )
        else:
            lines.append(
                f"⏳ <b>{t['asset']} {t['side']}</b> {t['lots']:.2f} lot "
                f"(risque {t['risk']:.0f} {CUR}) — <i>en cours</i> (E {t['entry']} | SL {t['sl']})"
            )

    # Inclut toute position ouverte la veille et absente de today_trades
    for key, asset in (("gold", "XAUUSD"), ("btc", "BTCUSD")):
        p = state[key]
        if int(p.get("pos", 0)) != 0 and p.get("trade_id") not in seen_ids:
            s = "BUY" if int(p["pos"]) == 1 else "SELL"
            lines.append(
                f"⏳ <b>{asset} {s}</b> {p.get('lots', 0.0):.2f} lot — "
                f"<i>ouverte (veille)</i> (SL {p.get('sl', '-')})"
            )

    lines.append(
        f"\n<b>Résultat du jour :</b> {acc['day_pnl']:+.2f} {CUR} ({acc['day_r']:+.2f} R) "
        f"[limite -{DAILY_LOSS_LIMIT:.0f} {CUR}]"
    )
    lines.append(f"\n<b>État global The5ers 5K (démo) :</b>\n{prop_stats_block(acc)}")
    return send_telegram("\n".join(lines))


def handle_daily_cycle(state: dict) -> bool:
    changed = False
    acc = state["account"]
    now_p = datetime.now(TZ_PARIS)
    today_p = now_p.strftime("%Y-%m-%d")

    if acc["day_paris"] != today_p:
        old_day = acc["day_paris"]
        if acc["last_daily_report"] != old_day:
            send_daily_report(state, old_day)
        acc["day_paris"] = today_p
        acc["day_start_balance"] = float(acc["balance"])
        acc["day_pnl"] = 0.0
        acc["day_r"] = 0.0
        acc["day_locked"] = False
        acc["today_trades"] = []
        return True

    if now_p.hour >= REPORT_HOUR_PARIS and acc["last_daily_report"] != today_p:
        if send_daily_report(state, today_p):
            acc["last_daily_report"] = today_p
            changed = True
    return changed


# =====================================================================
# MODE TEST DIRECT (TEXTE + APERÇU GRAPHIQUE, SANS TOUCHER À state.json)
# =====================================================================
def run_test() -> None:
    state = load_state()
    acc = state["account"]
    msg = (
        f"✅ <b>TEST BOT FINAL OK (The5ers Growth 5K)</b>\n"
        f"Devise : <b>{CUR}</b> | Capital : {CAPITAL:.0f} {CUR}\n"
        f"Risque Or : {RISK_GOLD_PCT:.2f}% | BTC : {RISK_BTC_PCT:.2f}% (levier max {BTC_MAX_LEV:.2f}x)\n"
        f"BTC params : Squeeze 6 | ADX {BTC_ADX_MIN:.0f} | RVOL {BTC_RVOL_MIN:.2f}\n"
        f"Sécurité : DD -{MAX_DRAWDOWN:.0f} | Jour -{DAILY_LOSS_LIMIT:.0f} (stop -{DAILY_SAFETY_STOP:.0f})\n"
        f"Frais : Or {GOLD_FEE_PER_OZ:.2f}$/oz | BTC {BTC_FEE_PCT * 100:.2f}%\n"
        f"Solde : <b>{acc['balance']:.2f} {CUR}</b> | Statut : <b>{acc['status']}</b>\n"
        f"Copier-coller : <code>0.02</code> | <code>3695.50</code>"
    )
    try:
        df = get_kraken_ohlc(15)
        if len(df) >= 35:
            df["basis"] = df["Close"].rolling(20).mean()
            last_close = float(df["Close"].iloc[-1])
            entry = round(last_close * 0.992, 1)
            init_sl = round(entry * 0.985, 1)
            tp = round(entry * 1.015, 1)
            ok = generate_trade_chart(
                df,
                df.index[-1],
                0.0,
                "BTCUSD [TEST]",
                1,
                0.02,
                entry,
                init_sl,
                init_sl,
                tp,
                round(last_close, 1),
                str(df.index[-12]),
                1.15,
                40.25,
                "Aperçu graphique",
                "basis",
                "SMA 20",
                1,
            )
            try:
                if ok:
                    send_telegram_photo(CHART_FILE, msg)
                    return
            finally:
                remove_chart()
    except Exception as exc:
        print(f"[TEST] Aperçu graphique impossible ({exc}), envoi texte simple.")
    send_telegram(msg)


# =====================================================================
# BOUCLE PRINCIPALE
# =====================================================================
def run_check() -> None:
    state = load_state()
    changed = False

    try:
        if handle_daily_cycle(state):
            changed = True
    except Exception as exc:
        print(f"[ERREUR BILAN] {exc}")

    fx = get_eurusd()

    for key, label, fn in (
        ("gold", "Moteur OR (XAUUSD)", process_gold),
        ("btc", "Moteur BTC (BTCUSD)", process_btc),
    ):
        try:
            if fn(state, fx):
                changed = True
            if track_error(state, key, label, None):
                changed = True
        except Exception as exc:
            print(f"[ERREUR {label}] {exc}")
            if track_error(state, key, label, exc):
                changed = True

    if changed:
        save_state(state)


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_test()
    elif "--once" in sys.argv:
        run_check()
    else:
        print("Bot final The5ers démarré (vérification M15)...")
        while True:
            run_check()
            now = datetime.now(timezone.utc)
            wait_sec = (15 - (now.minute % 15)) * 60 - now.second + 10
            time.sleep(max(wait_sec, 10))
