import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# --- CONFIGURATION DU COMPTE ---
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "COLLE_TON_TOKEN_ICI")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "COLLE_TON_CHAT_ID_ICI")

CAPITAL = 5000.0
CONVERT_EUR = True
RISK_GOLD_PCT = 0.5
RISK_BTC_PCT = 0.7
BTC_MAX_LEV = 0.60  # 0.60 pour The5ers Growth / 2.0 pour High Stakes
STATE_FILE = "state.json"

TZ_NY = ZoneInfo("America/New_York")
TZ_PARIS = ZoneInfo("Europe/Paris")


def send_telegram(msg: str) -> None:
    if not TELEGRAM_TOKEN or "COLLE_TON" in TELEGRAM_TOKEN:
        print("[Telegram simulé]\n" + msg)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(
        url,
        json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"},
        timeout=15,
    )


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"gold": {"pos": 0}, "btc": {"pos": 0}}


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


# --- OUTILS MATHÉMATIQUES (IDENTIQUES PINE SCRIPT V6) ---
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
    atr_v = atr(df, length)
    di_p = 100.0 * rma(plus_dm, length) / atr_v
    di_m = 100.0 * rma(minus_dm, length) / atr_v
    dx = 100.0 * (di_p - di_m).abs() / (di_p + di_m).replace(0, np.nan)
    adx = rma(dx.fillna(0.0), length)
    return di_p, di_m, adx


def closed_df(df: pd.DataFrame, tf_minutes: int) -> pd.DataFrame:
    if df.empty:
        return df
    now_utc = datetime.now(timezone.utc)
    last_ts = df.index[-1].to_pydatetime()
    if last_ts.tzinfo is None:
        last_ts = last_ts.replace(tzinfo=timezone.utc)
    if (now_utc - last_ts).total_seconds() < tf_minutes * 60 - 15:
        return df.iloc[:-1]
    return df


# --- RÉCUPÉRATION DES DONNÉES GRATUITES ---
def get_eurusd() -> float:
    if not CONVERT_EUR:
        return 1.0
    try:
        hist = yf.Ticker("EURUSD=X").history(period="5d", interval="1h")
        if not hist.empty:
            return float(hist["Close"].iloc[-1])
    except Exception:
        pass
    return 1.08


def get_gold_data():
    df15 = yf.Ticker("GC=F").history(period="1mo", interval="15m")
    df1h = yf.Ticker("GC=F").history(period="60d", interval="1h")
    # Calibrage éventuel entre contrat Future GC=F et Spot XAUUSD
    spot_offset = 0.0
    try:
        spot = yf.Ticker("XAUUSD=X").fast_info.get("lastPrice")
        if spot and not df15.empty:
            spot_offset = float(spot) - float(df15["Close"].iloc[-1])
    except Exception:
        spot_offset = 0.0
    return closed_df(df15, 15), closed_df(df1h, 60), spot_offset


def get_kraken_ohlc(interval_min: int) -> pd.DataFrame:
    url = f"https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval={interval_min}"
    r = requests.get(url, timeout=15).json()
    res = r["result"]
    key = next(k for k in res.keys() if k != "last")
    cols = ["Time", "Open", "High", "Low", "Close", "VWAP", "Volume", "Count"]
    df = pd.DataFrame(res[key], columns=cols)
    df["Time"] = pd.to_datetime(df["Time"], unit="s", utc=True)
    df.set_index("Time", inplace=True)
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = df[c].astype(float)
    return closed_df(df[["Open", "High", "Low", "Close", "Volume"]], interval_min)


# --- MOTEUR 1 : OR (XAUUSD M15) ---
def process_gold(state: dict, fx_rate: float) -> bool:
    changed = False
    g = state["gold"]
    cur = "€" if CONVERT_EUR else "$"
    now_ny = datetime.now(TZ_NY)
    hm_ny = now_ny.hour * 60 + now_ny.minute
    day_key = now_ny.strftime("%Y-%m-%d")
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
    ema100_1h = float(ema(df1h["Close"], 100).iloc[-1])

    bar = df15.iloc[-1]
    prev = df15.iloc[-2]
    bar_id = str(df15.index[-1])
    if g.get("last_bar") == bar_id:
        return changed
    g["last_bar"] = bar_id
    changed = True

    # 1. Suivi d'une position ouverte
    if g.get("pos", 0) != 0:
        d = g["pos"]
        entry = g["entry"]
        sl = g["sl"]
        tp = g["tp"]
        atr_e = g["atr"]
        sl_dist = g["sl_dist"]

        hit_sl = (bar["Low"] + offset <= sl) if d == 1 else (bar["High"] + offset >= sl)
        hit_tp = (bar["High"] + offset >= tp) if d == 1 else (bar["Low"] + offset <= tp)
        time_up = hm_ny >= 720 or g.get("sig_day") != day_key

        if hit_sl or hit_tp or time_up:
            exit_px = sl if hit_sl else tp if hit_tp else float(bar["Close"] + offset)
            r_res = ((exit_px - entry) * d - 0.30) / sl_dist
            why = (
                "Stop/BE touché"
                if hit_sl
                else "Objectif TP atteint"
                if hit_tp
                else "Coupure 18h00"
            )
            g["week_trades"] = g.get("week_trades", 0) + 1
            if r_res < -0.1 or g["week_trades"] >= 2:
                g["week_done"] = True
            send_telegram(
                f"🟡 <b>XAUUSD | SORTIE</b>\n"
                f"Raison : {why} ({r_res:+.2f} R)\n"
                f"Action MT5 : Vérifie que la position est fermée."
            )
            g["pos"] = 0
            g["be"] = False
            return True

        if not g.get("be", False):
            be_hit = (
                (bar["High"] + offset >= entry + 1.5 * atr_e)
                if d == 1
                else (bar["Low"] + offset <= entry - 1.5 * atr_e)
            )
            if be_hit:
                new_sl = round(entry + d * 0.30, 2)
                g["be"] = True
                g["sl"] = new_sl
                send_telegram(
                    f"🛡 <b>XAUUSD | BREAK-EVEN</b>\n"
                    f"Action MT5 : Déplace ton SL à <b>{new_sl:.2f}</b> (risque 0 {cur})"
                )
                return True

    # 2. Détection d'un nouveau signal (15h00 - 17h00 Paris)
    in_win = (540 <= hm_ny <= 660) and (now_ny.weekday() < 5)
    vol_ok = bar["atrSma"] <= 1.8 * bar["atrAvg"]
    long_sig = (
        bar["Close"] > ema100_1h
        and bar["Close"] > bar["ema50"]
        and vol_ok
        and bar["Low"] <= bar["ema20"]
        and bar["Close"] > bar["ema20"]
        and bar["Close"] > prev["High"]
    )
    short_sig = (
        bar["Close"] < ema100_1h
        and bar["Close"] < bar["ema50"]
        and vol_ok
        and bar["High"] >= bar["ema20"]
        and bar["Close"] < bar["ema20"]
        and bar["Close"] < prev["Low"]
    )

    if (
        g.get("pos", 0) == 0
        and in_win
        and not g.get("week_done", False)
        and g.get("sig_day") != day_key
        and (long_sig or short_sig)
    ):
        d = 1 if long_sig else -1
        atr_now = float(bar["atrSma"])
        sl_dist = max(1.5 * atr_now, 0.10)
        target_usd = (CAPITAL * RISK_GOLD_PCT / 100.0) * fx_rate
        lots = math.floor((target_usd / sl_dist) / 100.0 / 0.01) * 0.01

        if lots >= 0.01:
            entry = round(float(bar["Close"] + offset), 2)
            sl = round(entry - d * sl_dist, 2)
            tp = round(entry + d * 4.5 * atr_now, 2)
            be_px = round(entry + d * 1.5 * atr_now, 2)
            risk_m = (lots * 100.0 * sl_dist) / fx_rate
            gain_m = (lots * 100.0 * 4.5 * atr_now) / fx_rate
            side = "🟢 BUY (ACHAT)" if d == 1 else "🔴 SELL (VENTE)"

            g.update(
                {
                    "pos": d,
                    "be": False,
                    "sig_day": day_key,
                    "entry": entry,
                    "sl": sl,
                    "tp": tp,
                    "atr": atr_now,
                    "sl_dist": sl_dist,
                }
            )
            send_telegram(
                f"🚨 <b>SIGNAL OR (XAUUSD M15)</b>\n"
                f"Sens : <b>{side}</b>\n"
                f"Lot MT5 : <b>{lots:.2f}</b>\n"
                f"Entrée : ~{entry:.2f}\n"
                f"Stop-Loss : <b>{sl:.2f}</b> (-{risk_m:.0f} {cur})\n"
                f"Take-Profit : <b>{tp:.2f}</b> (+{gain_m:.0f} {cur})\n"
                f"Seuil BE : {be_px:.2f} | Clôture max : 18h00"
            )
    return changed


# --- MOTEUR 2 : BITCOIN (BTCUSD M15, 24/7) ---
def process_btc(state: dict, fx_rate: float) -> bool:
    changed = False
    b = state["btc"]
    cur = "€" if CONVERT_EUR else "$"
    now_utc = datetime.now(timezone.utc)
    day_key = now_utc.strftime("%Y-%m-%d")

    if b.get("day_key") != day_key:
        b["day_key"] = day_key
        b["day_trades"] = 0
        changed = True

    df15 = get_kraken_ohlc(15)
    df1h = get_kraken_ohlc(60)
    df4h = get_kraken_ohlc(240)
    if len(df15) < 50 or len(df1h) < 60 or len(df4h) < 205:
        return changed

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

    ema50_1h = float(ema(df1h["Close"], 50).iloc[-1])
    ema200_4h = float(ema(df4h["Close"], 200).iloc[-1])

    bar = df15.iloc[-1]
    prev = df15.iloc[-2]
    bar_id = str(df15.index[-1])
    if b.get("last_bar") == bar_id:
        return changed
    b["last_bar"] = bar_id
    changed = True

    # Comptage des barres consécutives de compression avant la bougie actuelle
    sq_series = df15["sqOn"].iloc[:-1]
    sq_cnt_prev = 0
    for val in reversed(sq_series.tolist()):
        if val:
            sq_cnt_prev += 1
        else:
            break

    # 1. Suivi d'une position BTC en cours
    if b.get("pos", 0) != 0:
        d = b["pos"]
        entry = b["entry"]
        sl = b["sl"]
        atr_e = b["atr"]
        sl_dist = b["sl_dist"]

        hit_sl = (bar["Low"] <= sl) if d == 1 else (bar["High"] >= sl)
        if hit_sl:
            r_res = ((sl - entry) * d - entry * 0.0006) / sl_dist
            send_telegram(
                f"🟠 <b>BTCUSD | SORTIE</b>\n"
                f"Raison : Stop/Trailing touché ({r_res:+.2f} R)"
            )
            b["pos"] = 0
            b["be"] = False
            return True

        ext = max(b.get("ext", entry), float(bar["High"])) if d == 1 else min(b.get("ext", entry), float(bar["Low"]))
        b["ext"] = ext
        was_be = b.get("be", False)

        if (d == 1 and ext >= entry + atr_e) or (d == -1 and ext <= entry - atr_e):
            b["be"] = True
            cand_sl = (
                max(entry + 0.1 * atr_e, ext - 2.5 * atr_e)
                if d == 1
                else min(entry - 0.1 * atr_e, ext + 2.5 * atr_e)
            )
            new_sl = round(max(sl, cand_sl) if d == 1 else min(sl, cand_sl), 1)
            if not was_be:
                b["sl"] = new_sl
                send_telegram(
                    f"🛡 <b>BTCUSD | BREAK-EVEN</b>\n"
                    f"Action MT5 : Déplace ton SL à <b>{new_sl:.1f}</b>"
                )
            elif abs(new_sl - sl) >= atr_e * 0.15:
                b["sl"] = new_sl
                send_telegram(
                    f"📈 <b>BTCUSD | TRAILING STOP</b>\n"
                    f"Action MT5 : Remonte ton SL à <b>{new_sl:.1f}</b>"
                )
        return True

    # 2. Détection d'une sortie de compression BTC
    released = (sq_cnt_prev >= 6) and (not bool(bar["sqOn"]))
    rvol_ok = bar["volAvg"] <= 0 or (bar["Volume"] >= 1.15 * bar["volAvg"])
    adx_ok = bar["adx"] >= 14.0 and bar["adx"] > prev["adx"]

    long_sig = (
        released
        and bar["mom"] > 0
        and bar["mom"] > prev["mom"]
        and bar["Close"] > bar["basis"]
        and bar["Close"] > ema50_1h
        and bar["Close"] > ema200_4h
        and adx_ok
        and bar["diP"] > bar["diM"]
        and rvol_ok
    )
    short_sig = (
        released
        and bar["mom"] < 0
        and bar["mom"] < prev["mom"]
        and bar["Close"] < bar["basis"]
        and bar["Close"] < ema50_1h
        and bar["Close"] < ema200_4h
        and adx_ok
        and bar["diM"] > bar["diP"]
        and rvol_ok
    )

    if b.get("pos", 0) == 0 and b.get("day_trades", 0) < 2 and (long_sig or short_sig):
        d = 1 if long_sig else -1
        atr_now = float(bar["atr14"])
        entry = round(float(bar["Close"]), 1)
        sl_dist = max(1.5 * atr_now, 10.0)
        target_usd = (CAPITAL * RISK_BTC_PCT / 100.0) * fx_rate
        raw_lots = target_usd / sl_dist
        cap_lots = (0.95 * BTC_MAX_LEV * CAPITAL * fx_rate) / entry
        lots = math.floor(min(raw_lots, cap_lots) / 0.01) * 0.01

        if lots >= 0.01:
            sl = round(entry - d * sl_dist, 1)
            be_px = round(entry + d * atr_now, 1)
            risk_m = (lots * sl_dist) / fx_rate
            side = "🟢 BUY (ACHAT)" if d == 1 else "🔴 SELL (VENTE)"

            b.update(
                {
                    "pos": d,
                    "be": False,
                    "ext": entry,
                    "day_trades": b.get("day_trades", 0) + 1,
                    "entry": entry,
                    "sl": sl,
                    "atr": atr_now,
                    "sl_dist": sl_dist,
                }
            )
            send_telegram(
                f"⚡ <b>SIGNAL BITCOIN (BTCUSD M15)</b>\n"
                f"Sens : <b>{side}</b>\n"
                f"Lot MT5 : <b>{lots:.2f}</b> (levier {BTC_MAX_LEV}x)\n"
                f"Entrée : ~{entry:.1f}\n"
                f"Stop-Loss : <b>{sl:.1f}</b> (-{risk_m:.0f} {cur})\n"
                f"Take-Profit : Libre (Trailing 2.5 ATR)\n"
                f"Seuil BE : {be_px:.1f}"
            )
    return changed


def run_check():
    state = load_state()
    fx = get_eurusd()
    c1 = process_gold(state, fx)
    c2 = process_btc(state, fx)
    if c1 or c2:
        save_state(state)

send_telegram("Test bot OK")
if __name__ == "__main__":
    if "--once" in sys.argv:
        run_check()
    else:
        print("Bot Telegram Or & BTC démarré (vérification à chaque clôture M15)...")
        while True:
            run_check()
            now = datetime.now(timezone.utc)
            wait_sec = (15 - (now.minute % 15)) * 60 - now.second + 6
            time.sleep(max(wait_sec, 10))
