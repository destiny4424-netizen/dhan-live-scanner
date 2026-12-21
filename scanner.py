#!/usr/bin/env python3
"""
DhanHQ v2 Live Intraday Trade Scanner Engine (Equities + NSE Stock Options + Auto Token Renewal).

Can be imported by app.py (iPhone PWA web dashboard) or run directly from CLI:
    python3 scanner.py --once
    python3 scanner.py --loop
    python3 scanner.py --once --demo
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from config import Settings
from token_manager import DhanTokenManager
from index_scanner import IndexOptionBuyerScanner

IST = timezone(timedelta(hours=5, minutes=30))
SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"

# Approximate NSE F&O lot sizes used only in synthetic --demo mode
DEMO_LOT_SIZES = {
    "RELIANCE": 500,
    "TCS": 175,
    "HDFCBANK": 550,
    "ICICIBANK": 700,
    "INFY": 400,
    "SBIN": 750,
    "BHARTIARTL": 475,
    "LT": 150,
    "AXISBANK": 625,
    "KOTAKBANK": 400,
    "ITC": 1600,
    "HINDUNILVR": 300,
    "TATAMOTORS": 550,
    "TATASTEEL": 5500,
    "BAJFINANCE": 125,
    "MARUTI": 50,
    "M&M": 200,
    "SUNPHARMA": 350,
    "TITAN": 175,
    "NTPC": 1500,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("dhan_scanner")


def now_ist() -> datetime:
    return datetime.now(IST)


def is_nse_market_open(dt: Optional[datetime] = None) -> bool:
    """Return True during NSE cash/F&O market hours (Mon-Fri, 09:15-15:25 IST)."""
    current = dt or now_ist()
    if current.weekday() >= 5:
        return False
    t = current.time()
    return dtime(9, 15) <= t <= dtime(15, 25)


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


class DhanIntradayScanner:
    """Stateful intraday scanner using DhanHQ v2 APIs with auto-renewing tokens and NSE Stock Options."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        self.settings.cache_dir.mkdir(parents=True, exist_ok=True)
        self.settings.log_dir.mkdir(parents=True, exist_ok=True)
        self.token_manager = DhanTokenManager(self.settings)
        self.index_scanner = IndexOptionBuyerScanner(self)
        self._dhan = None
        self._active_token: str = ""
        self._scrip_master_date: Optional[str] = None
        self._scrip_df: Optional[pd.DataFrame] = None
        self._optstk_df: Optional[pd.DataFrame] = None
        self._sym_to_id: Dict[str, str] = {}
        self._alert_history: Dict[str, datetime] = {}

    def _get_client(self, force_token_refresh: bool = False):
        token = self.token_manager.get_valid_token(force_refresh=force_token_refresh)
        if self._dhan is not None and token == self._active_token:
            return self._dhan
        from dhanhq import DhanContext, dhanhq

        self._dhan = dhanhq(DhanContext(self.settings.dhan_client_id, token))
        self._active_token = token
        return self._dhan

    def _load_scrip_master(self, force_refresh: bool = False) -> pd.DataFrame:
        today_str = now_ist().strftime("%Y-%m-%d")
        if self._scrip_df is not None and self._scrip_master_date == today_str and not force_refresh:
            return self._scrip_df

        cache_path = self.settings.cache_dir / f"api-scrip-master-{today_str}.csv"
        if not cache_path.exists() or force_refresh:
            logger.info("Downloading Dhan scrip master CSV...")
            resp = requests.get(SCRIP_MASTER_URL, timeout=30)
            resp.raise_for_status()
            cache_path.write_bytes(resp.content)
        self._scrip_df = pd.read_csv(cache_path, low_memory=False)
        self._scrip_master_date = today_str
        self._optstk_df = None
        return self._scrip_df

    def _get_optstk_table(self) -> pd.DataFrame:
        """Build and cache filtered NSE Stock Options (OPTSTK) dataframe from scrip master."""
        if self._optstk_df is not None:
            return self._optstk_df

        df = self._load_scrip_master()
        exch_col = "SEM_EXM_EXCH_ID" if "SEM_EXM_EXCH_ID" in df.columns else "EXCH_ID"
        seg_col = "SEM_SEGMENT" if "SEM_SEGMENT" in df.columns else "SEGMENT"
        inst_col = "SEM_INSTRUMENT_NAME" if "SEM_INSTRUMENT_NAME" in df.columns else "INSTRUMENT"
        sym_col = "SEM_TRADING_SYMBOL" if "SEM_TRADING_SYMBOL" in df.columns else "SYMBOL_NAME"
        custom_col = "SEM_CUSTOM_SYMBOL" if "SEM_CUSTOM_SYMBOL" in df.columns else "DISPLAY_NAME"
        id_col = "SEM_SMST_SECURITY_ID" if "SEM_SMST_SECURITY_ID" in df.columns else "SECURITY_ID"
        exp_col = "SEM_EXPIRY_DATE" if "SEM_EXPIRY_DATE" in df.columns else "SM_EXPIRY_DATE"
        strike_col = "SEM_STRIKE_PRICE" if "SEM_STRIKE_PRICE" in df.columns else "STRIKE_PRICE"
        opt_col = "SEM_OPTION_TYPE" if "SEM_OPTION_TYPE" in df.columns else "OPTION_TYPE"
        lot_col = "SEM_LOT_UNITS" if "SEM_LOT_UNITS" in df.columns else "LOT_SIZE"

        sub = df[
            (df[exch_col].astype(str).str.upper() == "NSE")
            & (df[seg_col].astype(str).str.upper() == "D")
            & (df[inst_col].astype(str).str.upper() == "OPTSTK")
        ].copy()

        if sub.empty:
            self._optstk_df = pd.DataFrame()
            return self._optstk_df

        sub["_underlying"] = (
            sub[sym_col]
            .astype(str)
            .str.upper()
            .str.extract(r"^([A-Z0-9&-]+)", expand=False)
            .str.strip()
        )
        sub["_expiry_dt"] = pd.to_datetime(sub[exp_col], errors="coerce").dt.date
        sub["_strike"] = pd.to_numeric(sub[strike_col], errors="coerce")
        sub["_opt_type"] = sub[opt_col].astype(str).str.upper().str.strip()
        sub["_lot"] = pd.to_numeric(sub[lot_col], errors="coerce").fillna(1).astype(int)
        sub["_sec_id"] = pd.to_numeric(sub[id_col], errors="coerce").dropna().astype(int).astype(str)
        sub["_display"] = sub[custom_col].astype(str) if custom_col in sub.columns else sub[sym_col].astype(str)
        sub["_tsym"] = sub[sym_col].astype(str)

        today_d = now_ist().date()
        sub = sub.dropna(subset=["_underlying", "_expiry_dt", "_strike", "_sec_id"])
        sub = sub[sub["_expiry_dt"] >= today_d].copy()
        self._optstk_df = sub
        return self._optstk_df

    def resolve_symbols(self, symbols: Iterable[str], force_refresh: bool = False) -> Dict[str, str]:
        today_str = now_ist().strftime("%Y-%m-%d")
        wanted = {s.strip().upper() for s in symbols if s.strip()}
        if self._scrip_master_date == today_str and not force_refresh and wanted.issubset(self._sym_to_id.keys()):
            return {s: self._sym_to_id[s] for s in wanted if s in self._sym_to_id}

        df = self._load_scrip_master(force_refresh=force_refresh)
        exch_col = "SEM_EXM_EXCH_ID" if "SEM_EXM_EXCH_ID" in df.columns else "EXCH_ID"
        seg_col = "SEM_SEGMENT" if "SEM_SEGMENT" in df.columns else "SEGMENT"
        sym_col = "SEM_TRADING_SYMBOL" if "SEM_TRADING_SYMBOL" in df.columns else "SYMBOL_NAME"
        series_col = "SEM_SERIES" if "SEM_SERIES" in df.columns else "SERIES"
        id_col = "SEM_SMST_SECURITY_ID" if "SEM_SMST_SECURITY_ID" in df.columns else "SECURITY_ID"

        sub = df[
            (df[exch_col].astype(str).str.upper() == "NSE")
            & (df[seg_col].astype(str).str.upper() == "E")
        ].copy()
        if series_col in sub.columns:
            eq_only = sub[sub[series_col].astype(str).str.upper() == "EQ"]
            if not eq_only.empty:
                sub = eq_only

        sub["_sym"] = (
            sub[sym_col]
            .astype(str)
            .str.upper()
            .str.replace(r"-EQ$", "", regex=True)
            .str.strip()
        )
        matched = sub[sub["_sym"].isin(wanted)]
        resolved: Dict[str, str] = {}
        for _, row in matched.iterrows():
            sym = row["_sym"]
            if sym not in resolved:
                resolved[sym] = str(int(row[id_col]))

        self._sym_to_id.update(resolved)
        missing = sorted(wanted - set(resolved.keys()))
        if missing:
            logger.warning("Unresolved NSE symbols: %s", ", ".join(missing))
        return resolved

    def _is_auth_failure(self, resp: Any) -> bool:
        if not isinstance(resp, dict):
            return False
        text = json.dumps(resp).lower()
        return any(k in text for k in ("invalid token", "token expired", "unauthorized", "dh-901", "808"))

    def _fetch_intraday_candles(self, security_id: str) -> Optional[pd.DataFrame]:
        current = now_ist()
        from_dt = current - timedelta(days=self.settings.lookback_days)
        for attempt in range(2):
            dhan = self._get_client(force_token_refresh=(attempt == 1))
            resp = dhan.intraday_minute_data(
                security_id=str(security_id),
                exchange_segment="NSE_EQ",
                instrument_type="EQUITY",
                from_date=from_dt.strftime("%Y-%m-%d 09:15:00"),
                to_date=current.strftime("%Y-%m-%d %H:%M:%S"),
                interval=self.settings.candle_interval,
                oi=False,
            )
            if isinstance(resp, dict) and resp.get("status") == "success":
                data = resp.get("data") or {}
                ts = data.get("timestamp") or []
                if not ts:
                    return None
                df = pd.DataFrame(
                    {
                        "timestamp": pd.to_datetime(ts, unit="s", utc=True).tz_convert(IST),
                        "open": pd.to_numeric(data.get("open", []), errors="coerce"),
                        "high": pd.to_numeric(data.get("high", []), errors="coerce"),
                        "low": pd.to_numeric(data.get("low", []), errors="coerce"),
                        "close": pd.to_numeric(data.get("close", []), errors="coerce"),
                        "volume": pd.to_numeric(data.get("volume", []), errors="coerce"),
                    }
                )
                return df.dropna(subset=["open", "high", "low", "close"]).sort_values("timestamp").reset_index(drop=True)
            if attempt == 0 and self._is_auth_failure(resp):
                logger.warning("Auth error detected on candle fetch; forcing token renewal...")
                continue
            return None
        return None

    def _fetch_live_day_changes(self, sym_to_id: Dict[str, str]) -> Dict[str, float]:
        changes: Dict[str, float] = {}
        try:
            dhan = self._get_client()
            sec_ids = [int(v) for v in sym_to_id.values()]
            resp = dhan.quote_data({"NSE_EQ": sec_ids})
            if self._is_auth_failure(resp):
                dhan = self._get_client(force_token_refresh=True)
                resp = dhan.quote_data({"NSE_EQ": sec_ids})
            if isinstance(resp, dict) and resp.get("status") == "success":
                qdata = resp.get("data", {}).get("NSE_EQ", {})
                id_to_sym = {v: k for k, v in sym_to_id.items()}
                for sid, payload in qdata.items():
                    ohlc = payload.get("ohlc") or {}
                    prev_close = float(ohlc.get("close", 0) or 0)
                    ltp = float(payload.get("last_price", 0) or 0)
                    if prev_close > 0 and ltp > 0 and sid in id_to_sym:
                        changes[id_to_sym[sid]] = ((ltp - prev_close) / prev_close) * 100.0
        except Exception as exc:
            logger.warning("Batch quote fetch skipped: %s", exc)
        return changes

    def _attach_stock_options(self, signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Resolve nearest-expiry ATM CE/PE stock option trades for triggered equity signals."""
        if not self.settings.enable_stock_options or not signals:
            return []

        option_trades: List[Dict[str, Any]] = []
        sl_mult = max(0.05, 1.0 - self.settings.option_sl_pct / 100.0)
        t1_mult = 1.0 + self.settings.option_t1_pct / 100.0
        t2_mult = 1.0 + self.settings.option_t2_pct / 100.0

        if self.settings.demo_mode:
            expiry_d = now_ist().date() + timedelta(days=10)
            exp_label = expiry_d.strftime("%d %b")
            for sig in signals:
                opt_type = "CE" if sig["side"] == "BUY" else "PE"
                spot = float(sig["entry"])
                step = 50 if spot >= 2000 else (20 if spot >= 1000 else (10 if spot >= 400 else 5))
                strike = round(spot / step) * step
                lot = DEMO_LOT_SIZES.get(sig["symbol"], 250)
                premium = round(max(6.0, spot * 0.022), 2)
                sl = round(premium * sl_mult, 2)
                t1 = round(premium * t1_mult, 2)
                t2 = round(premium * t2_mult, 2)
                opt_obj = {
                    "symbol": sig["symbol"],
                    "contract": f"{sig['symbol']} {exp_label} {int(strike)} {opt_type}",
                    "option_type": opt_type,
                    "action": "BUY",
                    "strike": float(strike),
                    "expiry": expiry_d.strftime("%Y-%m-%d"),
                    "lot_size": lot,
                    "security_id": f"DEMO_{sig['symbol']}_{int(strike)}_{opt_type}",
                    "entry": premium,
                    "sl": sl,
                    "target_1": t1,
                    "target_2": t2,
                    "capital_1_lot": round(premium * lot, 0),
                    "risk_1_lot": round((premium - sl) * lot, 0),
                    "spot_entry": sig["entry"],
                    "setup": sig["setup"],
                    "score": sig["score"],
                    "reason": sig["reason"],
                }
                sig["option_trade"] = opt_obj
                option_trades.append(opt_obj)
            return option_trades

        # Live mode: resolve from Dhan scrip master OPTSTK + batch quote_data on NSE_FNO
        try:
            opt_df = self._get_optstk_table()
        except Exception as exc:
            logger.warning("Could not load OPTSTK scrip master: %s", exc)
            return []

        if opt_df.empty:
            return []

        candidates: List[tuple[Dict[str, Any], Dict[str, Any]]] = []
        sec_ids: List[int] = []

        for sig in signals:
            sym = sig["symbol"]
            opt_type = "CE" if sig["side"] == "BUY" else "PE"
            spot = float(sig["entry"])
            matches = opt_df[(opt_df["_underlying"] == sym) & (opt_df["_opt_type"] == opt_type)]
            if matches.empty:
                continue
            nearest_exp = matches["_expiry_dt"].min()
            exp_matches = matches[matches["_expiry_dt"] == nearest_exp].copy()
            exp_matches["_dist"] = (exp_matches["_strike"] - spot).abs()
            best = exp_matches.sort_values("_dist").iloc[0]

            sec_id = str(best["_sec_id"])
            sec_ids.append(int(sec_id))
            strike_val = float(best["_strike"])
            strike_str = f"{int(strike_val)}" if strike_val.is_integer() else f"{strike_val:g}"
            exp_label = nearest_exp.strftime("%d %b")

            meta = {
                "symbol": sym,
                "contract": f"{sym} {exp_label} {strike_str} {opt_type}",
                "trading_symbol": str(best["_tsym"]),
                "option_type": opt_type,
                "action": "BUY",
                "strike": strike_val,
                "expiry": nearest_exp.strftime("%Y-%m-%d"),
                "lot_size": int(best["_lot"]),
                "security_id": sec_id,
                "spot_entry": sig["entry"],
                "setup": sig["setup"],
                "score": sig["score"],
                "reason": sig["reason"],
            }
            candidates.append((sig, meta))

        if not candidates:
            return []

        # Batch fetch live option premiums from NSE_FNO
        ltp_map: Dict[str, float] = {}
        try:
            dhan = self._get_client()
            resp = dhan.quote_data({"NSE_FNO": sec_ids})
            if self._is_auth_failure(resp):
                dhan = self._get_client(force_token_refresh=True)
                resp = dhan.quote_data({"NSE_FNO": sec_ids})
            if isinstance(resp, dict) and resp.get("status") == "success":
                fno_data = resp.get("data", {}).get("NSE_FNO", {})
                for sid, payload in fno_data.items():
                    ltp = float(payload.get("last_price", 0) or 0)
                    if ltp > 0:
                        ltp_map[str(sid)] = ltp
        except Exception as exc:
            logger.warning("Live NSE_FNO option quote fetch failed: %s", exc)

        for sig, meta in candidates:
            ltp = ltp_map.get(meta["security_id"])
            if ltp and ltp > 0:
                entry = round(ltp, 2)
                sl = round(entry * sl_mult, 2)
                t1 = round(entry * t1_mult, 2)
                t2 = round(entry * t2_mult, 2)
                cap = round(entry * meta["lot_size"], 0)
                risk = round((entry - sl) * meta["lot_size"], 0)
            else:
                entry = sl = t1 = t2 = cap = risk = None

            meta.update(
                {
                    "entry": entry,
                    "sl": sl,
                    "target_1": t1,
                    "target_2": t2,
                    "capital_1_lot": cap,
                    "risk_1_lot": risk,
                }
            )
            sig["option_trade"] = meta
            option_trades.append(meta)

        return option_trades

    def _generate_demo_candles(self, symbol: str, seed_offset: int) -> pd.DataFrame:
        bucket = int(time.time() // 600)
        rng = np.random.default_rng(100 + seed_offset + (bucket % 17))
        base = float(rng.uniform(450, 3200))
        current = now_ist().replace(second=0, microsecond=0)
        start = current.replace(hour=9, minute=15)
        prev_day = start - timedelta(days=1)
        iv = self.settings.candle_interval

        times = [prev_day + timedelta(minutes=iv * i) for i in range(75)] + [
            start + timedelta(minutes=iv * i) for i in range(36)
        ]
        mode = seed_offset % 4
        drift = 0.0019 if mode == 0 else (-0.0018 if mode == 1 else (0.0009 if mode == 2 else 0.0001))
        closes = [base]
        for _ in range(1, len(times)):
            closes.append(closes[-1] * (1 + rng.normal(drift, 0.0022)))
        c_arr = np.array(closes)
        o_arr = np.concatenate([[base], c_arr[:-1]])
        h_arr = np.maximum(o_arr, c_arr) * (1 + rng.uniform(0.0004, 0.0022, len(times)))
        l_arr = np.minimum(o_arr, c_arr) * (1 - rng.uniform(0.0004, 0.0022, len(times)))
        vols = rng.integers(18000, 65000, len(times)).astype(float)
        vols[-1] *= 2.5 if mode in {0, 1} else (1.5 if mode == 2 else 0.85)

        return pd.DataFrame(
            {
                "timestamp": pd.DatetimeIndex(times),
                "open": o_arr,
                "high": h_arr,
                "low": l_arr,
                "close": c_arr,
                "volume": vols,
            }
        )

    def analyze_symbol(
        self,
        symbol: str,
        df: Optional[pd.DataFrame],
        day_chg_override: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if df is None or len(df) < 25:
            return None

        w = df.copy()
        w["session_date"] = w["timestamp"].dt.date
        tp = (w["high"] + w["low"] + w["close"]) / 3.0
        w["cum_tpv"] = (tp * w["volume"]).groupby(w["session_date"]).cumsum()
        w["cum_vol"] = w["volume"].groupby(w["session_date"]).cumsum()
        w["vwap"] = w["cum_tpv"] / w["cum_vol"].replace(0, np.nan)
        w["ema9"] = w["close"].ewm(span=9, adjust=False).mean()
        w["ema21"] = w["close"].ewm(span=21, adjust=False).mean()
        w["rsi14"] = compute_rsi(w["close"], 14)
        w["atr14"] = compute_atr(w, 14)
        w["avg_vol20"] = w["volume"].rolling(20, min_periods=5).mean()
        w["rvol"] = w["volume"] / w["avg_vol20"].replace(0, np.nan)

        latest_date = w["session_date"].iloc[-1]
        today_df = w[w["session_date"] == latest_date]
        prev_df = w[w["session_date"] < latest_date]
        if today_df.empty:
            return None

        last = today_df.iloc[-1]
        prev_close = float(prev_df["close"].iloc[-1]) if not prev_df.empty else float(today_df["open"].iloc[0])
        close = float(last["close"])
        chg_pct = (
            day_chg_override
            if day_chg_override is not None
            else (((close - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0)
        )

        orb_bars = max(1, self.settings.orb_minutes // max(self.settings.candle_interval, 1))
        orb_win = today_df.iloc[:orb_bars]
        orb_high = float(orb_win["high"].max())
        orb_low = float(orb_win["low"].min())

        vwap = float(last["vwap"]) if pd.notna(last["vwap"]) else close
        ema9 = float(last["ema9"])
        ema21 = float(last["ema21"])
        rsi = float(last["rsi14"])
        atr = float(last["atr14"]) if pd.notna(last["atr14"]) else close * 0.005
        rvol = float(last["rvol"]) if pd.notna(last["rvol"]) else 0.0

        side = "NEUTRAL"
        setup = "NEUTRAL"
        score = 0.0
        reason = "No alignment"

        if close > orb_high and close > vwap and ema9 > ema21 and rvol >= max(1.5, self.settings.min_rvol) and 55 <= rsi <= 82:
            side = "BUY"
            setup = "LONG_ORB_VWAP"
            score = 80 + min(rvol, 5) * 4 + (rsi - 55) * 0.4
            reason = f"Above {self.settings.orb_minutes}m ORB ({orb_high:.1f}) & VWAP, EMA9>21, RVOL {rvol:.1f}x, RSI {rsi:.1f}"
        elif close < orb_low and close < vwap and ema9 < ema21 and rvol >= max(1.5, self.settings.min_rvol) and 18 <= rsi <= 45:
            side = "SELL"
            setup = "SHORT_ORB_VWAP"
            score = 80 + min(rvol, 5) * 4 + (45 - rsi) * 0.4
            reason = f"Below {self.settings.orb_minutes}m ORB ({orb_low:.1f}) & VWAP, EMA9<21, RVOL {rvol:.1f}x, RSI {rsi:.1f}"
        elif close > vwap and ema9 > ema21 and rvol >= self.settings.min_rvol and 52 <= rsi <= 78:
            side = "BUY"
            setup = "LONG_MOMENTUM"
            score = 55 + min(rvol, 5) * 3 + abs(chg_pct) * 2
            reason = f"Trend above VWAP & EMA9>21, RVOL {rvol:.1f}x, RSI {rsi:.1f}"
        elif close < vwap and ema9 < ema21 and rvol >= self.settings.min_rvol and 22 <= rsi <= 48:
            side = "SELL"
            setup = "SHORT_MOMENTUM"
            score = 55 + min(rvol, 5) * 3 + abs(chg_pct) * 2
            reason = f"Trend below VWAP & EMA9<21, RVOL {rvol:.1f}x, RSI {rsi:.1f}"

        entry = round(close, 2)
        sl = t1 = t2 = None
        qty = 0
        risk_unit = max(atr * self.settings.sl_atr_multiplier, close * 0.0025)

        if side == "BUY":
            sl_val = max(close - risk_unit, vwap - 0.5 * atr) if vwap < close else close - risk_unit
            risk = max(close - sl_val, close * 0.002)
            sl = round(close - risk, 2)
            t1 = round(close + 1.5 * risk, 2)
            t2 = round(close + 2.5 * risk, 2)
            qty = max(1, int(math.floor(self.settings.risk_per_trade_inr / risk)))
        elif side == "SELL":
            sl_val = min(close + risk_unit, vwap + 0.5 * atr) if vwap > close else close + risk_unit
            risk = max(sl_val - close, close * 0.002)
            sl = round(close + risk, 2)
            t1 = round(close - 1.5 * risk, 2)
            t2 = round(close - 2.5 * risk, 2)
            qty = max(1, int(math.floor(self.settings.risk_per_trade_inr / risk)))

        return {
            "symbol": symbol,
            "side": side,
            "setup": setup,
            "score": round(score, 1),
            "entry": entry,
            "sl": sl,
            "target_1": t1,
            "target_2": t2,
            "suggested_qty": qty,
            "chg_pct": round(chg_pct, 2),
            "vwap": round(vwap, 2),
            "ema9": round(ema9, 2),
            "ema21": round(ema21, 2),
            "rsi14": round(rsi, 1),
            "rvol": round(rvol, 2),
            "orb_high": round(orb_high, 2),
            "orb_low": round(orb_low, 2),
            "atr14": round(atr, 2),
            "retest_confirmed": bool(
                (side == "BUY" and len(today_df) >= 4 and (today_df.iloc[-5:-1]["close"] > orb_high).any() and float(last["close"]) > float(last["open"]))
                or (side == "SELL" and len(today_df) >= 4 and (today_df.iloc[-5:-1]["close"] < orb_low).any() and float(last["close"]) < float(last["open"]))
            ),
            "high_conviction": bool(score >= 85.0),
            "reason": reason,
            "option_trade": None,
            "last_bar": last["timestamp"].strftime("%Y-%m-%d %H:%M"),
        }

    def send_telegram_alerts(self, signals: List[Dict[str, Any]]) -> int:
        if not self.settings.telegram_bot_token or not self.settings.telegram_chat_id:
            return 0
        now = now_ist()
        cooldown = timedelta(minutes=self.settings.alert_cooldown_minutes)
        to_send = []
        for sig in signals:
            key = f"{sig['symbol']}:{sig['setup']}"
            last_sent = self._alert_history.get(key)
            if last_sent and (now - last_sent) < cooldown:
                continue
            to_send.append(sig)
            self._alert_history[key] = now

        if not to_send:
            return 0

        lines = [f"*Dhan Intraday Scanner ({now.strftime('%H:%M IST')})*"]
        for s in to_send[:6]:
            emoji = "🟢" if s["side"] == "BUY" else "🔴"
            opt = s.get("option_trade")
            opt_line = ""
            if opt:
                prem = f"₹{opt['entry']} (SL ₹{opt['sl']} | T1 ₹{opt['target_1']})" if opt.get("entry") else "Live quote N/A"
                opt_line = f"\n🎯 Option: BUY `{opt['contract']}` (Lot {opt['lot_size']}) @ {prem}"
            lines.append(
                f"{emoji} *{s['side']} {s['symbol']}* (`{s['setup']}`, Score {s['score']})\n"
                f"Eq: `{s['entry']}` | SL: `{s['sl']}` | T1: `{s['target_1']}` | T2: `{s['target_2']}` | Qty: `{s['suggested_qty']}`"
                f"{opt_line}\n"
                f"_{s['reason']}_"
            )
        text = "\n\n".join(lines)
        url = f"https://api.telegram.org/bot{self.settings.telegram_bot_token}/sendMessage"
        try:
            resp = requests.post(
                url,
                json={
                    "chat_id": self.settings.telegram_chat_id,
                    "text": text,
                    "parse_mode": "Markdown",
                },
                timeout=15,
            )
            resp.raise_for_status()
            return len(to_send)
        except Exception as exc:
            logger.warning("Telegram alert failed: %s", exc)
            return 0

    def send_high_conviction_alerts(self, index_setups: List[Dict[str, Any]], signals: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        """Collect HIGH CONVICTION (RETEST CONFIRMED) trades and push to ntfy / Telegram (respecting max_trades_per_day)."""
        now = now_ist()
        today_key = now.strftime("%Y-%m-%d")
        if getattr(self, "_alert_day", None) != today_key:
            self._alert_day = today_key
            self._daily_alert_count = 0

        hc_list: List[Dict[str, Any]] = []
        for it in index_setups:
            if it.get("high_conviction") and it.get("retest_confirmed"):
                opt = it.get("option_trade") or {}
                hc_list.append({
                    "id": f"{today_key}:{it['index']}:{it['option_type']}",
                    "category": "INDEX_OPTION",
                    "title": f"{it['signal']} — {opt.get('contract', it['index'])}",
                    "entry": opt.get("entry"),
                    "sl": opt.get("sl"),
                    "target_1": opt.get("target_1"),
                    "target_2": opt.get("target_2"),
                    "lot_size": opt.get("lot_size"),
                    "order_rule": opt.get("order_rule", "LIMIT ORDER ONLY"),
                    "vix_rule": opt.get("vix_rule", ""),
                    "size_guidance": opt.get("size_guidance", ""),
                    "reason": it.get("reason", ""),
                    "time": now.strftime("%H:%M IST"),
                })

        for sig in signals:
            if sig.get("high_conviction") and sig.get("retest_confirmed"):
                opt = sig.get("option_trade") or {}
                hc_list.append({
                    "id": f"{today_key}:{sig['symbol']}:{sig['setup']}",
                    "category": "STOCK_RETEST",
                    "title": f"RETEST {sig['side']} {sig['symbol']}" + (f" | {opt['contract']}" if opt else ""),
                    "entry": opt.get("entry") if opt else sig.get("entry"),
                    "sl": opt.get("sl") if opt else sig.get("sl"),
                    "target_1": opt.get("target_1") if opt else sig.get("target_1"),
                    "target_2": opt.get("target_2") if opt else sig.get("target_2"),
                    "lot_size": opt.get("lot_size", sig.get("suggested_qty")),
                    "order_rule": "LIMIT ORDER ONLY",
                    "vix_rule": "",
                    "size_guidance": "FULL SIZE" if sig["side"] == "SELL" else "REDUCED SIZE",
                    "reason": sig.get("reason", ""),
                    "time": now.strftime("%H:%M IST"),
                })

        sent = 0
        cooldown = timedelta(minutes=self.settings.alert_cooldown_minutes)
        for alert in hc_list:
            if self._daily_alert_count >= self.settings.max_trades_per_day:
                break
            key = alert["id"]
            last_sent = self._alert_history.get(key)
            if last_sent and (now - last_sent) < cooldown:
                continue
            self._alert_history[key] = now
            self._daily_alert_count += 1
            msg = (
                f"HIGH CONVICTION RETEST ({alert['time']})\n"
                f"{alert['title']}\n"
                f"Entry: Rs {alert['entry']} | SL: Rs {alert['sl']} | T1: Rs {alert['target_1']} | T2: Rs {alert['target_2']}\n"
                f"{alert['order_rule']} | {alert['size_guidance']}\n"
                f"{alert['reason']}"
            )
            if self.settings.ntfy_topic:
                try:
                    requests.post(
                        f"https://ntfy.sh/{self.settings.ntfy_topic}",
                        data=msg.encode("utf-8"),
                        headers={"Title": alert["title"], "Priority": "high", "Tags": "chart_with_upwards_trend"},
                        timeout=10,
                    )
                    sent += 1
                except Exception as exc:
                    logger.warning("ntfy push failed: %s", exc)
            if self.settings.telegram_bot_token and self.settings.telegram_chat_id:
                try:
                    requests.post(
                        f"https://api.telegram.org/bot{self.settings.telegram_bot_token}/sendMessage",
                        json={"chat_id": self.settings.telegram_chat_id, "text": msg},
                        timeout=10,
                    )
                    sent += 1
                except Exception as exc:
                    logger.warning("Telegram HC alert failed: %s", exc)
        return hc_list, sent

    def keep_token_alive(self) -> Dict[str, Any]:
        if not self.settings.demo_mode and (self.settings.dhan_client_id or self.token_manager.shared):
            try:
                self.token_manager.get_valid_token(force_refresh=False)
            except Exception as exc:
                logger.warning("Background token keep-alive check failed: %s", exc)
        return self.token_manager.status()

    def run_scan(self, force: bool = False) -> Dict[str, Any]:
        started = now_ist()
        market_open = is_nse_market_open(started)
        token_status = self.keep_token_alive()

        if not self.settings.demo_mode and not market_open and not self.settings.ignore_market_hours and not force:
            logger.info("NSE market closed (%s). Token checked; skipping live scan.", started.strftime("%a %H:%M IST"))
            return {
                "timestamp": started.strftime("%Y-%m-%d %H:%M:%S IST"),
                "mode": "LIVE",
                "market_open": False,
                "status": "SKIPPED_MARKET_CLOSED",
                "token_status": token_status,
                "signals": [],
                "index_setups": [],
                "high_conviction_alerts": [],
                "daily_trades_alerted": getattr(self, "_daily_alert_count", 0),
                "max_trades_per_day": self.settings.max_trades_per_day,
                "index_setups": [],
                "option_trades": [],
                "all_rows": [],
                "alerts_sent": 0,
                "error": None,
            }

        rows: List[Dict[str, Any]] = []
        error_msg: Optional[str] = None

        try:
            if self.settings.demo_mode:
                for idx, sym in enumerate(self.settings.watchlist):
                    candles = self._generate_demo_candles(sym, idx)
                    res = self.analyze_symbol(sym, candles)
                    if res:
                        rows.append(res)
            else:
                sym_to_id = self.resolve_symbols(self.settings.watchlist)
                day_changes = self._fetch_live_day_changes(sym_to_id)
                for sym, sec_id in sym_to_id.items():
                    try:
                        candles = self._fetch_intraday_candles(sec_id)
                        res = self.analyze_symbol(sym, candles, day_chg_override=day_changes.get(sym))
                        if res:
                            rows.append(res)
                    except Exception as sym_exc:
                        logger.warning("Symbol %s (%s) failed: %s", sym, sec_id, sym_exc)
                    time.sleep(0.15)
        except Exception as exc:
            logger.exception("Scan failed")
            error_msg = str(exc)

        rows.sort(key=lambda r: (r["score"], r["rvol"]), reverse=True)
        signals = [r for r in rows if r["side"] != "NEUTRAL"]
        option_trades = self._attach_stock_options(signals)
        index_setups = self.index_scanner.scan_all()
        high_conviction_alerts, hc_sent = self.send_high_conviction_alerts(index_setups, signals)
        alerts_sent = hc_sent

        result = {
            "timestamp": started.strftime("%Y-%m-%d %H:%M:%S IST"),
            "mode": "DEMO" if self.settings.demo_mode else "LIVE",
            "market_open": market_open,
            "status": "ERROR" if error_msg else "OK",
            "token_status": self.token_manager.status(),
            "index_setups": index_setups,
            "high_conviction_alerts": high_conviction_alerts,
            "daily_trades_alerted": getattr(self, "_daily_alert_count", 0),
            "max_trades_per_day": self.settings.max_trades_per_day,
            "index_setups": index_setups,
            "signals": signals,
            "option_trades": option_trades,
            "all_rows": rows,
            "alerts_sent": alerts_sent,
            "error": error_msg,
        }

        latest_path = self.settings.log_dir / "latest_scan.json"
        latest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if signals:
            day_log = self.settings.log_dir / f"signals_{started.strftime('%Y-%m-%d')}.jsonl"
            with day_log.open("a", encoding="utf-8") as fh:
                for s in signals:
                    fh.write(json.dumps({"scan_time": result["timestamp"], **s}) + "\n")

        logger.info(
            "Scan complete [%s]: %d equity setups, %d stock options, %d alerts.",
            result["mode"],
            len(signals),
            len(option_trades),
            alerts_sent,
        )
        return result


def print_cli_report(result: Dict[str, Any]) -> None:
    print(f"\n=== Dhan Intraday Scanner | {result['timestamp']} | Mode: {result['mode']} | Status: {result['status']} ===")
    if result.get("error"):
        print(f"ERROR: {result['error']}")
        return
    signals = result.get("signals", [])
    if not signals:
        print("No actionable trade setups found on this scan.")
        return
    df = pd.DataFrame(signals)[
        ["symbol", "side", "setup", "score", "entry", "sl", "target_1", "target_2", "suggested_qty"]
    ]
    try:
        from tabulate import tabulate

        print(tabulate(df, headers="keys", tablefmt="github", showindex=False))
        opts = result.get("option_trades", [])
        if opts:
            print("\n--- Matching NSE Stock Options (ATM Nearest Expiry) ---")
            odf = pd.DataFrame(opts)[
                ["contract", "action", "lot_size", "entry", "sl", "target_1", "target_2", "capital_1_lot"]
            ]
            print(tabulate(odf, headers="keys", tablefmt="github", showindex=False))
    except ImportError:
        print(df.to_string(index=False))
    idx_setups = result.get("index_setups", [])
    if idx_setups:
        print("\n--- NIFTY & BANKNIFTY Option Buyer ---")
        for item in idx_setups:
            opt = item.get("option_trade")
            opt_s = f" | BUY {opt['contract']} @ ₹{opt['entry']} (SL ₹{opt['sl']} | T1 ₹{opt['target_1']} | T2 ₹{opt['target_2']} | Δ {opt['delta']})" if opt else ""
            print(f"  {item['index']}: {item['signal']} | Price {item['spot_or_fut']} | VWAP {item['vwap']} | PCR {item['pcr']} | {item['oi_bias']}{opt_s}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DhanHQ v2 Live 10-Min Intraday Scanner")
    parser.add_argument("--once", action="store_true", help="Run a single scan and exit")
    parser.add_argument("--loop", action="store_true", help="Run continuously every SCAN_INTERVAL_MINUTES")
    parser.add_argument("--demo", action="store_true", help="Force synthetic demo mode")
    parser.add_argument("--force", action="store_true", help="Run even outside NSE market hours")
    parser.add_argument("--renew-token", action="store_true", help="Force immediate Dhan token renewal and exit")
    args = parser.parse_args()

    settings = Settings()
    if args.demo:
        settings.demo_mode = True
    scanner = DhanIntradayScanner(settings)

    if args.renew_token:
        scanner.token_manager.get_valid_token(force_refresh=True)
        print(json.dumps(scanner.token_manager.status(), indent=2))
        return

    if args.loop and not args.once:
        interval_sec = settings.scan_interval_minutes * 60
        logger.info("Starting continuous scanner loop (every %d min)...", settings.scan_interval_minutes)
        try:
            while True:
                res = scanner.run_scan(force=args.force)
                print_cli_report(res)
                time.sleep(interval_sec)
        except KeyboardInterrupt:
            logger.info("Scanner stopped.")
    else:
        res = scanner.run_scan(force=args.force or args.demo)
        print_cli_report(res)


if __name__ == "__main__":
    main()
