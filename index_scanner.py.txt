"""
Professional NIFTY & BANK NIFTY Option Buying Engine (DhanHQ v2).

Combines:
1. Nearest-month Index Futures (FUTIDX) 5-min candles for true institutional VWAP,
   15-min Opening Range (ORH/ORL), Previous Day High/Low (PDH/PDL), EMA 9/21, RSI 14, RVOL.
2. Live DhanHQ v2 Option Chain (/v2/optionchain) with pre-calculated Greeks (Delta, Theta, IV)
   and OI Change (oi - previous_oi) across ATM +/- 3 strikes to detect option-writer unwinding.
3. Delta-targeted strike selection (0.55 on normal days, 0.65 ITM on expiry day) with
   hard option-premium SL cap, 1.5R / 2.5R targets, and 15-20 min time-stop guidance.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, time as dtime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))
logger = logging.getLogger("dhan_index_scanner")

INDEX_SPECS = {
    "NIFTY": {
        "under_security_id": 13,
        "under_segment": "IDX_I",
        "strike_step": 50,
        "default_lot": 75,
        "max_orb_pct": 0.80,
        "sl_pct": 18.0,
    },
    "BANKNIFTY": {
        "under_security_id": 25,
        "under_segment": "IDX_I",
        "strike_step": 100,
        "default_lot": 30,
        "max_orb_pct": 1.10,
        "sl_pct": 20.0,
    },
}


def _now_ist() -> datetime:
    return datetime.now(IST)


def _session_window_tag(dt: datetime) -> Tuple[str, bool]:
    t = dt.time()
    if dt.weekday() >= 5 or t < dtime(9, 15) or t > dtime(15, 25):
        return "MARKET_CLOSED", False
    if dtime(9, 15) <= t < dtime(9, 30):
        return "ORB_FORMING", False
    if dtime(9, 30) <= t <= dtime(11, 15):
        return "PRIME_MORNING", True
    if dtime(11, 15) < t < dtime(13, 30):
        return "MIDDAY_CHOP_CAUTION", False
    if dtime(13, 30) <= t <= dtime(14, 50):
        return "PRIME_AFTERNOON", True
    return "CLOSING_SESSION", False


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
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


class IndexOptionBuyerScanner:
    """Scans NIFTY and BANKNIFTY for pro option-buying setups."""

    def __init__(self, parent_scanner) -> None:
        self.parent = parent_scanner
        self.settings = parent_scanner.settings
        self._fut_cache_date: Optional[str] = None
        self._fut_meta: Dict[str, Dict[str, Any]] = {}

    def _resolve_index_futures_and_lot(self, name: str) -> Dict[str, Any]:
        today_str = _now_ist().strftime("%Y-%m-%d")
        if self._fut_cache_date == today_str and name in self._fut_meta:
            return self._fut_meta[name]

        spec = INDEX_SPECS[name]
        meta = {
            "fut_security_id": None,
            "lot_size": spec["default_lot"],
        }
        try:
            df = self.parent._load_scrip_master()
            exch_col = "SEM_EXM_EXCH_ID" if "SEM_EXM_EXCH_ID" in df.columns else "EXCH_ID"
            seg_col = "SEM_SEGMENT" if "SEM_SEGMENT" in df.columns else "SEGMENT"
            inst_col = "SEM_INSTRUMENT_NAME" if "SEM_INSTRUMENT_NAME" in df.columns else "INSTRUMENT"
            sym_col = "SEM_TRADING_SYMBOL" if "SEM_TRADING_SYMBOL" in df.columns else "SYMBOL_NAME"
            id_col = "SEM_SMST_SECURITY_ID" if "SEM_SMST_SECURITY_ID" in df.columns else "SECURITY_ID"
            exp_col = "SEM_EXPIRY_DATE" if "SEM_EXPIRY_DATE" in df.columns else "SM_EXPIRY_DATE"
            lot_col = "SEM_LOT_UNITS" if "SEM_LOT_UNITS" in df.columns else "LOT_SIZE"

            sub = df[
                (df[exch_col].astype(str).str.upper() == "NSE")
                & (df[seg_col].astype(str).str.upper() == "D")
                & (df[inst_col].astype(str).str.upper() == "FUTIDX")
            ].copy()

            if not sub.empty:
                sub["_root"] = (
                    sub[sym_col]
                    .astype(str)
                    .str.upper()
                    .str.extract(r"^([A-Z]+)", expand=False)
                )
                sub["_exp"] = pd.to_datetime(sub[exp_col], errors="coerce").dt.date
                sub = sub[(sub["_root"] == name) & (sub["_exp"] >= _now_ist().date())].sort_values("_exp")
                if not sub.empty:
                    row = sub.iloc[0]
                    meta["fut_security_id"] = str(int(row[id_col]))
                    lot_val = pd.to_numeric(row[lot_col], errors="coerce")
                    if pd.notna(lot_val) and int(lot_val) > 0:
                        meta["lot_size"] = int(lot_val)
        except Exception as exc:
            logger.warning("Could not resolve %s FUTIDX from scrip master: %s", name, exc)

        self._fut_meta[name] = meta
        self._fut_cache_date = today_str
        return meta

    def _fetch_index_candles(self, name: str, fut_sec_id: Optional[str]) -> Tuple[Optional[pd.DataFrame], str]:
        dhan = self.parent._get_client()
        current = _now_ist()
        from_dt = current - timedelta(days=5)
        from_s = from_dt.strftime("%Y-%m-%d 09:15:00")
        to_s = current.strftime("%Y-%m-%d %H:%M:%S")

        # Prefer nearest-month FUTIDX for true volume & VWAP
        attempts = []
        if fut_sec_id:
            attempts.append((fut_sec_id, "NSE_FNO", "FUTIDX", "FUTURES"))
        attempts.append((str(INDEX_SPECS[name]["under_security_id"]), "IDX_I", "INDEX", "SPOT"))

        for sec_id, seg, inst, src_label in attempts:
            try:
                resp = dhan.intraday_minute_data(
                    security_id=sec_id,
                    exchange_segment=seg,
                    instrument_type=inst,
                    from_date=from_s,
                    to_date=to_s,
                    interval=5,
                    oi=False,
                )
                if self.parent._is_auth_failure(resp):
                    dhan = self.parent._get_client(force_token_refresh=True)
                    resp = dhan.intraday_minute_data(
                        security_id=sec_id,
                        exchange_segment=seg,
                        instrument_type=inst,
                        from_date=from_s,
                        to_date=to_s,
                        interval=5,
                        oi=False,
                    )
                if isinstance(resp, dict) and resp.get("status") == "success":
                    data = resp.get("data") or {}
                    ts = data.get("timestamp") or []
                    if ts:
                        df = pd.DataFrame(
                            {
                                "timestamp": pd.to_datetime(ts, unit="s", utc=True).tz_convert(IST),
                                "open": pd.to_numeric(data.get("open", []), errors="coerce"),
                                "high": pd.to_numeric(data.get("high", []), errors="coerce"),
                                "low": pd.to_numeric(data.get("low", []), errors="coerce"),
                                "close": pd.to_numeric(data.get("close", []), errors="coerce"),
                                "volume": pd.to_numeric(data.get("volume", [0] * len(ts)), errors="coerce").fillna(0),
                            }
                        )
                        df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("timestamp").reset_index(drop=True)
                        if len(df) >= 20:
                            return df, src_label
            except Exception as exc:
                logger.warning("%s %s candle fetch failed: %s", name, src_label, exc)
        return None, "NONE"

    def _fetch_option_chain_summary(self, name: str) -> Optional[Dict[str, Any]]:
        spec = INDEX_SPECS[name]
        try:
            dhan = self.parent._get_client()
            exp_resp = dhan.expiry_list(
                under_security_id=spec["under_security_id"],
                under_exchange_segment=spec["under_segment"],
            )
            if not isinstance(exp_resp, dict) or exp_resp.get("status") != "success":
                return None
            expiries = exp_resp.get("data") or []
            if not expiries:
                return None
            nearest_expiry = sorted(str(e) for e in expiries)[0]

            oc_resp = dhan.option_chain(
                under_security_id=spec["under_security_id"],
                under_exchange_segment=spec["under_segment"],
                expiry=nearest_expiry,
            )
            if not isinstance(oc_resp, dict) or oc_resp.get("status") != "success":
                return None
            data = oc_resp.get("data") or {}
            spot_ltp = float(data.get("last_price", 0) or 0)
            oc = data.get("oc") or {}
            if not oc or spot_ltp <= 0:
                return None

            parsed_strikes: List[Dict[str, Any]] = []
            for strike_key, legs in oc.items():
                try:
                    strike_val = float(strike_key)
                except ValueError:
                    continue
                ce = legs.get("ce") or {}
                pe = legs.get("pe") or {}
                parsed_strikes.append(
                    {
                        "strike": strike_val,
                        "ce_ltp": float(ce.get("last_price", 0) or 0),
                        "ce_oi": int(ce.get("oi", 0) or 0),
                        "ce_prev_oi": int(ce.get("previous_oi", 0) or 0),
                        "ce_delta": float((ce.get("greeks") or {}).get("delta", 0) or 0),
                        "ce_theta": float((ce.get("greeks") or {}).get("theta", 0) or 0),
                        "ce_iv": float(ce.get("implied_volatility", 0) or 0),
                        "ce_sec_id": str(ce.get("security_id", "") or ""),
                        "pe_ltp": float(pe.get("last_price", 0) or 0),
                        "pe_oi": int(pe.get("oi", 0) or 0),
                        "pe_prev_oi": int(pe.get("previous_oi", 0) or 0),
                        "pe_delta": float((pe.get("greeks") or {}).get("delta", 0) or 0),
                        "pe_theta": float((pe.get("greeks") or {}).get("theta", 0) or 0),
                        "pe_iv": float(pe.get("implied_volatility", 0) or 0),
                        "pe_sec_id": str(pe.get("security_id", "") or ""),
                    }
                )

            if not parsed_strikes:
                return None

            parsed_strikes.sort(key=lambda r: abs(r["strike"] - spot_ltp))
            near = parsed_strikes[:7]  # ATM +/- 3 strikes
            ce_oi_total = sum(r["ce_oi"] for r in near)
            pe_oi_total = sum(r["pe_oi"] for r in near)
            ce_oi_chg = sum(r["ce_oi"] - r["ce_prev_oi"] for r in near)
            pe_oi_chg = sum(r["pe_oi"] - r["pe_prev_oi"] for r in near)
            pcr = round(pe_oi_total / ce_oi_total, 2) if ce_oi_total > 0 else 1.0

            return {
                "spot_ltp": spot_ltp,
                "expiry": nearest_expiry,
                "is_expiry_day": nearest_expiry == _now_ist().strftime("%Y-%m-%d"),
                "pcr": pcr,
                "ce_oi_chg": ce_oi_chg,
                "pe_oi_chg": pe_oi_chg,
                "strikes": parsed_strikes,
            }
        except Exception as exc:
            logger.warning("%s option chain fetch failed: %s", name, exc)
            return None

    def _pick_contract_from_chain(
        self, name: str, opt_type: str, chain: Dict[str, Any], lot_size: int
    ) -> Optional[Dict[str, Any]]:
        spec = INDEX_SPECS[name]
        target_delta = 0.65 if chain["is_expiry_day"] else 0.55
        spot = chain["spot_ltp"]
        step = spec["strike_step"]

        prefix = "ce" if opt_type == "CE" else "pe"
        valid = [r for r in chain["strikes"] if r[f"{prefix}_ltp"] > 0]
        if not valid:
            return None

        # Prefer delta-based matching if Greeks are populated; else fallback to ATM / 1-step ITM
        with_delta = [r for r in valid if abs(r[f"{prefix}_delta"]) > 0.05]
        if with_delta:
            chosen = min(with_delta, key=lambda r: abs(abs(r[f"{prefix}_delta"]) - target_delta))
        else:
            desired_strike = round(spot / step) * step
            if chain["is_expiry_day"]:
                desired_strike = desired_strike - step if opt_type == "CE" else desired_strike + step
            chosen = min(valid, key=lambda r: abs(r["strike"] - desired_strike))

        entry = round(chosen[f"{prefix}_ltp"], 2)
        sl_pct = spec["sl_pct"] / 100.0
        risk = max(round(entry * sl_pct, 2), 2.0)
        sl = round(max(1.0, entry - risk), 2)
        t1 = round(entry + 1.5 * risk, 2)
        t2 = round(entry + 2.5 * risk, 2)
        exp_label = datetime.strptime(chain["expiry"], "%Y-%m-%d").strftime("%d %b")
        strike_int = int(chosen["strike"])

        return {
            "contract": f"{name} {exp_label} {strike_int} {opt_type}",
            "option_type": opt_type,
            "action": "BUY",
            "strike": strike_int,
            "expiry": chain["expiry"],
            "is_expiry_day": chain["is_expiry_day"],
            "lot_size": lot_size,
            "security_id": chosen[f"{prefix}_sec_id"],
            "entry": entry,
            "sl": sl,
            "target_1": t1,
            "target_2": t2,
            "delta": round(abs(chosen[f"{prefix}_delta"]), 2) if chosen[f"{prefix}_delta"] else target_delta,
            "theta": round(chosen[f"{prefix}_theta"], 2),
            "iv": round(chosen[f"{prefix}_iv"], 1),
            "capital_1_lot": round(entry * lot_size, 0),
            "risk_1_lot": round((entry - sl) * lot_size, 0),
            "time_stop": "15-20 min if < +0.5R",
        }

    def _demo_index_setup(self, name: str) -> Dict[str, Any]:
        spec = INDEX_SPECS[name]
        is_nifty = name == "NIFTY"
        spot = 25842.5 if is_nifty else 54610.0
        vwap = 25765.0 if is_nifty else 54790.0
        orh = 25795.0 if is_nifty else 54880.0
        orl = 25710.0 if is_nifty else 54695.0
        ema9 = 25818.0 if is_nifty else 54665.0
        ema21 = 25782.0 if is_nifty else 54745.0
        rsi = 65.4 if is_nifty else 34.8
        rvol = 1.92 if is_nifty else 1.76
        pcr = 1.24 if is_nifty else 0.78
        opt_type = "CE" if is_nifty else "PE"
        signal = "A+ BUY CE" if is_nifty else "A+ BUY PE"
        oi_bias = "Call Unwinding + Put Writing (Bullish)" if is_nifty else "Put Unwinding + Call Writing (Bearish)"
        expiry = (_now_ist().date() + timedelta(days=3)).strftime("%Y-%m-%d")
        exp_label = (_now_ist().date() + timedelta(days=3)).strftime("%d %b")
        strike = 25800 if is_nifty else 54700
        entry = 168.5 if is_nifty else 392.0
        sl = round(entry * (1 - spec["sl_pct"] / 100.0), 2)
        risk = entry - sl
        t1 = round(entry + 1.5 * risk, 2)
        t2 = round(entry + 2.5 * risk, 2)
        lot = spec["default_lot"]

        return {
            "index": name,
            "signal": signal,
            "side": "BUY",
            "option_type": opt_type,
            "score": 92.5 if is_nifty else 89.0,
            "window": "DEMO_PRIME",
            "data_source": "FUTURES (DEMO)",
            "spot_or_fut": spot,
            "vwap": vwap,
            "ema9": ema9,
            "ema21": ema21,
            "rsi14": rsi,
            "rvol": rvol,
            "orb_high": orh,
            "orb_low": orl,
            "pcr": pcr,
            "oi_bias": oi_bias,
            "reason": f"{'Above' if is_nifty else 'Below'} 15m ORB & VWAP, EMA9{'>' if is_nifty else '<'}21, RVOL {rvol}x, {oi_bias}",
            "option_trade": {
                "contract": f"{name} {exp_label} {strike} {opt_type}",
                "option_type": opt_type,
                "action": "BUY",
                "strike": strike,
                "expiry": expiry,
                "is_expiry_day": False,
                "lot_size": lot,
                "security_id": f"DEMO_{name}_{strike}_{opt_type}",
                "entry": entry,
                "sl": sl,
                "target_1": t1,
                "target_2": t2,
                "delta": 0.56,
                "theta": -14.2 if is_nifty else -26.5,
                "iv": 13.4 if is_nifty else 15.1,
                "capital_1_lot": round(entry * lot, 0),
                "risk_1_lot": round(risk * lot, 0),
                "time_stop": "15-20 min if < +0.5R",
            },
        }

    def scan_index(self, name: str) -> Dict[str, Any]:
        if self.settings.demo_mode:
            return self._demo_index_setup(name)

        spec = INDEX_SPECS[name]
        meta = self._resolve_index_futures_and_lot(name)
        df, src_label = self._fetch_index_candles(name, meta["fut_security_id"])
        chain = self._fetch_option_chain_summary(name)
        window_tag, is_prime = _session_window_tag(_now_ist())

        if df is None or len(df) < 20:
            return {
                "index": name,
                "signal": "NO_DATA",
                "side": "NEUTRAL",
                "option_type": None,
                "score": 0.0,
                "window": window_tag,
                "data_source": src_label,
                "spot_or_fut": chain["spot_ltp"] if chain else None,
                "vwap": None,
                "ema9": None,
                "ema21": None,
                "rsi14": None,
                "rvol": None,
                "orb_high": None,
                "orb_low": None,
                "pcr": chain["pcr"] if chain else None,
                "oi_bias": "Insufficient candles",
                "reason": "Waiting for intraday candles from Dhan API.",
                "option_trade": None,
            }

        w = df.copy()
        w["session_date"] = w["timestamp"].dt.date
        tp = (w["high"] + w["low"] + w["close"]) / 3.0
        vol_ok = w["volume"].sum() > 0
        if vol_ok:
            w["cum_tpv"] = (tp * w["volume"]).groupby(w["session_date"]).cumsum()
            w["cum_vol"] = w["volume"].groupby(w["session_date"]).cumsum()
            w["vwap"] = w["cum_tpv"] / w["cum_vol"].replace(0, np.nan)
            w["avg_vol20"] = w["volume"].rolling(20, min_periods=5).mean()
            w["rvol"] = w["volume"] / w["avg_vol20"].replace(0, np.nan)
        else:
            w["vwap"] = tp.groupby(w["session_date"]).expanding().mean().reset_index(level=0, drop=True)
            w["rvol"] = 1.5

        w["ema9"] = w["close"].ewm(span=9, adjust=False).mean()
        w["ema21"] = w["close"].ewm(span=21, adjust=False).mean()
        w["rsi14"] = _compute_rsi(w["close"], 14)
        w["atr14"] = _compute_atr(w, 14)

        latest_date = w["session_date"].iloc[-1]
        today_df = w[w["session_date"] == latest_date]
        last = today_df.iloc[-1]
        orb_win = today_df.iloc[:3]  # 3 x 5-min = 15-min Opening Range
        orh = float(orb_win["high"].max())
        orl = float(orb_win["low"].min())
        orb_pct = ((orh - orl) / orl) * 100.0 if orl > 0 else 0.0

        close = float(last["close"])
        vwap = float(last["vwap"]) if pd.notna(last["vwap"]) else close
        ema9 = float(last["ema9"])
        ema21 = float(last["ema21"])
        rsi = float(last["rsi14"])
        rvol = float(last["rvol"]) if pd.notna(last["rvol"]) else 1.0

        # Option chain OI unwinding check
        oi_bullish = False
        oi_bearish = False
        oi_bias = "Option chain unavailable"
        pcr = None
        if chain:
            pcr = chain["pcr"]
            ce_chg = chain["ce_oi_chg"]
            pe_chg = chain["pe_oi_chg"]
            if ce_chg < 0 and pe_chg > 0:
                oi_bullish = True
                oi_bias = "Call Unwinding + Put Writing (Bullish)"
            elif pe_chg < 0 and ce_chg > 0:
                oi_bearish = True
                oi_bias = "Put Unwinding + Call Writing (Bearish)"
            elif pe_chg > ce_chg and pcr >= 1.05:
                oi_bullish = True
                oi_bias = f"Put Writing Dominance (PCR {pcr})"
            elif ce_chg > pe_chg and pcr <= 0.90:
                oi_bearish = True
                oi_bias = f"Call Writing Dominance (PCR {pcr})"
            else:
                oi_bias = f"Balanced OI (PCR {pcr})"

        signal = "WAIT"
        opt_type = None
        score = 0.0
        reasons = []

        exhausted = orb_pct > spec["max_orb_pct"]
        if exhausted:
            reasons.append(f"15m ORB wide ({orb_pct:.2f}% > {spec['max_orb_pct']}%)")

        if close > orh and close > vwap and ema9 > ema21 and 56 <= rsi <= 78 and rvol >= 1.3:
            opt_type = "CE"
            if oi_bullish and not exhausted:
                signal = "A+ BUY CE"
                score = 90.0 + min(rvol, 3.0) * 3.0
            else:
                signal = "MOMENTUM BUY CE"
                score = 70.0 + min(rvol, 3.0) * 2.0
            reasons.append(f"Above 15m ORH ({orh:.1f}) & VWAP, EMA9>21, RSI {rsi:.1f}, RVOL {rvol:.1f}x")
        elif close < orl and close < vwap and ema9 < ema21 and 22 <= rsi <= 44 and rvol >= 1.3:
            opt_type = "PE"
            if oi_bearish and not exhausted:
                signal = "A+ BUY PE"
                score = 90.0 + min(rvol, 3.0) * 3.0
            else:
                signal = "MOMENTUM BUY PE"
                score = 70.0 + min(rvol, 3.0) * 2.0
            reasons.append(f"Below 15m ORL ({orl:.1f}) & VWAP, EMA9<21, RSI {rsi:.1f}, RVOL {rvol:.1f}x")
        else:
            reasons.append(f"No clean ORB+VWAP alignment (Price {close:.1f}, VWAP {vwap:.1f}, RSI {rsi:.1f})")

        if not is_prime and signal != "WAIT":
            reasons.append(f"Note: {window_tag}")

        option_trade = None
        if opt_type and chain:
            option_trade = self._pick_contract_from_chain(name, opt_type, chain, meta["lot_size"])

        return {
            "index": name,
            "signal": signal,
            "side": "BUY" if opt_type else "NEUTRAL",
            "option_type": opt_type,
            "score": round(score, 1),
            "window": window_tag,
            "data_source": src_label,
            "spot_or_fut": round(close, 2),
            "vwap": round(vwap, 2),
            "ema9": round(ema9, 2),
            "ema21": round(ema21, 2),
            "rsi14": round(rsi, 1),
            "rvol": round(rvol, 2),
            "orb_high": round(orh, 2),
            "orb_low": round(orl, 2),
            "pcr": pcr,
            "oi_bias": oi_bias,
            "reason": " • ".join(reasons),
            "option_trade": option_trade,
        }

    def scan_all(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for idx, name in enumerate(("NIFTY", "BANKNIFTY")):
            if idx > 0 and not self.settings.demo_mode:
                time.sleep(3.2)  # Dhan Option Chain rate limit: 1 unique req / 3s
            try:
                results.append(self.scan_index(name))
            except Exception as exc:
                logger.warning("Index scan failed for %s: %s", name, exc)
        return results
