"""
Power of Stocks Option Buying Course + Pro Retest Engine for NIFTY & BANK NIFTY (DhanHQ v2).

Implements decoded course rules:
1. Market Cycle & 2-Day Sideways Box detector (EP-3, EP-12):
   - Prior 1-2 days sideways (BN <= 250 pts, NIFTY <= 120 pts) -> JACKPOT BOX BREAKOUT (aim 1:3 / 1:4)
   - Prior day big trend (BN >= 400 pts, NIFTY >= 200 pts) -> POST-TREND VOLATILITY CAUTION
2. India VIX Dynamic R:R Rule (EP-9):
   - VIX < 17 -> target minimum 1:3 R:R, then trail
   - VIX >= 17 -> target 1:2 R:R, then trail (trail after 1:1 if VIX >= 20)
3. Momentum Windows & Falling-Market Edge (EP-4, EP-11):
   - Prime Window 1: 09:15-10:30 IST | Chop Caution: 10:30-12:00 IST | Prime Window 2: 12:00-15:00 IST
   - Falling market (PE) gets higher conviction weightage & full-size tag vs reduced-size on slow CE moves
4. Breakout + Retest Confirmation (EP-11 + User Request):
   - Detects breakout of 15-min ORB / PDH-PDL / 2-Day Box followed by pullback retest & rejection close
   - Flags HIGH CONVICTION (RETEST CONFIRMED) for instant app + ntfy/Telegram alerts
5. Premium-Based Strike Selection & Hard SL Cap (EP-8, EP-9, EP-11, EP-12):
   - Rejects premiums > Rs 300 (high slippage)
   - BANK NIFTY: Rs 100-150 sweet spot (or Rs 150-250 morning first trade; Rs 30-40 expiry >12pm jackpot), max SL Rs 35-40
   - NIFTY: Rs 25-80 sweet spot (or Rs 30-40 expiry >12pm jackpot), max SL Rs 15-20
   - Always enforces LIMIT ORDER ONLY warning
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
        "sideways_pts": 120.0,
        "trending_pts": 200.0,
        "sweet_prem_min": 25.0,
        "sweet_prem_max": 90.0,
        "morning_prem_min": 60.0,
        "morning_prem_max": 140.0,
        "max_sl_pts": 20.0,
    },
    "BANKNIFTY": {
        "under_security_id": 25,
        "under_segment": "IDX_I",
        "strike_step": 100,
        "default_lot": 30,
        "sideways_pts": 250.0,
        "trending_pts": 400.0,
        "sweet_prem_min": 100.0,
        "sweet_prem_max": 150.0,
        "morning_prem_min": 150.0,
        "morning_prem_max": 250.0,
        "max_sl_pts": 40.0,
    },
}


def _now_ist() -> datetime:
    return datetime.now(IST)


def _session_window_tag(dt: datetime) -> Tuple[str, bool, bool]:
    """Return (window_label, is_prime_window, is_afternoon_after_12)."""
    t = dt.time()
    if dt.weekday() >= 5 or t < dtime(9, 15) or t > dtime(15, 25):
        return "MARKET_CLOSED", False, False
    if dtime(9, 15) <= t <= dtime(10, 30):
        return "PRIME_MORNING (09:15-10:30)", True, False
    if dtime(10, 30) < t < dtime(12, 0):
        return "CHOP_CAUTION (10:30-12:00)", False, False
    if dtime(12, 0) <= t <= dtime(15, 0):
        return "PRIME_AFTERNOON (12:00-15:00)", True, True
    return "CLOSING_SESSION", False, True


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)


def _detect_breakout_and_retest(
    today_df: pd.DataFrame,
    level: float,
    direction: str,
    vwap: float,
    ema9: float,
    tol_pct: float = 0.0018,
) -> Tuple[bool, bool, str]:
    """
    Check if price broke `level` and then completed a clean retest + continuation candle.
    Returns (is_breakout, retest_confirmed, detail_text).
    """
    if len(today_df) < 4 or level <= 0:
        return False, False, ""

    recent = today_df.iloc[-7:]  # last ~35 mins of 5m candles
    last = recent.iloc[-1]
    close = float(last["close"])
    open_p = float(last["open"])
    tol = level * tol_pct

    if direction == "BUY":
        if close <= level:
            return False, False, ""
        # Look for an earlier close above level, then a touch/dip near level or ema9/vwap without closing below
        prior = recent.iloc[:-1]
        broke_earlier = (prior["close"] > level).any()
        touched_zone = (
            ((prior["low"] <= level + tol) & (prior["close"] >= level - tol * 0.5)).any()
            or ((float(last["low"]) <= max(level, ema9) + tol) and close > open_p)
        )
        retest_ok = bool(broke_earlier and touched_zone and close > open_p and close > vwap)
        if retest_ok:
            return True, True, f"Breakout + Retest confirmed above {level:.1f}"
        return True, False, f"Fresh breakout above {level:.1f} (awaiting retest)"

    # SELL (PE)
    if close >= level:
        return False, False, ""
    prior = recent.iloc[:-1]
    broke_earlier = (prior["close"] < level).any()
    touched_zone = (
        ((prior["high"] >= level - tol) & (prior["close"] <= level + tol * 0.5)).any()
        or ((float(last["high"]) >= min(level, ema9) - tol) and close < open_p)
    )
    retest_ok = bool(broke_earlier and touched_zone and close < open_p and close < vwap)
    if retest_ok:
        return True, True, f"Breakdown + Retest confirmed below {level:.1f}"
    return True, False, f"Fresh breakdown below {level:.1f} (awaiting retest)"


class IndexOptionBuyerScanner:
    """Scans NIFTY & BANKNIFTY using Power of Stocks Option Buying Course + Retest rules."""

    def __init__(self, parent_scanner) -> None:
        self.parent = parent_scanner
        self.settings = parent_scanner.settings
        self._fut_cache_date: Optional[str] = None
        self._fut_meta: Dict[str, Dict[str, Any]] = {}
        self._vix_sec_id: int = 21

    def _fetch_india_vix(self) -> float:
        """Fetch live India VIX from Dhan IDX_I (fallback 14.5 if unavailable)."""
        if self.settings.demo_mode:
            return 13.8
        try:
            dhan = self.parent._get_client()
            resp = dhan.ticker_data({"IDX_I": [self._vix_sec_id]})
            if isinstance(resp, dict) and resp.get("status") == "success":
                vix_data = resp.get("data", {}).get("IDX_I", {})
                payload = vix_data.get(str(self._vix_sec_id)) or {}
                ltp = float(payload.get("last_price", 0) or 0)
                if 5.0 <= ltp <= 95.0:
                    return round(ltp, 2)
        except Exception as exc:
            logger.warning("India VIX fetch failed: %s", exc)
        return 14.5

    def _resolve_index_futures_and_lot(self, name: str) -> Dict[str, Any]:
        today_str = _now_ist().strftime("%Y-%m-%d")
        if self._fut_cache_date == today_str and name in self._fut_meta:
            return self._fut_meta[name]

        spec = INDEX_SPECS[name]
        meta = {"fut_security_id": None, "lot_size": spec["default_lot"]}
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
                sub["_root"] = sub[sym_col].astype(str).str.upper().str.extract(r"^([A-Z]+)", expand=False)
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
        from_dt = current - timedelta(days=7)
        from_s = from_dt.strftime("%Y-%m-%d 09:15:00")
        to_s = current.strftime("%Y-%m-%d %H:%M:%S")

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
            near = parsed_strikes[:7]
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

    def _pick_course_strike(
        self,
        name: str,
        opt_type: str,
        chain: Dict[str, Any],
        lot_size: int,
        vix: float,
        is_afternoon: bool,
        box_breakout: bool,
    ) -> Optional[Dict[str, Any]]:
        """
        Select strike using Power of Stocks premium-zone rules (EP-8, EP-9, EP-11):
        - Reject premiums > Rs 300
        - Expiry afternoon (>12:00): Rs 30-40 jackpot zone
        - Intraday trend sweet spot: BN Rs 100-150 (SL cap Rs 35-40), NIFTY Rs 25-90 (SL cap Rs 15-20)
        - VIX < 17 -> target 1:3 (or 1:4 on 2-day box breakout); VIX >= 17 -> target 1:2 + trail
        """
        spec = INDEX_SPECS[name]
        prefix = "ce" if opt_type == "CE" else "pe"
        valid = [r for r in chain["strikes"] if 8.0 <= r[f"{prefix}_ltp"] <= 300.0]
        if not valid:
            return None

        if chain["is_expiry_day"] and is_afternoon:
            target_prem = 35.0
            mode_tag = "EXPIRY JACKPOT (Rs 30-40)"
        else:
            target_prem = (spec["sweet_prem_min"] + spec["sweet_prem_max"]) / 2.0
            mode_tag = f"SWEET SPOT (Rs {int(spec['sweet_prem_min'])}-{int(spec['sweet_prem_max'])})"

        chosen = min(valid, key=lambda r: abs(r[f"{prefix}_ltp"] - target_prem))
        entry = round(chosen[f"{prefix}_ltp"], 2)

        # Hard SL cap per EP-8 / EP-9 / EP-11
        max_sl = spec["max_sl_pts"]
        if chain["is_expiry_day"] and is_afternoon and entry <= 50:
            risk = round(min(max(entry * 0.45, 10.0), 20.0), 2)
        else:
            risk = round(min(max(entry * 0.25, 10.0), max_sl), 2)

        sl = round(max(1.0, entry - risk), 2)
        # VIX dynamic R:R (EP-9) + 2-Day Box Breakout (EP-3)
        if vix < 17.0:
            rr1 = 2.0
            rr2 = 4.0 if box_breakout else 3.0
            vix_rule = f"VIX {vix} (<17): Hold for 1:{int(rr2)} then trail"
        else:
            rr1 = 1.5 if vix >= 20.0 else 2.0
            rr2 = 2.5 if vix >= 20.0 else 3.0
            vix_rule = f"VIX {vix} (>=17): Book/trail at 1:2 (start trail at 1:1)"

        t1 = round(entry + rr1 * risk, 2)
        t2 = round(entry + rr2 * risk, 2)
        exp_label = datetime.strptime(chain["expiry"], "%Y-%m-%d").strftime("%d %b")
        strike_int = int(chosen["strike"])

        return {
            "contract": f"{name} {exp_label} {strike_int} {opt_type}",
            "option_type": opt_type,
            "action": "BUY",
            "strike": strike_int,
            "expiry": chain["expiry"],
            "is_expiry_day": chain["is_expiry_day"],
            "strike_mode": mode_tag,
            "order_rule": "LIMIT ORDER ONLY (No Market Order)",
            "lot_size": lot_size,
            "security_id": chosen[f"{prefix}_sec_id"],
            "entry": entry,
            "sl": sl,
            "sl_pts": risk,
            "target_1": t1,
            "target_2": t2,
            "rr_label": f"1:{rr1:g} / 1:{rr2:g}",
            "vix_rule": vix_rule,
            "delta": round(abs(chosen[f"{prefix}_delta"]), 2) if chosen[f"{prefix}_delta"] else 0.45,
            "iv": round(chosen[f"{prefix}_iv"], 1),
            "capital_1_lot": round(entry * lot_size, 0),
            "risk_1_lot": round(risk * lot_size, 0),
            "size_guidance": "FULL SIZE (Falling Market Edge)" if opt_type == "PE" else "REDUCED SIZE (Slow Rising Market)",
        }

    def _demo_index_setup(self, name: str, vix: float) -> Dict[str, Any]:
        spec = INDEX_SPECS[name]
        is_bn = name == "BANKNIFTY"
        opt_type = "PE" if is_bn else "CE"
        spot = 54480.0 if is_bn else 25845.0
        vwap = 54690.0 if is_bn else 25765.0
        orh = 54780.0 if is_bn else 25795.0
        orl = 54590.0 if is_bn else 25710.0
        rsi = 33.4 if is_bn else 64.2
        rvol = 1.95 if is_bn else 1.72
        pcr = 0.76 if is_bn else 1.25
        retest_confirmed = True
        high_conviction = True
        expiry = (_now_ist().date() + timedelta(days=3)).strftime("%Y-%m-%d")
        exp_label = (_now_ist().date() + timedelta(days=3)).strftime("%d %b")
        strike = 54200 if is_bn else 25950
        entry = 128.0 if is_bn else 48.0
        risk = 32.0 if is_bn else 15.0
        sl = round(entry - risk, 2)
        t1 = round(entry + 2.0 * risk, 2)
        t2 = round(entry + 3.0 * risk, 2)
        lot = spec["default_lot"]

        return {
            "index": name,
            "signal": f"HIGH CONVICTION BUY {opt_type}",
            "high_conviction": high_conviction,
            "retest_confirmed": retest_confirmed,
            "side": "BUY",
            "option_type": opt_type,
            "score": 96.0 if is_bn else 91.5,
            "vix": vix,
            "market_cycle": "SIDEWAYS_BOX_BREAKOUT (Aim 1:3-1:4)" if is_bn else "NORMAL_TREND (Aim 1:3)",
            "window": "PRIME_MORNING (09:15-10:30)",
            "data_source": "FUTURES (DEMO)",
            "spot_or_fut": spot,
            "vwap": vwap,
            "rsi14": rsi,
            "rvol": rvol,
            "orb_high": orh,
            "orb_low": orl,
            "pcr": pcr,
            "oi_bias": "Put Unwinding + Call Writing (Bearish)" if is_bn else "Call Unwinding + Put Writing (Bullish)",
            "reason": (
                "Breakdown + Retest confirmed below 2-Day Box & ORL (54590), below VWAP, PE Falling-Market Edge"
                if is_bn
                else "Breakout + Retest confirmed above 15m ORH (25795) & VWAP, Call Unwinding"
            ),
            "option_trade": {
                "contract": f"{name} {exp_label} {strike} {opt_type}",
                "option_type": opt_type,
                "action": "BUY",
                "strike": strike,
                "expiry": expiry,
                "is_expiry_day": False,
                "strike_mode": f"SWEET SPOT (Rs {int(spec['sweet_prem_min'])}-{int(spec['sweet_prem_max'])})",
                "order_rule": "LIMIT ORDER ONLY (No Market Order)",
                "lot_size": lot,
                "security_id": f"DEMO_{name}_{strike}_{opt_type}",
                "entry": entry,
                "sl": sl,
                "sl_pts": risk,
                "target_1": t1,
                "target_2": t2,
                "rr_label": "1:2 / 1:3",
                "vix_rule": f"VIX {vix} (<17): Hold for 1:3 then trail",
                "delta": 0.48,
                "iv": 13.8,
                "capital_1_lot": round(entry * lot, 0),
                "risk_1_lot": round(risk * lot, 0),
                "size_guidance": "FULL SIZE (Falling Market Edge)" if is_bn else "REDUCED SIZE (Slow Rising Market)",
            },
        }

    def scan_index(self, name: str, vix: float) -> Dict[str, Any]:
        if self.settings.demo_mode:
            return self._demo_index_setup(name, vix)

        spec = INDEX_SPECS[name]
        meta = self._resolve_index_futures_and_lot(name)
        df, src_label = self._fetch_index_candles(name, meta["fut_security_id"])
        chain = self._fetch_option_chain_summary(name)
        window_tag, is_prime, is_afternoon = _session_window_tag(_now_ist())

        if df is None or len(df) < 20:
            return {
                "index": name,
                "signal": "WAIT",
                "high_conviction": False,
                "retest_confirmed": False,
                "side": "NEUTRAL",
                "option_type": None,
                "score": 0.0,
                "vix": vix,
                "market_cycle": "CHECKING",
                "window": window_tag,
                "data_source": src_label,
                "spot_or_fut": chain["spot_ltp"] if chain else None,
                "vwap": None,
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
        if w["volume"].sum() > 0:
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

        dates = sorted(w["session_date"].unique())
        latest_date = dates[-1]
        today_df = w[w["session_date"] == latest_date]
        prev_dates = dates[:-1]

        # Power of Stocks Market Cycle & 2-Day Sideways Box (EP-3)
        cycle_label = "NORMAL_CYCLE"
        box_breakout_ready = False
        pdh = pdl = None
        if prev_dates:
            prev1 = w[w["session_date"] == prev_dates[-1]]
            pdh = float(prev1["high"].max())
            pdl = float(prev1["low"].min())
            prev1_range = pdh - pdl
            if len(prev_dates) >= 2:
                prev2 = w[w["session_date"].isin(prev_dates[-2:])]
                box_range = float(prev2["high"].max() - prev2["low"].min())
                if box_range <= spec["sideways_pts"] * 1.25:
                    cycle_label = f"2-DAY SIDEWAYS BOX ({box_range:.0f} pts) -> BIG TREND EXPECTED"
                    box_breakout_ready = True
                    pdh = float(prev2["high"].max())
                    pdl = float(prev2["low"].min())
            if not box_breakout_ready:
                if prev1_range <= spec["sideways_pts"]:
                    cycle_label = f"PRIOR DAY SIDEWAYS ({prev1_range:.0f} pts) -> BREAKOUT READY"
                    box_breakout_ready = True
                elif prev1_range >= spec["trending_pts"]:
                    cycle_label = f"POST-TREND CAUTION (Prev {prev1_range:.0f} pts -> Volatile Risk)"

        last = today_df.iloc[-1]
        orb_win = today_df.iloc[:3]  # 15-min Opening Range
        orh = float(orb_win["high"].max())
        orl = float(orb_win["low"].min())
        close = float(last["close"])
        vwap = float(last["vwap"]) if pd.notna(last["vwap"]) else close
        ema9 = float(last["ema9"])
        ema21 = float(last["ema21"])
        rsi = float(last["rsi14"])
        rvol = float(last["rvol"]) if pd.notna(last["rvol"]) else 1.0

        # Option Chain OI Unwinding
        oi_bullish = oi_bearish = False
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

        # Check Breakout + Retest across ORH/PDH (BUY CE) or ORL/PDL (BUY PE)
        buy_lvl = max(orh, pdh) if (pdh and abs(pdh - orh) / orh < 0.005) else orh
        sell_lvl = min(orl, pdl) if (pdl and abs(pdl - orl) / orl < 0.005) else orl

        is_bo_buy, retest_buy, det_buy = _detect_breakout_and_retest(today_df, buy_lvl, "BUY", vwap, ema9)
        is_bo_sell, retest_sell, det_sell = _detect_breakout_and_retest(today_df, sell_lvl, "SELL", vwap, ema9)

        signal = "WAIT"
        opt_type = None
        retest_confirmed = False
        high_conviction = False
        score = 0.0
        reason = f"No confirmed breakout/retest (Price {close:.1f}, VWAP {vwap:.1f}, ORH {orh:.1f}, ORL {orl:.1f})"

        # PE Falling Market Setup (Higher Weightage per EP-4!)
        if is_bo_sell and close < vwap and ema9 < ema21 and 20 <= rsi <= 46 and rvol >= 1.25:
            opt_type = "PE"
            retest_confirmed = retest_sell
            score = 72.0 + (12.0 if retest_confirmed else 0.0) + (8.0 if oi_bearish else 0.0) + (6.0 if box_breakout_ready else 0.0) + (5.0 if is_prime else -8.0)
            high_conviction = bool(retest_confirmed and score >= 85.0)
            signal = "HIGH CONVICTION BUY PE" if high_conviction else ("RETEST BUY PE" if retest_confirmed else "BREAKOUT BUY PE")
            reason = f"{det_sell} • PE Falling-Market Edge • {oi_bias}"
        elif is_bo_buy and close > vwap and ema9 > ema21 and 54 <= rsi <= 80 and rvol >= 1.25:
            opt_type = "CE"
            retest_confirmed = retest_buy
            score = 66.0 + (12.0 if retest_confirmed else 0.0) + (8.0 if oi_bullish else 0.0) + (6.0 if box_breakout_ready else 0.0) + (5.0 if is_prime else -8.0)
            high_conviction = bool(retest_confirmed and score >= 85.0)
            signal = "HIGH CONVICTION BUY CE" if high_conviction else ("RETEST BUY CE" if retest_confirmed else "BREAKOUT BUY CE")
            reason = f"{det_buy} • Reduced Size on Rising Market • {oi_bias}"

        option_trade = None
        if opt_type and chain:
            option_trade = self._pick_course_strike(
                name, opt_type, chain, meta["lot_size"], vix, is_afternoon, box_breakout_ready
            )

        return {
            "index": name,
            "signal": signal,
            "high_conviction": high_conviction,
            "retest_confirmed": retest_confirmed,
            "side": "BUY" if opt_type else "NEUTRAL",
            "option_type": opt_type,
            "score": round(score, 1),
            "vix": vix,
            "market_cycle": cycle_label,
            "window": window_tag,
            "data_source": src_label,
            "spot_or_fut": round(close, 2),
            "vwap": round(vwap, 2),
            "rsi14": round(rsi, 1),
            "rvol": round(rvol, 2),
            "orb_high": round(orh, 2),
            "orb_low": round(orl, 2),
            "pcr": pcr,
            "oi_bias": oi_bias,
            "reason": reason,
            "option_trade": option_trade,
        }

    def scan_all(self) -> List[Dict[str, Any]]:
        vix = self._fetch_india_vix()
        results: List[Dict[str, Any]] = []
        for idx, name in enumerate(("NIFTY", "BANKNIFTY")):
            if idx > 0 and not self.settings.demo_mode:
                time.sleep(3.2)
            try:
                results.append(self.scan_index(name, vix))
            except Exception as exc:
                logger.warning("Index scan failed for %s: %s", name, exc)
        return results
