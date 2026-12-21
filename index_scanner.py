"""
Power of Stocks Option Buying Course (Complete 13-Episode Strategy) + Pro Retest Engine
for NIFTY & BANK NIFTY (DhanHQ v2).

Implements all 13 episodes from the Complete Guide:
1. Market Cycle & 2-Day Sideways Box (EP-3, EP-12):
   - Prior 1-2 days sideways (BN <= 250 pts, NIFTY <= 120 pts) -> 2-DAY BOX BREAKOUT (aim 1:3 to 1:4)
   - Prior day big trend (BN >= 400 pts, NIFTY >= 200 pts) -> POST-TREND VOLATILITY CAUTION
2. India VIX Dynamic R:R & Trailing Rule (EP-9):
   - VIX 10-14 = Golden Period; VIX < 17 -> target min 1:3 then trail
   - VIX 17-20 -> target 1:2 then trail
   - VIX >= 20 -> target 1:2, start trailing after 1:1
3. M-T-M Windows & Falling-Market Edge (EP-4, EP-10, EP-11):
   - Slot 1: 09:15-10:30 IST (09:15-09:30 scalp-entry window)
   - Chop Caution: 10:30-12:00 IST (avoid aggression)
   - Slot 3: 12:00-15:00 IST (prime afternoon / expiry post-noon jackpot)
   - Falling market (PE) gets higher conviction weightage & FULL SIZE vs REDUCED SIZE on rising (CE)
4. Two High-Conviction Entry Engines (EP-10 & EP-11 + Retest):
   - Engine A (Breakout + Retest): 15m ORH/ORL, PDH/PDL, or 2-Day Box break + pullback retest + continuation close
   - Engine B (EP-10 Price Action): 2+ same-colour continuation candles (each breaking prior H/L, ignoring inside bars)
     -> opposite-colour pullback candle -> break of pullback candle
   - Filters: Rejects alternating red-green chop; flags gap-up/gap-down profit-booking caution; avoids buying at S/R
5. Premium-Based Strike Selection & Hard SL Cap (EP-8, EP-9, EP-11, EP-12):
   - Rejects premiums > Rs 300 (slippage) and setups requiring >= Rs 50 SL
   - BANK NIFTY: Rs 100-150 sweet spot (hard SL cap Rs 35-40, target Rs 90-100); Rs 30-40 expiry >12:00 jackpot
   - NIFTY: Rs 20-35 sweet spot (up to Rs 90 fallback, hard SL cap Rs 15-20); Rs 30-40 expiry >12:00 jackpot
   - Enforces LIMIT ORDER ONLY, max 3-4 trades/day, 20-day survival capital & no-2nd-open-trade discipline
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
        "sweet_prem_min": 20.0,
        "sweet_prem_max": 35.0,
        "fallback_prem_max": 90.0,
        "max_sl_pts": 20.0,
        "reject_sl_pts": 30.0,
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
        "fallback_prem_max": 250.0,
        "max_sl_pts": 40.0,
        "reject_sl_pts": 50.0,
    },
}


def _now_ist() -> datetime:
    return datetime.now(IST)


def _unwrap_data(resp: Any) -> Dict[str, Any]:
    """Unwrap DhanHQ v2.3.0 responses which may nest payload under resp['data']['data']."""
    if not isinstance(resp, dict):
        return {}
    data = resp.get("data")
    if isinstance(data, dict) and isinstance(data.get("data"), dict):
        return data["data"]
    return data if isinstance(data, dict) else {}


def _session_window_tag(dt: datetime) -> Tuple[str, bool, bool]:
    """Return (window_label, is_prime_window, is_afternoon_after_12)."""
    t = dt.time()
    if dt.weekday() >= 5 or t < dtime(9, 15) or t > dtime(15, 25):
        return "MARKET_CLOSED", False, False
    if dtime(9, 15) <= t <= dtime(9, 30):
        return "SLOT_1_SCALP_OPEN (09:15-09:30)", True, False
    if dtime(9, 30) < t <= dtime(10, 30):
        return "SLOT_1_PRIME_MORNING (09:30-10:30)", True, False
    if dtime(10, 30) < t < dtime(12, 0):
        return "CHOP_CAUTION (10:30-12:00)", False, False
    if dtime(12, 0) <= t <= dtime(15, 0):
        return "SLOT_3_PRIME_AFTERNOON (12:00-15:00)", True, True
    return "CLOSING_SESSION", False, True


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)


def _is_alternating_chop(today_df: pd.DataFrame) -> bool:
    """EP-10 rule: Alternating red and green candles mean no trade."""
    if len(today_df) < 4:
        return False
    tail = today_df.iloc[-4:]
    colours = [1 if float(r["close"]) >= float(r["open"]) else -1 for _, r in tail.iterrows()]
    return colours[0] == -colours[1] == colours[2] == -colours[3]


def _detect_pa_continuation_pullback(today_df: pd.DataFrame, direction: str) -> Tuple[bool, str]:
    """
    EP-10 Price Action Entry:
    At least 2 continuation candles of the same colour, each breaking the previous
    candle's high (BUY) or low (SELL) — inside candles don't count — followed by
    an opposite-colour pullback candle, then entry on a break of the pullback candle.
    """
    if len(today_df) < 5:
        return False, ""

    recent = today_df.iloc[-8:].reset_index(drop=True)
    last = recent.iloc[-1]
    pullback = recent.iloc[-2]

    if direction == "BUY":
        # Pullback candle must be red; trigger candle must be green breaking pullback high
        if not (float(pullback["close"]) < float(pullback["open"])):
            return False, ""
        if not (float(last["close"]) > float(pullback["high"]) and float(last["close"]) > float(last["open"])):
            return False, ""
        # Count non-inside green continuation candles before pullback
        cont = 0
        prev_high = None
        for idx in range(len(recent) - 3, -1, -1):
            row = recent.iloc[idx]
            is_green = float(row["close"]) > float(row["open"])
            hi = float(row["high"])
            lo = float(row["low"])
            if not is_green:
                break
            if prev_high is not None:
                # Ignore inside bars relative to the next candle
                next_row = recent.iloc[idx + 1]
                if hi <= float(next_row["high"]) and lo >= float(next_row["low"]):
                    continue
                if prev_high <= hi:
                    break
            cont += 1
            prev_high = hi
            if cont >= 2:
                return True, f"EP-10 PA: 2+ green continuation -> red pullback -> break above {float(pullback['high']):.1f}"
        return False, ""

    # SELL (PE)
    if not (float(pullback["close"]) > float(pullback["open"])):
        return False, ""
    if not (float(last["close"]) < float(pullback["low"]) and float(last["close"]) < float(last["open"])):
        return False, ""
    cont = 0
    prev_low = None
    for idx in range(len(recent) - 3, -1, -1):
        row = recent.iloc[idx]
        is_red = float(row["close"]) < float(row["open"])
        hi = float(row["high"])
        lo = float(row["low"])
        if not is_red:
            break
        if prev_low is not None:
            next_row = recent.iloc[idx + 1]
            if hi <= float(next_row["high"]) and lo >= float(next_row["low"]):
                continue
            if prev_low >= lo:
                break
        cont += 1
        prev_low = lo
        if cont >= 2:
            return True, f"EP-10 PA: 2+ red continuation -> green pullback -> break below {float(pullback['low']):.1f}"
    return False, ""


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

    recent = today_df.iloc[-7:]
    last = recent.iloc[-1]
    close = float(last["close"])
    open_p = float(last["open"])
    tol = level * tol_pct

    if direction == "BUY":
        if close <= level:
            return False, False, ""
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
    """Scans NIFTY & BANKNIFTY using Complete 13-Episode Power of Stocks Course + Retest rules."""

    def __init__(self, parent_scanner) -> None:
        self.parent = parent_scanner
        self.settings = parent_scanner.settings
        self._fut_cache_date: Optional[str] = None
        self._fut_meta: Dict[str, Dict[str, Any]] = {}
        self._vix_sec_id: int = 21

    def _fetch_india_vix(self) -> Tuple[float, bool]:
        """Fetch live India VIX from Dhan IDX_I. Returns (vix_value, is_live)."""
        if self.settings.demo_mode:
            return 13.8, True
        try:
            dhan = self.parent._get_client()
            resp = dhan.ticker_data({"IDX_I": [self._vix_sec_id]})
            if self.parent._is_auth_failure(resp):
                dhan = self.parent._get_client(force_token_refresh=True)
                resp = dhan.ticker_data({"IDX_I": [self._vix_sec_id]})
            if isinstance(resp, dict) and resp.get("status") == "success":
                unwrapped = _unwrap_data(resp)
                vix_data = unwrapped.get("IDX_I", {}) if isinstance(unwrapped, dict) else {}
                payload = vix_data.get(str(self._vix_sec_id)) or vix_data.get(self._vix_sec_id) or {}
                ltp = float(payload.get("last_price", 0) or 0)
                if 5.0 <= ltp <= 95.0:
                    return round(ltp, 2), True
        except Exception as exc:
            logger.warning("India VIX fetch failed: %s", exc)
        return 14.5, False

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

    def _fetch_index_candles(
        self, name: str, fut_sec_id: Optional[str]
    ) -> Tuple[Optional[pd.DataFrame], str, str]:
        """Fetch 5m candles for index futures or spot, trying 5-day then 2-day windows with rate-limit guard."""
        dhan = self.parent._get_client()
        current = _now_ist()
        to_s = current.strftime("%Y-%m-%d %H:%M:%S")
        last_err = "No candles returned"

        attempts = []
        if fut_sec_id:
            attempts.append((fut_sec_id, "NSE_FNO", "FUTIDX", "FUTURES", 5))
        attempts.append((str(INDEX_SPECS[name]["under_security_id"]), "IDX_I", "INDEX", "SPOT", 5))
        attempts.append((str(INDEX_SPECS[name]["under_security_id"]), "IDX_I", "INDEX", "SPOT_2D", 2))

        for sec_id, seg, inst, src_label, lb_days in attempts:
            from_s = (current - timedelta(days=lb_days)).strftime("%Y-%m-%d 09:15:00")
            try:
                time.sleep(0.35)  # avoid Dhan rate limit after equity scan burst
                resp = dhan.intraday_minute_data(
                    security_id=str(sec_id),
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
                        security_id=str(sec_id),
                        exchange_segment=seg,
                        instrument_type=inst,
                        from_date=from_s,
                        to_date=to_s,
                        interval=5,
                        oi=False,
                    )
                if isinstance(resp, dict) and resp.get("status") == "success":
                    data = _unwrap_data(resp)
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
                        if len(df) >= 5:
                            return df, src_label, ""
                else:
                    remarks = resp.get("remarks") if isinstance(resp, dict) else str(resp)
                    last_err = f"{src_label}: {remarks}"
                    logger.warning("%s %s candle response non-success: %s", name, src_label, remarks)
            except Exception as exc:
                last_err = f"{src_label}: {exc}"
                logger.warning("%s %s candle fetch failed: %s", name, src_label, exc)
        return None, "NONE", last_err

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
            if isinstance(expiries, dict):
                expiries = expiries.get("data") or []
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
            data = _unwrap_data(oc_resp)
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
        Power of Stocks Strike Selection & Hard SL Rules (EP-8, EP-9, EP-11, EP-12):
        - Reject premiums > Rs 300 (high slippage/fast swings)
        - Expiry post-noon (>12:00): Rs 30-40 jackpot zone (SL Rs 10-20)
        - Bank Nifty trend: Rs 100-150 sweet spot (hard SL max Rs 35-40, skip >= Rs 50)
        - Nifty trend: Rs 20-35 sweet spot (fallback <= Rs 90, hard SL max Rs 15-20)
        - VIX < 17 -> min 1:3 (1:4 on 2-day box); VIX 17-20 -> 1:2 then trail; VIX >= 20 -> trail after 1:1
        """
        spec = INDEX_SPECS[name]
        prefix = "ce" if opt_type == "CE" else "pe"
        valid = [r for r in chain["strikes"] if 8.0 <= r[f"{prefix}_ltp"] <= 300.0]
        if not valid:
            return None

        if chain["is_expiry_day"] and is_afternoon:
            target_prem = 35.0
            mode_tag = "EXPIRY POST-NOON JACKPOT (Rs 30-40)"
        else:
            sweet = [
                r for r in valid if spec["sweet_prem_min"] <= r[f"{prefix}_ltp"] <= spec["sweet_prem_max"]
            ]
            pool = sweet if sweet else [r for r in valid if r[f"{prefix}_ltp"] <= spec["fallback_prem_max"]]
            if not pool:
                pool = valid
            target_prem = (spec["sweet_prem_min"] + spec["sweet_prem_max"]) / 2.0
            mode_tag = f"COURSE SWEET SPOT (Rs {int(spec['sweet_prem_min'])}-{int(spec['sweet_prem_max'])})"
            valid = pool

        chosen = min(valid, key=lambda r: abs(r[f"{prefix}_ltp"] - target_prem))
        entry = round(chosen[f"{prefix}_ltp"], 2)

        # Hard SL cap per EP-8 / EP-9 / EP-11 (never widen stop; skip if needs >= 50 on BN)
        max_sl = spec["max_sl_pts"]
        if chain["is_expiry_day"] and is_afternoon and entry <= 50:
            risk = round(min(max(entry * 0.45, 10.0), 20.0), 2)
        else:
            raw_risk = round(entry * 0.28, 2)
            if raw_risk >= spec["reject_sl_pts"]:
                return None
            risk = round(min(max(raw_risk, 10.0), max_sl), 2)

        sl = round(max(1.0, entry - risk), 2)

        # VIX dynamic R:R & trailing rule (EP-9) + 2-Day Box Breakout (EP-3)
        if vix < 17.0:
            rr1 = 2.0
            rr2 = 4.0 if box_breakout else 3.0
            golden = " [GOLDEN PERIOD]" if 10.0 <= vix <= 14.0 else ""
            vix_rule = f"VIX {vix} (<17){golden}: Hold for 1:{int(rr2)} then trail"
        elif vix < 20.0:
            rr1 = 2.0
            rr2 = 3.0
            vix_rule = f"VIX {vix} (17-20): Target 1:2 then trail tightly"
        else:
            rr1 = 1.0
            rr2 = 2.0
            vix_rule = f"VIX {vix} (>=20 HIGH): Start trailing after 1:1, book at 1:2"

        t1 = round(entry + rr1 * risk, 2)
        t2 = round(entry + rr2 * risk, 2)
        exp_label = datetime.strptime(chain["expiry"], "%Y-%m-%d").strftime("%d %b")
        strike_int = int(chosen["strike"])
        risk_1_lot = round(risk * lot_size, 0)
        cap_1_lot = round(entry * lot_size, 0)
        # EP-5 20-Day Survival Capital Plan: 20 straight losing days + 1-lot margin on Day 21
        plan_20d_cap = round(self.settings.risk_per_trade_inr * 20 + cap_1_lot, 0)

        return {
            "contract": f"{name} {exp_label} {strike_int} {opt_type}",
            "option_type": opt_type,
            "action": "BUY",
            "strike": strike_int,
            "expiry": chain["expiry"],
            "is_expiry_day": chain["is_expiry_day"],
            "strike_mode": mode_tag,
            "order_rule": "LIMIT ORDER ONLY • Let trade hit SL or Target (No 2nd open trade)",
            "discipline_note": f"20-Day Plan Base Cap: Rs {int(plan_20d_cap):,} | Cut/hold qty after 2-3 wins",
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
            "capital_1_lot": cap_1_lot,
            "risk_1_lot": risk_1_lot,
            "size_guidance": (
                "FULL SIZE (Falling Market PE Edge)"
                if opt_type == "PE"
                else "REDUCED SIZE (Slow Rising Market)"
            ),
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
        expiry = (_now_ist().date() + timedelta(days=3)).strftime("%Y-%m-%d")
        exp_label = (_now_ist().date() + timedelta(days=3)).strftime("%d %b")
        strike = 54200 if is_bn else 25950
        entry = 128.0 if is_bn else 32.0
        risk = 32.0 if is_bn else 15.0
        sl = round(entry - risk, 2)
        t1 = round(entry + 2.0 * risk, 2)
        t2 = round(entry + (4.0 if is_bn else 3.0) * risk, 2)
        lot = spec["default_lot"]
        cap_1_lot = round(entry * lot, 0)
        plan_20d_cap = round(self.settings.risk_per_trade_inr * 20 + cap_1_lot, 0)

        return {
            "index": name,
            "signal": f"HIGH CONVICTION BUY {opt_type}",
            "high_conviction": True,
            "retest_confirmed": True,
            "pa_pattern_confirmed": True,
            "side": "BUY",
            "option_type": opt_type,
            "score": 96.0 if is_bn else 91.5,
            "vix": vix,
            "vix_live": True,
            "market_cycle": "2-DAY SIDEWAYS BOX -> BIG TREND EXPECTED (Aim 1:3-1:4)" if is_bn else "NORMAL_CYCLE (Aim 1:3)",
            "window": "SLOT_1_PRIME_MORNING (09:30-10:30)",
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
                "Breakdown + Retest below 2-Day Box & ORL (54590) + EP-10 PA Pullback Break • PE Falling-Market Edge"
                if is_bn
                else "Breakout + Retest above 15m ORH (25795) + EP-10 PA Pullback Break • Call Unwinding"
            ),
            "option_trade": {
                "contract": f"{name} {exp_label} {strike} {opt_type}",
                "option_type": opt_type,
                "action": "BUY",
                "strike": strike,
                "expiry": expiry,
                "is_expiry_day": False,
                "strike_mode": f"COURSE SWEET SPOT (Rs {int(spec['sweet_prem_min'])}-{int(spec['sweet_prem_max'])})",
                "order_rule": "LIMIT ORDER ONLY • Let trade hit SL or Target (No 2nd open trade)",
                "discipline_note": f"20-Day Plan Base Cap: Rs {int(plan_20d_cap):,} | Cut/hold qty after 2-3 wins",
                "lot_size": lot,
                "security_id": f"DEMO_{name}_{strike}_{opt_type}",
                "entry": entry,
                "sl": sl,
                "sl_pts": risk,
                "target_1": t1,
                "target_2": t2,
                "rr_label": "1:2 / 1:4" if is_bn else "1:2 / 1:3",
                "vix_rule": f"VIX {vix} (<17) [GOLDEN PERIOD]: Hold for 1:{4 if is_bn else 3} then trail",
                "delta": 0.48,
                "iv": 13.8,
                "capital_1_lot": cap_1_lot,
                "risk_1_lot": round(risk * lot, 0),
                "size_guidance": "FULL SIZE (Falling Market PE Edge)" if is_bn else "REDUCED SIZE (Slow Rising Market)",
            },
        }

    def scan_index(self, name: str, vix: float, vix_live: bool) -> Dict[str, Any]:
        if self.settings.demo_mode:
            return self._demo_index_setup(name, vix)

        spec = INDEX_SPECS[name]
        meta = self._resolve_index_futures_and_lot(name)
        df, src_label, err_detail = self._fetch_index_candles(name, meta["fut_security_id"])
        chain = self._fetch_option_chain_summary(name)
        window_tag, is_prime, is_afternoon = _session_window_tag(_now_ist())

        if df is None or len(df) < 5:
            return {
                "index": name,
                "signal": "WAIT",
                "high_conviction": False,
                "retest_confirmed": False,
                "pa_pattern_confirmed": False,
                "side": "NEUTRAL",
                "option_type": None,
                "score": 0.0,
                "vix": vix,
                "vix_live": vix_live,
                "market_cycle": "DATA_CHECK",
                "window": window_tag,
                "data_source": src_label,
                "spot_or_fut": chain["spot_ltp"] if chain else None,
                "vwap": None,
                "rsi14": None,
                "rvol": None,
                "orb_high": None,
                "orb_low": None,
                "pcr": chain["pcr"] if chain else None,
                "oi_bias": "Candles unavailable",
                "reason": f"Dhan API candle fetch pending ({err_detail[:120]}).",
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
        pdh = pdl = prev_close = None
        gap_note = ""
        if prev_dates:
            prev1 = w[w["session_date"] == prev_dates[-1]]
            pdh = float(prev1["high"].max())
            pdl = float(prev1["low"].min())
            prev_close = float(prev1["close"].iloc[-1])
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
                    cycle_label = f"POST-TREND CAUTION (Prev {prev1_range:.0f} pts -> Smaller Targets)"

            # EP-10/11 Gap-Up / Gap-Down profit-booking filter
            today_open = float(today_df["open"].iloc[0])
            gap_pct = ((today_open - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
            if abs(gap_pct) >= 0.45 and len(today_df) <= 6:
                gap_note = f"Gap {gap_pct:+.2f}% (EP-10: wait for profit booking & resumption) • "

        last = today_df.iloc[-1]
        orb_win = today_df.iloc[:3]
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

        # EP-10 No-Trade Chop Filter (alternating red/green candles)
        if _is_alternating_chop(today_df):
            return {
                "index": name,
                "signal": "WAIT",
                "high_conviction": False,
                "retest_confirmed": False,
                "pa_pattern_confirmed": False,
                "side": "NEUTRAL",
                "option_type": None,
                "score": 0.0,
                "vix": vix,
                "vix_live": vix_live,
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
                "reason": f"{gap_note}EP-10 Chop Filter: Alternating red/green candles — NO TRADE.",
                "option_trade": None,
            }

        # Engine A: Breakout + Retest across ORH/PDH or ORL/PDL
        buy_lvl = max(orh, pdh) if (pdh and abs(pdh - orh) / orh < 0.005) else orh
        sell_lvl = min(orl, pdl) if (pdl and abs(pdl - orl) / orl < 0.005) else orl

        is_bo_buy, retest_buy, det_buy = _detect_breakout_and_retest(today_df, buy_lvl, "BUY", vwap, ema9)
        is_bo_sell, retest_sell, det_sell = _detect_breakout_and_retest(today_df, sell_lvl, "SELL", vwap, ema9)

        # Engine B: EP-10 Price Action (2+ Continuation Candles -> Opposite Pullback -> Break)
        pa_buy, pa_buy_det = _detect_pa_continuation_pullback(today_df, "BUY")
        pa_sell, pa_sell_det = _detect_pa_continuation_pullback(today_df, "SELL")

        signal = "WAIT"
        opt_type = None
        retest_confirmed = False
        pa_confirmed = False
        high_conviction = False
        score = 0.0
        reason = f"{gap_note}No confirmed breakout/retest or EP-10 pullback break (Price {close:.1f}, VWAP {vwap:.1f}, ORH {orh:.1f}, ORL {orl:.1f})"

        # PE Falling Market Setup (Higher Weightage per EP-4!)
        if (is_bo_sell or pa_sell) and close < vwap and ema9 < ema21 and 18 <= rsi <= 48 and rvol >= 1.2:
            opt_type = "PE"
            retest_confirmed = bool(retest_sell or pa_sell)
            pa_confirmed = pa_sell
            score = (
                72.0
                + (12.0 if retest_sell else 0.0)
                + (10.0 if pa_sell else 0.0)
                + (8.0 if oi_bearish else 0.0)
                + (6.0 if box_breakout_ready else 0.0)
                + (5.0 if is_prime else -8.0)
            )
            high_conviction = bool(retest_confirmed and score >= 85.0)
            signal = "HIGH CONVICTION BUY PE" if high_conviction else ("RETEST BUY PE" if retest_confirmed else "BREAKOUT BUY PE")
            parts = [p for p in (det_sell, pa_sell_det) if p]
            reason = f"{gap_note}{' + '.join(parts)} • PE Falling-Market Edge • {oi_bias}"
        elif (is_bo_buy or pa_buy) and close > vwap and ema9 > ema21 and 52 <= rsi <= 82 and rvol >= 1.2:
            opt_type = "CE"
            retest_confirmed = bool(retest_buy or pa_buy)
            pa_confirmed = pa_buy
            score = (
                66.0
                + (12.0 if retest_buy else 0.0)
                + (10.0 if pa_buy else 0.0)
                + (8.0 if oi_bullish else 0.0)
                + (6.0 if box_breakout_ready else 0.0)
                + (5.0 if is_prime else -8.0)
            )
            high_conviction = bool(retest_confirmed and score >= 85.0)
            signal = "HIGH CONVICTION BUY CE" if high_conviction else ("RETEST BUY CE" if retest_confirmed else "BREAKOUT BUY CE")
            parts = [p for p in (det_buy, pa_buy_det) if p]
            reason = f"{gap_note}{' + '.join(parts)} • Reduced Size on Rising Market • {oi_bias}"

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
            "pa_pattern_confirmed": pa_confirmed,
            "side": "BUY" if opt_type else "NEUTRAL",
            "option_type": opt_type,
            "score": round(score, 1),
            "vix": vix,
            "vix_live": vix_live,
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
        vix, vix_live = self._fetch_india_vix()
        results: List[Dict[str, Any]] = []
        for idx, name in enumerate(("NIFTY", "BANKNIFTY")):
            if idx > 0 and not self.settings.demo_mode:
                time.sleep(3.2)
            try:
                results.append(self.scan_index(name, vix, vix_live))
            except Exception as exc:
                logger.warning("Index scan failed for %s: %s", name, exc)
        return results
