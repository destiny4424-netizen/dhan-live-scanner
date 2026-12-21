"""Configuration loader for DhanHQ v2 Live Intraday Scanner."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

load_dotenv()

DEFAULT_WATCHLIST = [
    "RELIANCE",
    "TCS",
    "HDFCBANK",
    "ICICIBANK",
    "INFY",
    "SBIN",
    "BHARTIARTL",
    "LT",
    "AXISBANK",
    "KOTAKBANK",
    "ITC",
    "HINDUNILVR",
    "TATAMOTORS",
    "TATASTEEL",
    "BAJFINANCE",
    "MARUTI",
    "M&M",
    "SUNPHARMA",
    "TITAN",
    "NTPC",
]


def _as_bool(value: str, default: bool = False) -> bool:
    if not value:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    dhan_client_id: str = field(default_factory=lambda: os.getenv("DHAN_CLIENT_ID", "").strip())
    dhan_access_token: str = field(default_factory=lambda: os.getenv("DHAN_ACCESS_TOKEN", "").strip())
    dhan_pin: str = field(default_factory=lambda: os.getenv("DHAN_PIN", "").strip())
    dhan_totp_secret: str = field(default_factory=lambda: os.getenv("DHAN_TOTP_SECRET", "").strip())
    # Where the Dhan token comes from. "auto" (default): borrow the token of the Handral Trading Desk / Meridian
    # scanner on this droplet when its settings file is there, and never make or renew one here (a new token made
    # here cancels theirs: Dhan keeps one token per account). "own": this app's PIN+TOTP / RenewToken flow.
    # "shared": only ever the shared token.
    dhan_token_source: str = field(default_factory=lambda: os.getenv("DHAN_TOKEN_SOURCE", "auto").strip().lower())
    dhan_shared_settings: str = field(default_factory=lambda: os.getenv(
        "DHAN_SHARED_SETTINGS",
        os.pathsep.join(["/var/lib/orderblock-scanner/settings.json", "/root/.orderblock-scanner/settings.json"])))
    token_refresh_buffer_minutes: int = field(
        default_factory=lambda: max(15, int(os.getenv("TOKEN_REFRESH_BUFFER_MINUTES", "360")))
    )
    demo_mode: bool = field(default_factory=lambda: _as_bool(os.getenv("DEMO_MODE", "false")))
    scan_interval_minutes: int = field(default_factory=lambda: max(1, int(os.getenv("SCAN_INTERVAL_MINUTES", "10"))))
    candle_interval: int = field(default_factory=lambda: int(os.getenv("CANDLE_INTERVAL", "5")))
    lookback_days: int = field(default_factory=lambda: max(2, int(os.getenv("LOOKBACK_DAYS", "5"))))
    orb_minutes: int = field(default_factory=lambda: max(5, int(os.getenv("ORB_MINUTES", "15"))))
    min_rvol: float = field(default_factory=lambda: float(os.getenv("MIN_RVOL", "1.2")))
    risk_per_trade_inr: float = field(default_factory=lambda: float(os.getenv("RISK_PER_TRADE_INR", "1000")))
    sl_atr_multiplier: float = field(default_factory=lambda: float(os.getenv("SL_ATR_MULTIPLIER", "1.5")))
    enable_stock_options: bool = field(default_factory=lambda: _as_bool(os.getenv("ENABLE_STOCK_OPTIONS", "true"), True))
    option_sl_pct: float = field(default_factory=lambda: float(os.getenv("OPTION_SL_PCT", "25")))
    option_t1_pct: float = field(default_factory=lambda: float(os.getenv("OPTION_T1_PCT", "35")))
    option_t2_pct: float = field(default_factory=lambda: float(os.getenv("OPTION_T2_PCT", "65")))
    max_trades_per_day: int = field(default_factory=lambda: max(1, int(os.getenv("MAX_TRADES_PER_DAY", "4"))))
    ignore_market_hours: bool = field(default_factory=lambda: _as_bool(os.getenv("IGNORE_MARKET_HOURS", "false")))
    watchlist: List[str] = field(default_factory=list)
    telegram_bot_token: str = field(default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", "").strip())
    telegram_chat_id: str = field(default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", "").strip())
    ntfy_topic: str = field(default_factory=lambda: os.getenv("NTFY_TOPIC", "").strip())
    alert_cooldown_minutes: int = field(default_factory=lambda: max(1, int(os.getenv("ALERT_COOLDOWN_MINUTES", "30"))))
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "8000")))
    cache_dir: Path = field(default_factory=lambda: Path(os.getenv("CACHE_DIR", ".dhan_cache")))
    log_dir: Path = field(default_factory=lambda: Path(os.getenv("LOG_DIR", "logs")))

    def __post_init__(self) -> None:
        raw_list = os.getenv("WATCHLIST", "")
        if raw_list.strip():
            self.watchlist = [s.strip().upper() for s in raw_list.split(",") if s.strip()]
        else:
            self.watchlist = list(DEFAULT_WATCHLIST)
        if self.candle_interval not in {1, 5, 15, 25, 60}:
            self.candle_interval = 5
