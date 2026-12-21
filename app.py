#!/usr/bin/env python3
"""
Flask iPhone PWA Web Dashboard + Background 10-Minute Scheduler for DhanHQ v2 Live Scanner.

Run on DigitalOcean Droplet (single worker so the scheduler runs once):
    gunicorn --workers 1 --threads 4 --bind 0.0.0.0:8000 app:app
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import timedelta
from typing import Any, Dict

from flask import Flask, jsonify, render_template, Response

import auth
from config import Settings
from scanner import DhanIntradayScanner, is_nse_market_open, now_ist

logger = logging.getLogger("dhan_web")

settings = Settings()
scanner = DhanIntradayScanner(settings)
app = Flask(__name__, static_folder="static", template_folder="templates")
auth.setup(app, settings.cache_dir)                      # DASHBOARD_PASSWORD in .env: sign-in needed

_state_lock = threading.Lock()
_scan_running = False
_latest_state: Dict[str, Any] = {
    "timestamp": None,
    "next_scan_at": None,
    "mode": "DEMO" if settings.demo_mode else "LIVE",
    "market_open": is_nse_market_open(),
    "status": "STARTING",
    "scan_interval_minutes": settings.scan_interval_minutes,
    "candle_interval": settings.candle_interval,
    "orb_minutes": settings.orb_minutes,
    "risk_per_trade_inr": settings.risk_per_trade_inr,
    "token_status": scanner.token_manager.status(),
    "high_conviction_alerts": [],
    "daily_trades_alerted": 0,
    "max_trades_per_day": settings.max_trades_per_day,
    "index_setups": [],
    "signals": [],
    "option_trades": [],
    "all_rows": [],
    "alerts_sent": 0,
    "error": None,
}


def execute_scan(force: bool = False) -> Dict[str, Any]:
    global _scan_running
    with _state_lock:
        if _scan_running:
            return dict(_latest_state)
        _scan_running = True

    try:
        result = scanner.run_scan(force=force)
        next_run = now_ist() + timedelta(minutes=settings.scan_interval_minutes)
        with _state_lock:
            _latest_state.update(result)
            _latest_state["next_scan_at"] = next_run.strftime("%Y-%m-%d %H:%M:%S IST")
            _latest_state["scan_interval_minutes"] = settings.scan_interval_minutes
            _latest_state["candle_interval"] = settings.candle_interval
            _latest_state["orb_minutes"] = settings.orb_minutes
            _latest_state["risk_per_trade_inr"] = settings.risk_per_trade_inr
            return dict(_latest_state)
    finally:
        with _state_lock:
            _scan_running = False


def _scheduler_loop() -> None:
    interval_sec = settings.scan_interval_minutes * 60
    logger.info("Background scheduler active: scanning every %d minutes (with token auto-renew).", settings.scan_interval_minutes)
    while True:
        execute_scan(force=False)
        time.sleep(interval_sec)


def start_background_scheduler() -> None:
    thread = threading.Thread(target=_scheduler_loop, name="dhan-10m-scheduler", daemon=True)
    thread.start()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/manifest.json")
def manifest():
    payload = {
        "name": "Dhan Live Intraday Scanner",
        "short_name": "Dhan Scanner",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0b1120",
        "theme_color": "#0b1120",
        "orientation": "portrait",
        "icons": [
            {"src": "/static/icon-180.png", "sizes": "180x180", "type": "image/png"},
            {"src": "/static/icon-512.png", "sizes": "512x512", "type": "image/png"},
        ],
    }
    return jsonify(payload)


@app.route("/api/state")
def api_state():
    with _state_lock:
        payload = dict(_latest_state)
        payload["scanning"] = _scan_running
        payload["server_time_ist"] = now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
        payload["market_open"] = is_nse_market_open()
        payload["token_status"] = scanner.token_manager.status()
    return jsonify(payload)


@app.route("/api/scan", methods=["POST"])
def api_trigger_scan():
    payload = execute_scan(force=True)
    payload["scanning"] = False
    payload["server_time_ist"] = now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
    return jsonify(payload)


@app.route("/api/renew-token", methods=["POST"])
def api_renew_token():
    try:
        scanner.token_manager.get_valid_token(force_refresh=True)
        return jsonify({"ok": True, "token_status": scanner.token_manager.status()})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc), "token_status": scanner.token_manager.status()}), 400


@app.route("/health")
def health():
    return jsonify({"ok": True, "time_ist": now_ist().isoformat(), "token": scanner.token_manager.status()})


start_background_scheduler()

if __name__ == "__main__":
    app.run(host=settings.host, port=settings.port, debug=False, use_reloader=False)
