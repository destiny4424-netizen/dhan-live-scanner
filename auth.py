"""Optional password for the dashboard (owner, 21 Dec 2026: the page on port 8000 was open to anyone).

Set DASHBOARD_PASSWORD in .env to turn it on; empty means no password (as before).
- Every page and API needs a sign-in, except /health from the droplet itself (127.0.0.1) and the app icons.
- Sign-in lasts 30 days in a cookie (HttpOnly, SameSite=Lax). The cookie is signed with DASHBOARD_SECRET, or a random
  key kept in the cache folder (mode 600), so a restart doesn't sign you out.
- After 8 wrong passwords from one address, that address waits 15 minutes.
"""
from __future__ import annotations

import hmac
import os
import secrets
import threading
import time
from datetime import timedelta
from pathlib import Path

from flask import jsonify, redirect, request, session

OPEN_PATHS = {"/login", "/manifest.json"}
MAX_TRIES, LOCK_SECONDS = 8, 15 * 60
_fails: dict = {}
_lock = threading.Lock()

LOGIN_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Dhan Scanner · sign in</title>
<style>body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#0b1120;
color:#e5e7eb;font:16px -apple-system,system-ui,sans-serif}form{width:min(320px,90vw);display:flex;flex-direction:column;gap:12px}
input,button{font-size:17px;padding:12px;border-radius:10px;border:1px solid #334155;background:#111827;color:#e5e7eb}
button{background:#0ea5e9;border:0;color:#fff;font-weight:600}.err{color:#f87171;min-height:1.2em}</style></head>
<body><form method="post" action="/login"><h2 style="margin:0">Dhan Scanner</h2>
<input type="password" name="password" placeholder="Password" autocomplete="current-password" autofocus required>
<button>Sign in</button><div class="err">{err}</div></form></body></html>"""


def _secret(cache_dir: Path) -> str:
    s = os.getenv("DASHBOARD_SECRET", "").strip()
    if s:
        return s
    p = Path(cache_dir) / ".dashboard_secret"
    try:
        return p.read_text().strip() or _new_secret(p)
    except OSError:
        return _new_secret(p)


def _new_secret(p: Path) -> str:
    s = secrets.token_hex(32)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(s)
        os.chmod(p, 0o600)
    except OSError:
        pass
    return s


def _password() -> str:
    return os.getenv("DASHBOARD_PASSWORD", "")


def _locked(ip: str) -> bool:
    with _lock:
        n, until = _fails.get(ip, (0, 0.0))
        return n >= MAX_TRIES and time.time() < until


def _failed(ip: str) -> None:
    with _lock:
        n, until = _fails.get(ip, (0, 0.0))
        if until and time.time() >= until:
            n = 0
        n += 1
        _fails[ip] = (n, time.time() + LOCK_SECONDS)


def setup(app, cache_dir: Path) -> None:
    app.secret_key = _secret(cache_dir)
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                      PERMANENT_SESSION_LIFETIME=timedelta(days=30))

    @app.before_request
    def _guard():
        if not _password():
            return None
        path = request.path
        if path in OPEN_PATHS or path.startswith("/static/"):
            return None
        if path == "/health" and request.remote_addr in ("127.0.0.1", "::1"):
            return None
        if session.get("ok"):
            return None
        if path.startswith("/api/") or path == "/health":
            return jsonify({"ok": False, "error": "Sign in first."}), 401
        return redirect("/login")

    @app.route("/login", methods=["GET", "POST"])
    def _login():
        if not _password():
            return redirect("/")
        err = ""
        if request.method == "POST":
            ip = request.remote_addr or "?"
            if _locked(ip):
                err = "Too many wrong passwords. Try again in 15 minutes."
            elif hmac.compare_digest(request.form.get("password", "").encode(), _password().encode()):
                with _lock:
                    _fails.pop(ip, None)
                session.clear()
                session["ok"] = True
                session.permanent = True
                return redirect("/")
            else:
                _failed(ip)
                err = "Wrong password."
        return LOGIN_PAGE.replace("{err}", err), (401 if err else 200)

    @app.route("/logout", methods=["POST", "GET"])
    def _logout():
        session.clear()
        return redirect("/login")
