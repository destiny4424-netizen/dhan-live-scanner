"""
Automatic DhanHQ v2 Access Token Manager.

Supports two official auto-renewal flows:
1. PIN + TOTP headless generation (recommended):
   POST https://auth.dhan.co/app/generateAccessToken
   Automatically generates a fresh 24-hour JWT token using DHAN_CLIENT_ID,
   DHAN_PIN, and DHAN_TOTP_SECRET (Base32). Recovers even if the previous
   token expired or the server rebooted.
2. Active token rolling renewal:
   GET https://api.dhan.co/v2/RenewToken
   Extends an active Dhan Web token by another 24 hours before expiry.

Shared token (default when available): on the droplet that also runs the Handral Trading Desk and the Meridian
scanner, the token they keep (Meridian's settings.json) is borrowed and this app never makes or renews one.
Dhan keeps one token per account, so a token made here cancels theirs (21 Dec 2026: the desk's token was
rejected with 808 after this app generated its own). DHAN_TOKEN_SOURCE=own restores the flows below.

Persists the active token and expiry metadata to `.dhan_cache/token_state.json`
(with restrictive 0600 file permissions on Linux).
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from config import Settings

IST = timezone(timedelta(hours=5, minutes=30))
GENERATE_TOKEN_URL = "https://auth.dhan.co/app/generateAccessToken"
RENEW_TOKEN_URL = "https://api.dhan.co/v2/RenewToken"

logger = logging.getLogger("dhan_token")


def _now_ist() -> datetime:
    return datetime.now(IST)


def decode_jwt_expiry(token: str) -> Optional[datetime]:
    """Extract the `exp` claim from a JWT access token without external deps."""
    try:
        parts = token.split(".")
        if len(parts) < 2:
            return None
        payload_b64 = parts[1]
        padding = "=" * (-len(payload_b64) % 4)
        raw = base64.urlsafe_b64decode(payload_b64 + padding)
        data = json.loads(raw.decode("utf-8"))
        exp = data.get("exp")
        if exp is None:
            return None
        return datetime.fromtimestamp(float(exp), tz=timezone.utc).astimezone(IST)
    except Exception:
        return None


def parse_expiry_time(expiry_str: Optional[str], token: str) -> datetime:
    """Parse Dhan expiryTime string or fall back to JWT exp / +24h."""
    jwt_exp = decode_jwt_expiry(token)
    if jwt_exp is not None:
        return jwt_exp
    if expiry_str:
        for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(expiry_str.strip(), fmt).replace(tzinfo=IST)
            except ValueError:
                continue
    return _now_ist() + timedelta(hours=24)


class DhanTokenManager:
    """Thread-safe Dhan access token lifecycle and auto-renewal manager."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.cache_dir.mkdir(parents=True, exist_ok=True)
        self.state_path: Path = self.settings.cache_dir / "token_state.json"
        self._lock = threading.Lock()
        self._token: str = ""
        self._expires_at: Optional[datetime] = None
        self._renewed_at: Optional[datetime] = None
        self._method: str = "NONE"
        self._last_error: Optional[str] = None
        self._load_initial_state()

    def _shared_paths(self) -> List[Path]:
        return [Path(p) for p in (self.settings.dhan_shared_settings or "").split(os.pathsep) if p.strip()]

    def shared_keys(self) -> Optional[Tuple[str, str, str]]:
        """(client id, token, file) from the Trading Desk / Meridian, or None when this app manages its own token.
        In "auto", the shared file being there is enough: even if it can't be read right now, nothing is generated
        here (that would cancel the desk's token)."""
        mode = self.settings.dhan_token_source
        if mode == "own":
            return None
        found = None
        for p in self._shared_paths():
            if not p.exists():
                continue
            found = found or str(p)
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(d, dict) and d.get("access_token"):
                return str(d.get("client_id") or "").strip(), str(d["access_token"]).strip(), str(p)
        if found or mode == "shared":
            return "", "", found or ""
        return None

    @property
    def shared(self) -> bool:
        return self.shared_keys() is not None

    @property
    def has_totp_credentials(self) -> bool:
        return bool(
            self.settings.dhan_client_id
            and self.settings.dhan_pin
            and self.settings.dhan_totp_secret
        )

    def _load_initial_state(self) -> None:
        # 1. Load persisted token_state.json if available
        if self.state_path.exists():
            try:
                saved = json.loads(self.state_path.read_text(encoding="utf-8"))
                tok = str(saved.get("access_token", "")).strip()
                exp_iso = saved.get("expires_at")
                ren_iso = saved.get("renewed_at")
                if tok:
                    self._token = tok
                    self._expires_at = (
                        datetime.fromisoformat(exp_iso) if exp_iso else parse_expiry_time(None, tok)
                    )
                    self._renewed_at = datetime.fromisoformat(ren_iso) if ren_iso else None
                    self._method = str(saved.get("method", "CACHED"))
            except Exception as exc:
                logger.warning("Could not read cached token state: %s", exc)

        # 2. If env provides a newer/explicit token and we have none (or cached is expired), seed from env
        env_tok = self.settings.dhan_access_token
        if env_tok:
            env_exp = parse_expiry_time(None, env_tok)
            if not self._token or (self._expires_at and env_exp > self._expires_at):
                self._token = env_tok
                self._expires_at = env_exp
                self._method = "ENV_SEED"

    def _save_state(self) -> None:
        payload = {
            "access_token": self._token,
            "expires_at": self._expires_at.isoformat() if self._expires_at else None,
            "renewed_at": self._renewed_at.isoformat() if self._renewed_at else None,
            "method": self._method,
        }
        self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            os.chmod(self.state_path, 0o600)
        except OSError:
            pass

    def _needs_refresh(self) -> bool:
        if not self._token:
            return True
        if self._expires_at is None:
            return True
        buffer_delta = timedelta(minutes=self.settings.token_refresh_buffer_minutes)
        return (_now_ist() + buffer_delta) >= self._expires_at

    def _generate_via_totp(self) -> str:
        try:
            import pyotp
        except ImportError as exc:
            raise RuntimeError("pyotp is required for TOTP auto-renewal. Run: pip install pyotp") from exc

        totp_code = pyotp.TOTP(self.settings.dhan_totp_secret.replace(" ", "")).now()
        resp = requests.post(
            GENERATE_TOKEN_URL,
            params={
                "dhanClientId": self.settings.dhan_client_id,
                "pin": self.settings.dhan_pin,
                "totp": totp_code,
            },
            headers={"Accept": "application/json"},
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        new_tok = data.get("accessToken") or data.get("token")
        if not new_tok:
            raise RuntimeError(f"Dhan generateAccessToken returned no token: {data}")
        self._token = str(new_tok).strip()
        self._expires_at = parse_expiry_time(data.get("expiryTime"), self._token)
        self._renewed_at = _now_ist()
        self._method = "TOTP_AUTO"
        self._last_error = None
        self._save_state()
        logger.info("Generated fresh Dhan token via PIN+TOTP (expires %s).", self._expires_at.strftime("%Y-%m-%d %H:%M IST"))
        return self._token

    def _renew_active_token(self) -> str:
        if not self._token:
            raise RuntimeError("No active Dhan access token available to renew via /v2/RenewToken.")
        resp = requests.get(
            RENEW_TOKEN_URL,
            headers={
                "access-token": self._token,
                "dhanClientId": self.settings.dhan_client_id,
                "Accept": "application/json",
            },
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        new_tok = (
            data.get("accessToken")
            or data.get("token")
            or (data.get("data") or {}).get("accessToken")
            or (data.get("data") or {}).get("token")
        )
        if not new_tok:
            raise RuntimeError(f"Dhan RenewToken returned no token: {data}")
        self._token = str(new_tok).strip()
        self._expires_at = parse_expiry_time(data.get("expiryTime"), self._token)
        self._renewed_at = _now_ist()
        self._method = "RENEW_TOKEN_API"
        self._last_error = None
        self._save_state()
        logger.info("Renewed active Dhan token via /v2/RenewToken (expires %s).", self._expires_at.strftime("%Y-%m-%d %H:%M IST"))
        return self._token

    def get_valid_token(self, force_refresh: bool = False) -> str:
        """Return a valid Dhan access token, auto-renewing if needed."""
        with self._lock:
            sk = self.shared_keys()
            if sk is not None:                         # borrowed: never generated or renewed here
                cid, tok, where = sk
                if not tok:
                    self._last_error = ("Waiting for the Trading Desk's Dhan token"
                                        + (f" ({where} has none yet)" if where else "") + ".")
                    raise RuntimeError(self._last_error)
                if cid:
                    self.settings.dhan_client_id = cid
                if tok != self._token:
                    self._token, self._renewed_at = tok, _now_ist()
                    self._expires_at = parse_expiry_time(None, tok)
                self._method = "SHARED"
                self._last_error = ("Dhan rejected the shared token; the Trading Desk logs in again by itself "
                                    "(nothing is generated here)." if force_refresh else None)
                return self._token
            if not self.settings.dhan_client_id:
                raise RuntimeError("Missing DHAN_CLIENT_ID in .env")

            if not force_refresh and not self._needs_refresh():
                return self._token

            # Preferred path: PIN + TOTP (works even if old token expired)
            if self.has_totp_credentials:
                try:
                    return self._generate_via_totp()
                except Exception as exc:
                    self._last_error = f"TOTP renewal failed: {exc}"
                    logger.warning("%s", self._last_error)
                    # Fallback to active token renewal if we still have a non-expired token
                    if self._token and (self._expires_at is None or _now_ist() < self._expires_at):
                        try:
                            return self._renew_active_token()
                        except Exception as renew_exc:
                            self._last_error = f"TOTP & RenewToken both failed: {exc} | {renew_exc}"
                            raise RuntimeError(self._last_error) from renew_exc
                    raise RuntimeError(self._last_error) from exc

            # Fallback path: rolling /v2/RenewToken on an active token
            if self._token:
                try:
                    return self._renew_active_token()
                except Exception as exc:
                    self._last_error = f"RenewToken failed: {exc}"
                    logger.warning("%s", self._last_error)
                    # If the existing token is not yet expired, still allow using it until next attempt
                    if self._expires_at and _now_ist() < self._expires_at and not force_refresh:
                        return self._token
                    raise RuntimeError(self._last_error) from exc

            raise RuntimeError(
                "No Dhan credentials found. Set DHAN_PIN + DHAN_TOTP_SECRET (recommended) "
                "or DHAN_ACCESS_TOKEN in .env."
            )

    def status(self) -> Dict[str, Any]:
        with self._lock:
            now = _now_ist()
            remaining_min = (
                int((self._expires_at - now).total_seconds() // 60)
                if self._expires_at
                else None
            )
            return {
                "auto_renew_mode": "SHARED (Trading Desk / Meridian)" if self._method == "SHARED" else "PIN+TOTP" if self.has_totp_credentials else ("RENEW_TOKEN" if self._token else "UNCONFIGURED"),
                "last_method": self._method,
                "expires_at": self._expires_at.strftime("%Y-%m-%d %H:%M IST") if self._expires_at else None,
                "renewed_at": self._renewed_at.strftime("%Y-%m-%d %H:%M IST") if self._renewed_at else None,
                "remaining_minutes": remaining_min,
                "last_error": self._last_error,
            }
