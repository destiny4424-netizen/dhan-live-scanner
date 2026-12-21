# DhanHQ v2 Live 10-Minute Intraday Scanner

Deployable intraday equity scanner for NSE using your **DhanHQ v2 API credentials** with **automatic 24/7 token renewal**, built for a **DigitalOcean Droplet** with your whitelisted static IP.

## Dhan token on the shared droplet (important)
Dhan keeps **one access token per account**: making a new one (PIN+TOTP, or on web.dhan.co) cancels the old one.
On the droplet that also runs the Handral Trading Desk and the Meridian scanner, this app therefore **borrows their
token** (`/var/lib/orderblock-scanner/settings.json`, re-read whenever it changes) and never generates or renews one.
The Trading Desk keeps it alive (renewal, and automatic login with PIN + TOTP when Dhan rejects it).
On 21 Dec 2026 a token generated here cancelled the desk's ("808 Authentication Failed").

- `DHAN_TOKEN_SOURCE=auto` (default): borrow the shared token when that file exists; otherwise use the flows below.
- `DHAN_TOKEN_SOURCE=own`: always this app's own PIN+TOTP / RenewToken flow (only on a machine with no other Dhan app).
- `DHAN_SHARED_SETTINGS`: other file(s) to borrow from, separated by `:`.

## Password for the dashboard
The dashboard on port 8000 is open to anyone unless you set a password. Add to `.env`, then restart:
```
DASHBOARD_PASSWORD=choose-a-long-password
```
```
systemctl restart dhan-scanner
```
- Every page and button then needs a sign-in (lasts 30 days on that phone; `/logout` signs out).
- `curl 127.0.0.1:8000/health` on the droplet still works without it.
- 8 wrong passwords from one address lock it out for 15 minutes.
- Leave it empty for no password (as before).

## Key Features
- **Automatic Dhan Token Renewal**:
  - **Recommended (PIN + TOTP):** Set `DHAN_CLIENT_ID`, `DHAN_PIN`, and `DHAN_TOTP_SECRET` in `.env`. Automatically calls `POST https://auth.dhan.co/app/generateAccessToken` using `pyotp` whenever the token is within 6 hours of expiry (or on auth failure / server reboot).
  - **Fallback (Rolling Renewal):** If you only set an active `DHAN_ACCESS_TOKEN`, the scanner proactively calls `GET https://api.dhan.co/v2/RenewToken` before expiry (including nights/weekends) and persists the rotated token in `.dhan_cache/token_state.json` (`0600`).
- **Scans every 10 minutes** during NSE market hours (Mon–Fri, `09:15–15:25 IST`).
- **Actionable Trade Setups**: 15-min ORB + session VWAP + EMA 9/21 + RSI 14 + Relative Volume, with ATR-based **Entry, Stop Loss, Target 1 (1.5R), Target 2 (2.5R), and Suggested Qty**.
- **Live Web Dashboard** on port `8000` (shows token auto-renewal status, live setups, manual **Scan Now** & **Renew Token** buttons).
- **Optional Telegram Alerts** with per-symbol cooldown deduplication.

## Deploy on Your DigitalOcean Droplet (Ubuntu)
```bash
ssh root@<your-droplet-ip>
sudo apt update && sudo apt install -y python3-venv python3-pip git

git clone https://github.com/<your-username>/dhan-live-scanner.git /opt/dhan-live-scanner
cd /opt/dhan-live-scanner
python3 -m venv venv
venv/bin/pip install --upgrade pip
venv/bin/pip install -r requirements.txt

cp .env.example .env
nano .env
```

Test token auto-renewal and a single scan:
```bash
venv/bin/python scanner.py --renew-token
venv/bin/python scanner.py --once --force
```

Start 24/7 via `systemd`:
```bash
cp /opt/dhan-live-scanner/deploy/dhan-scanner.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now dhan-scanner
ufw allow 8000/tcp
```
Open `http://<your-droplet-ip>:8000` in your browser.
