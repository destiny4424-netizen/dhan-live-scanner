"""Optional dashboard password (DASHBOARD_PASSWORD).
    python3 -m unittest discover tests
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flask import Flask, jsonify                         # noqa: E402

import auth                                              # noqa: E402


def make_app(d):
    app = Flask(__name__)
    auth.setup(app, d)
    app.add_url_rule("/", "i", lambda: "dashboard")
    app.add_url_rule("/api/state", "s", lambda: jsonify({"ok": True}))
    app.add_url_rule("/api/scan", "scan", lambda: jsonify({"ok": True}), methods=["POST"])
    app.add_url_rule("/health", "h", lambda: jsonify({"ok": True}))
    return app


class Password(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        auth._fails.clear()

    def client(self, pw):
        with mock.patch.dict(os.environ, {"DASHBOARD_PASSWORD": pw, "DASHBOARD_SECRET": ""}):
            return make_app(self.d).test_client()

    def test_no_password_is_open_as_before(self):
        with mock.patch.dict(os.environ, {"DASHBOARD_PASSWORD": ""}):
            c = make_app(self.d).test_client()
            self.assertEqual(c.get("/").status_code, 200)
            self.assertEqual(c.post("/api/scan").status_code, 200)

    def test_password_needed_then_signed_in(self):
        with mock.patch.dict(os.environ, {"DASHBOARD_PASSWORD": "s3cret-pw"}):
            c = make_app(self.d).test_client()
            r = c.get("/")
            self.assertEqual(r.status_code, 302)
            self.assertIn("/login", r.headers["Location"])
            self.assertEqual(c.get("/api/state").status_code, 401)
            self.assertEqual(c.post("/api/scan").status_code, 401)
            self.assertEqual(c.post("/login", data={"password": "wrong"}).status_code, 401)
            self.assertEqual(c.get("/api/state").status_code, 401)
            r = c.post("/login", data={"password": "s3cret-pw"})
            self.assertEqual(r.status_code, 302)
            self.assertEqual(c.get("/").status_code, 200)
            self.assertEqual(c.get("/api/state").status_code, 200)
            c.get("/logout")
            self.assertEqual(c.get("/api/state").status_code, 401)

    def test_health_open_only_from_the_droplet(self):
        with mock.patch.dict(os.environ, {"DASHBOARD_PASSWORD": "s3cret-pw"}):
            c = make_app(self.d).test_client()
            self.assertEqual(c.get("/health").status_code, 200)        # test client is 127.0.0.1
            r = c.get("/health", environ_base={"REMOTE_ADDR": "203.0.113.9"})
            self.assertEqual(r.status_code, 401)

    def test_locked_after_too_many_wrong_passwords(self):
        with mock.patch.dict(os.environ, {"DASHBOARD_PASSWORD": "s3cret-pw"}):
            c = make_app(self.d).test_client()
            for _ in range(auth.MAX_TRIES):
                c.post("/login", data={"password": "nope"})
            r = c.post("/login", data={"password": "s3cret-pw"})
            self.assertIn(b"Too many", r.data)
            self.assertEqual(c.get("/api/state").status_code, 401)

    def test_sign_in_survives_a_restart(self):
        with mock.patch.dict(os.environ, {"DASHBOARD_PASSWORD": "s3cret-pw", "DASHBOARD_SECRET": ""}):
            c = make_app(self.d).test_client()
            c.post("/login", data={"password": "s3cret-pw"})
            cookie = c.get_cookie("session").value
            c2 = make_app(self.d).test_client()              # same secret file in the cache folder
            c2.set_cookie("session", cookie)
            self.assertEqual(c2.get("/api/state").status_code, 200)
            self.assertEqual(oct(os.stat(os.path.join(self.d, ".dashboard_secret")).st_mode & 0o777), "0o600")


if __name__ == "__main__":
    unittest.main()
