"""Two-hour, receive-only Instagram test. Only the webhook port is tunnelled."""

import argparse
from collections import deque
import hashlib
import hmac
from http.client import HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlsplit

from reelgpt.instagram_probe import inspect_events


def check_media(url):
    """Sample a Meta CDN response without redirects, credentials or saved media."""
    try:
        u = urlsplit(url)
        if (u.scheme != "https" or u.port not in (443, None) or u.username is not None
                or not re.fullmatch(r"(?:[a-z0-9-]+\.)+(?:cdninstagram\.com|fbcdn\.net)", u.hostname or "")):
            return "Not a direct Meta CDN link. No request made."
        conn = HTTPSConnection(u.hostname, timeout=6)
        try:
            conn.request("GET", u.path + ("?" + u.query if u.query else ""),
                         headers={"Range": "bytes=0-4095", "Accept-Encoding": "identity"})
            response = conn.getresponse()
            if response.status not in (200, 206):
                return f"HTTP {response.status}. No redirects followed."
            data = response.read(4096)
        finally:
            conn.close()
        if data[4:8] == b"ftyp":
            return "MP4-family header detected. Playback and audio untested."
        if data.startswith(b"\x1aE\xdf\xa3"):
            return "WebM or Matroska header detected. Playback and audio untested."
        if data.startswith((b"\xff\xd8", b"\x89PNG")):
            return "Image preview received."
        return "No recognised video header."
    except Exception:
        return "CDN check failed. No media saved."


class Session:
    def __init__(self):
        self.token = secrets.token_urlsafe(32)
        self.secret = None
        self.callback = ""
        self.verified = False
        self.events = deque(maxlen=20)
        self.seen = deque(maxlen=128)
        self.armed_until = 0
        self.lock = threading.RLock()
        self.stop = threading.Event()

    def record(self, label):
        with self.lock:
            self.events.appendleft(time.strftime("%H:%M:%S") + "  " + label)

    def receive(self, raw, signature):
        if not self.secret:
            return 503
        expected = "sha256=" + hmac.digest(self.secret, raw, "sha256").hex()
        if not hmac.compare_digest(signature.encode(), expected.encode()):
            return 403
        try:
            body = json.loads(raw)
            if body.get("object") != "instagram":
                return 400
            deliveries = [m for e in body["entry"] for m in e.get("messaging", [])]
            if not deliveries:
                self.record("Signed Instagram event without messaging entries")
            for delivery in deliveries:
                self.message(delivery)
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
            return 400
        return 200

    def message(self, delivery):
        msg = delivery.get("message")
        if not msg or msg.get("is_echo") or msg.get("is_self"):
            return
        rows = inspect_events({"object": "instagram", "entry": [{"messaging": [delivery]}]})
        with self.lock:
            if msg.get("mid"):
                key = hashlib.sha256(str(msg["mid"]).encode()).digest()
                if key in self.seen:
                    return
                self.seen.append(key)
            if not rows:
                self.record("Signed message without attachments")
            for i, row in enumerate(rows):
                kind = row["kind"]
                fields = [k.removesuffix("_present") for k, v in row.items() if k != "kind" and v]
                self.record(" · ".join([kind, *fields]))
                if (kind in ("video", "ig_reel", "share") and row.get("https_url_present")
                        and time.monotonic() < self.armed_until):
                    self.armed_until = 0
                    url = msg["attachments"][i]["payload"]["url"]
                    threading.Thread(target=self.probe, args=(kind, url), daemon=True).start()

    def probe(self, kind, url):
        self.record(kind + " · " + check_media(url))


class Quiet(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        pass

    def send(self, status, body=b"", mime="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; frame-ancestors 'none'; form-action 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self, cap):
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,8}", length) or int(length) > cap or "Transfer-Encoding" in self.headers:
            return None
        data = self.rfile.read(int(length))
        return data if len(data) == int(length) else None


class Callback(Quiet):
    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path != "/webhook":
            return self.send(404)
        session = self.server.session
        args = parse_qs(query)
        token = args.get("hub.verify_token", [""])[0]
        challenge = args.get("hub.challenge", [""])[0]
        if (args.get("hub.mode") != ["subscribe"] or not re.fullmatch("[0-9]{1,32}", challenge)
                or not secrets.compare_digest(token.encode(), session.token.encode())):
            return self.send(403)
        session.verified = True
        self.send(200, challenge.encode())

    def do_POST(self):
        if self.path.partition("?")[0] != "/webhook":
            return self.send(404)
        data = self.body(1024 * 1024)
        if data is None:
            return self.send(413)
        self.send(self.server.session.receive(data, self.headers.get("X-Hub-Signature-256", "")))


class Panel(Quiet):
    def local(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.local():
            return self.send(403)
        if self.path == "/":
            return self.send(200, Path(__file__).with_name("instagram_live.html").read_bytes(), "text/html")
        if self.path != "/status":
            return self.send(404)
        s = self.server.session
        with s.lock:
            data = dict(callback=s.callback, token=s.token, verified=s.verified, configured=bool(s.secret),
                        armed=max(0, int(s.armed_until - time.monotonic())), events=list(s.events))
        self.send(200, json.dumps(data).encode(), "application/json")

    def do_POST(self):
        if (not self.local() or self.headers.get("Origin") != "http://" + self.headers["Host"]
                or self.headers.get("X-Local") != "1"):
            return self.send(403)
        s = self.server.session
        data = self.body(256)
        if data is None:
            return self.send(413)
        if self.path == "/secret" and re.fullmatch(rb"[a-fA-F0-9]{32}", data.strip()):
            s.secret = data.strip()
        elif self.path == "/arm" and s.secret:
            with s.lock:
                s.armed_until = time.monotonic() + 120 if data == b"yes" else 0
        elif self.path == "/stop":
            self.send(200)
            s.stop.set()
            return
        else:
            return self.send(400)
        self.send(200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tunnel", action="store_true", help="Expose only the callback via Cloudflare")
    args = parser.parse_args()
    session = Session()
    with ThreadingHTTPServer(("127.0.0.1", 8770), Panel) as panel, ThreadingHTTPServer(("127.0.0.1", 8771), Callback) as callback:
        for server in (panel, callback):
            server.session = session
            threading.Thread(target=server.serve_forever, daemon=True).start()
        print("Local settings at http://127.0.0.1:8770/", flush=True)
        tunnel = None
        if args.tunnel:
            binary = shutil.which("cloudflared") or Path(".local/ig/cloudflared")
            tunnel = subprocess.Popen([binary, "tunnel", "--no-autoupdate", "--protocol", "http2",
                                       "--url", "http://127.0.0.1:8771"], stderr=subprocess.STDOUT,
                                      stdout=subprocess.PIPE, text=True)

            def watch():
                for line in tunnel.stdout:
                    match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
                    if match:
                        session.callback = match.group() + "/webhook"
                session.callback = ""
                session.record("Tunnel closed")

            threading.Thread(target=watch, daemon=True).start()
        else:
            session.callback = "http://127.0.0.1:8771/webhook"
        try:
            session.stop.wait(7200)
        except KeyboardInterrupt:
            pass
        finally:
            if tunnel:
                tunnel.terminate()
                try:
                    tunnel.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    tunnel.kill()
                    tunnel.wait()
            callback.shutdown()
            panel.shutdown()


if __name__ == "__main__":
    main()
