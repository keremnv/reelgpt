import hmac
import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from reelgpt import instagram_live as live


@pytest.fixture
def webhook():
    with ThreadingHTTPServer(("127.0.0.1", 0), live.Callback) as server:
        server.session = live.Session()
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()

        def request(path, body=None, signature=""):
            client = HTTPConnection(*server.server_address, timeout=3)
            client.request("GET" if body is None else "POST", path, body,
                           {"X-Hub-Signature-256": signature})
            response = client.getresponse()
            result = response.status, response.read()
            client.close()
            return result

        try:
            yield server.session, request
        finally:
            server.shutdown()
            t.join()


def test_webhook_isolation_and_challenge(webhook):
    session, call = webhook
    for path in ("/", "/status", "/pets", "/secret"):
        assert call(path)[0] == 404
    path = "/webhook?hub.mode=subscribe&hub.challenge=000342&hub.verify_token="
    assert call(path + "bad")[0] == 403
    assert not session.verified
    assert call(path + session.token) == (200, b"000342")
    assert session.verified


def test_signature_redaction_and_retries(webhook, monkeypatch):
    session, call = webhook
    monkeypatch.setattr(live, "check_media", lambda url: pytest.fail("Unexpected request"))
    msg = dict(mid="private", text="private", attachments=[
        dict(type="ig_reel", payload=dict(url="https://example.org/private", video_id="private"))])
    data = json.dumps(dict(object="instagram", entry=[dict(messaging=[dict(message=msg)])])).encode()
    assert call("/webhook", data)[0] == 503
    session.secret = b"test"
    signature = "sha256=" + hmac.digest(session.secret, data, "sha256").hex()
    assert call("/webhook", data + b" ", signature)[0] == 403
    assert not session.events
    for _ in range(2):
        assert call("/webhook", data, signature)[0] == 200
    assert len(session.events) == 1 and "ig_reel" in session.events[0]
    assert "private" not in session.events[0]


def test_media_sample_is_bounded(monkeypatch):
    class CDN:
        status = 206

        def __init__(self, host, timeout):
            assert host == "sample.cdninstagram.com"

        def request(self, method, path, headers):
            assert headers["Range"] == "bytes=0-4095"

        def getresponse(self):
            return self

        def read(self, limit):
            assert limit == 4096
            return b"1234ftyp"

        def close(self):
            pass

    monkeypatch.setattr(live, "HTTPSConnection", CDN)
    for url in ("https://127.0.0.1", "https://a.fbcdn.net.invalid", "http://a.cdninstagram.com"):
        assert "No request" in live.check_media(url)
    assert "MP4-family" in live.check_media("https://sample.cdninstagram.com/a")
    CDN.status = 302
    assert "No redirects" in live.check_media("https://sample.cdninstagram.com/a")
