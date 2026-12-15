import http.client
import json
import shutil
import subprocess
from threading import Thread
from uuid import uuid4

import pytest

from reelgpt.instagram_probe import inspect_events
from reelgpt.upload import Inbox, MAX_BYTES


@pytest.fixture
def inbox(tmp_path):
    with Inbox(tmp_path / "pets", 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def call(path, body=None, **headers):
            client = http.client.HTTPConnection(server.host, timeout=15)
            defaults = {"Origin": "http://" + server.host, "X-ReelGPT": "upload",
                        "X-Delivery": str(uuid4())}
            client.request("GET" if body is None else "POST", path, body, defaults | headers)
            response = client.getresponse()
            data = response.read()
            client.close()
            return response.status, json.loads(data) if data.startswith(b"{") else data

        try:
            yield call
        finally:
            server.shutdown()
            thread.join()


def test_local_only_and_limits(inbox):
    assert inbox("/")[0] == 200
    assert inbox("/pets", Host="other.example")[0] == 403
    assert inbox("/create?name=Pip", b"", Origin="https://other.example")[0] == 403
    assert inbox("/create?name=../Pip", b"")[0] == 400
    assert inbox("/create?name=Pip", b"")[0] == 201
    assert inbox("/create?name=Pip", b"")[0] == 409
    assert inbox("/feed?name=Pip", b"", **{"Content-Length": str(MAX_BYTES + 1)})[0] == 413
    assert inbox("/feed?name=Milo", b"unknown")[0] == 404
    assert inbox("/pets?name=Pip")[1]["recent"] == []


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs FFmpeg")
def test_browser_queue_and_retries(inbox, tmp_path):
    clip = tmp_path / "fixture.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=blue:s=96x96:d=1", "-c:v", "mpeg4", str(clip)], check=True)
    for name in ("Pip", "Milo"):
        assert inbox("/create?name=" + name, b"")[0] == 201
    assert inbox("/feed?name=Pip", b"no video")[0] == 400
    headers = {"X-Delivery": str(uuid4()), "X-Caption": "A%20blue%20boat."}
    for _ in range(2):
        status, data = inbox("/feed?name=Pip", clip.read_bytes(), **headers)
        assert status == 200
        assert data == dict(ordinal=1, channels=["caption"], status="pending", text="A blue boat.")
    assert inbox("/feed?name=Pip", clip.read_bytes())[1]["status"] == "textless"
    result = inbox("/pets?name=Pip")[1]
    assert result["status"]["pending"] == 1 and result["status"]["textless"] == 1
    assert result["status"]["exposures"] == 0
    assert inbox("/pets?name=Milo")[1]["recent"] == []
    assert not list((tmp_path / "pets").rglob("*.mp4"))


def test_instagram_probe_distinguishes_shares_without_leaking_content():
    payload = dict(url="https://example.org/private", title="private", video_id="private")
    message = dict(attachments=[dict(type="ig_reel", payload=payload),
                                dict(type="video", payload={"url": payload["url"]})])
    events = [message, dict(message, is_echo=True), dict(message, is_deleted=True),
              dict(message, is_unsupported=True)]
    result = inspect_events(dict(object="instagram", entry=[
        dict(messaging=[dict(message=m, sender={"id": "private"}) for m in events])]))
    assert [r["kind"] for r in result] == ["ig_reel", "video", "deleted", "unsupported"]
    assert result[0]["video_id_present"] and result[1]["https_url_present"]
    assert "private" not in json.dumps(result)
