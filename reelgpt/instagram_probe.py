"""Inspect the shape of Instagram message events on stdin without fetching or logging content."""

import json
import sys
from urllib.parse import urlsplit


def inspect_events(body):
    if body.get("object") != "instagram":
        raise ValueError("Expected an Instagram webhook envelope")
    events = []
    for entry in body.get("entry", []):
        for delivery in entry.get("messaging", []):
            message = delivery.get("message")
            if not message or message.get("is_echo") or message.get("is_self"):
                continue
            if message.get("is_deleted") or message.get("is_unsupported"):
                events.append({"kind": "deleted" if message.get("is_deleted") else "unsupported"})
                continue
            for attachment in message.get("attachments", []):
                kind = attachment.get("type")
                payload = attachment.get("payload") or {}
                url = urlsplit(payload.get("url") or "")
                events.append({
                    "kind": kind if kind in ("video", "ig_reel", "ig_post", "share", "reel") else "other",
                    "https_url_present": url.scheme == "https" and bool(url.hostname),
                    "title_present": bool(payload.get("title")),
                    "video_id_present": bool(payload.get("video_id")),
                })
    return events


if __name__ == "__main__":
    try:
        print(json.dumps(inspect_events(json.load(sys.stdin)), indent=2))
    except (ValueError, AttributeError, TypeError):
        sys.exit("Invalid Instagram webhook JSON. No data was stored.")
