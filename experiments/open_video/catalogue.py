"""Freeze metadata evidence for the seven public Netflix Open Content projects."""
import argparse
import hashlib
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
from xml.etree import ElementTree

from experiments.gemma.validate import read_json
from reelgpt.run import write_json

SPEC = Path(__file__).with_name("netflix.json")


def capture(output):
    spec = read_json(SPEC)
    base = spec["object_base"]
    catalogue = urllib.request.urlopen(spec["catalogue"], timeout=30).read()
    records = []
    for item in spec["records"]:
        params = urllib.parse.urlencode({"list-type": 2, "delimiter": "/", "prefix": item["prefix"]})
        listing = ElementTree.fromstring(urllib.request.urlopen(f"{base}?{params}", timeout=30).read())
        objects = [{"key": e.findtext("{*}Key"), "size_bytes": int(e.findtext("{*}Size")),
                    "last_modified": e.findtext("{*}LastModified"), "etag": e.findtext("{*}ETag")}
                   for e in listing.findall("{*}Contents")]
        prefixes = [e.findtext("{*}Prefix") for e in listing.findall("{*}CommonPrefixes")]
        asset = next((entry for entry in objects if entry["key"] == item["asset"]), None)
        if item["asset"] and not asset:
            raise ValueError(f"Selected inventory key missing: {item['asset']}")
        licenses = []
        for key in item["license_objects"]:
            url = base + urllib.parse.quote(key)
            try:
                body = urllib.request.urlopen(url, timeout=30).read()
                licenses.append({"url": url, "sha256": hashlib.sha256(body).hexdigest(), "size_bytes": len(body)})
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                licenses.append({"url": url, "http_status": error.code})
        records.append({**item, "asset_url": base + urllib.parse.quote(item["asset"]) if asset else None,
                        "objects": objects, "subprefixes": prefixes, "license_responses": licenses})
    write_json(output, {"date": spec["date"], "catalogue": spec["catalogue"],
                        "catalogue_html_sha256": hashlib.sha256(catalogue).hexdigest(), "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    capture(parser.parse_args().output)
