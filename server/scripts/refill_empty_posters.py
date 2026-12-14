#!/usr/bin/env python3
"""Refill the poster files of the local dataset that are empty.

Found in the browser acceptance of 2026-12-13: 37 files of server/static/datasets/ml-32m-filtered/img are 0 bytes
(MovieLens ids 1 to 63, among them Toy Story, Heat, Seven, Twelve Monkeys, Jumanji), so those movies are shown as a
blank card. The file count (8,328) is right, which is why the earlier check did not see it.

The posters come from TMDB through its official API, in the size of the other files (185 px wide). It needs your own
TMDB API key in the environment; the key is never printed or stored.

  export TMDB_API_KEY=...            (your key, from https://www.themoviedb.org/settings/api)
  python server/scripts/refill_empty_posters.py            lists the empty files and what it would download
  python server/scripts/refill_empty_posters.py --write    downloads them into the dataset folder

Only files smaller than 2 kB are replaced; a file that already holds a poster is never touched.
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATASET = Path(__file__).resolve().parents[1] / "static" / "datasets" / "ml-32m-filtered"
IMG = DATASET / "img"
API = "https://api.themoviedb.org/3/movie/%s?%s"
IMAGE = "https://image.tmdb.org/t/p/w185%s"


def empty_posters():
    return sorted(int(p.stem) for p in IMG.glob("*.jpg") if p.stat().st_size < 2048)


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=30) as resp:
        return resp.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="download the posters (default: only list them)")
    args = ap.parse_args()
    ids = empty_posters()
    if not ids:
        print("no empty poster file: nothing to do")
        return 0
    with open(DATASET / "links.csv", encoding="utf-8") as f:
        tmdb = {int(r["movieId"]): r["tmdbId"].split(".")[0] for r in csv.DictReader(f)}
    with open(DATASET / "movies.csv", encoding="utf-8") as f:
        titles = {int(r["movieId"]): r["title"] for r in csv.DictReader(f)}
    print("%d empty poster files:" % len(ids))
    for mid in ids:
        print("  %d.jpg  %s  (TMDB %s)" % (mid, titles.get(mid, "?"), tmdb.get(mid, "?")))
    if not args.write:
        print("run again with --write to download them")
        return 0
    key = os.environ.get("TMDB_API_KEY", "").strip()
    if not key:
        print("TMDB_API_KEY is not set", file=sys.stderr)
        return 2
    failed = 0
    for mid in ids:
        try:
            info = json.loads(fetch(API % (tmdb[mid], urllib.parse.urlencode({"api_key": key}))))
            if not info.get("poster_path"):
                raise ValueError("TMDB has no poster")
            data = fetch(IMAGE % info["poster_path"])
            if len(data) < 2048 or data[:2] != b"\xff\xd8":
                raise ValueError("not a JPEG file")
            (IMG / ("%d.jpg" % mid)).write_bytes(data)
            print("  wrote %d.jpg  %s  (%d bytes)" % (mid, info.get("title", ""), len(data)))
        except Exception as exc:   # one missing poster must not stop the rest; the key is never in the message
            failed += 1
            print("  FAILED %d.jpg  %s: %s" % (mid, titles.get(mid, "?"), type(exc).__name__), file=sys.stderr)
        time.sleep(0.3)
    print("%d written, %d failed, %d empty files left" % (len(ids) - failed, failed, len(empty_posters())))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
