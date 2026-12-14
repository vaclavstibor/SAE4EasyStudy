#!/usr/bin/env python3
"""Refill the poster files of the local dataset that are empty, from the dataset archive of the GitHub release.

Found in the browser acceptance of 2026-12-13: 37 files of server/static/datasets/ml-32m-filtered/img were 0 bytes
(MovieLens ids 1 to 63, among them Toy Story, Heat, Seven, Twelve Monkeys, Jumanji), so those movies were shown as a
blank card. The file count (8,328) was right, which is why the earlier check did not see it.

The archive ml-32m-filtered.zip of release v2.0 holds all 8,328 posters (checked 2026-12-14: none under 2 kB), so the
empty files are copied from it. The archive is verified against its SHA-256 before anything is written.

  python server/scripts/refill_empty_posters.py                     lists the empty files
  python server/scripts/refill_empty_posters.py --write             downloads the archive (161 MB) and refills them
  python server/scripts/refill_empty_posters.py --write --zip PATH  uses an archive that is already on disk

Only files smaller than 2 kB are replaced; a file that already holds a poster is never touched.
"""
import argparse
import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DATASET = Path(__file__).resolve().parents[1] / "static" / "datasets" / "ml-32m-filtered"
IMG = DATASET / "img"
URL = "https://github.com/vaclavstibor/SAE4EasyStudy/releases/download/v2.0/ml-32m-filtered.zip"
SHA256 = "372983dfd09905c45fc6c87a1a46bb0b7059c2a04f2e70f5ad72504eee9483bf"
MIN_BYTES = 2048


def empty_posters():
    return sorted((p for p in IMG.glob("*.jpg") if p.stat().st_size < MIN_BYTES), key=lambda p: int(p.stem))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def refill(zip_path, files):
    if sha256(zip_path) != SHA256:
        print("%s is not the release archive (SHA-256 differs)" % zip_path, file=sys.stderr)
        return 2
    failed = 0
    with zipfile.ZipFile(zip_path) as z:
        for p in files:
            try:
                data = z.read("ml-32m-filtered/img/" + p.name)
                if len(data) < MIN_BYTES or data[:2] != b"\xff\xd8":
                    raise ValueError("not a JPEG file")
                p.write_bytes(data)
                print("  wrote %s (%d bytes)" % (p.name, len(data)))
            except (KeyError, ValueError) as exc:   # one missing poster must not stop the rest
                failed += 1
                print("  FAILED %s: %s" % (p.name, exc), file=sys.stderr)
    print("%d written, %d failed, %d empty files left" % (len(files) - failed, failed, len(empty_posters())))
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="refill the files (default: only list them)")
    ap.add_argument("--zip", type=Path, help="the release archive on disk (default: download it)")
    args = ap.parse_args()
    files = empty_posters()
    if not files:
        print("no empty poster file: nothing to do")
        return 0
    print("%d empty poster files: %s" % (len(files), " ".join(p.name for p in files)))
    if not args.write:
        print("run again with --write to refill them from the release archive")
        return 0
    if args.zip:
        return refill(args.zip, files)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "ml-32m-filtered.zip"
        print("downloading %s" % URL)
        urllib.request.urlretrieve(URL, target)
        return refill(target, files)


if __name__ == "__main__":
    sys.exit(main())
