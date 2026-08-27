#!/usr/bin/env python3
"""Safely resume the Card 41 Objathor archive in verified HTTP Range chunks."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import requests


DEFAULT_URL = (
    "https://pub-daedd7738a984186a00f2ab264d06a07.r2.dev/"
    "2023_09_23/assets.tar")
EXPECTED_BYTES = 23177386496


def download(url, path, total=EXPECTED_BYTES, chunk_bytes=128 * 1024 * 1024,
             retries=20):
    path = Path(path)
    part = path.with_name(path.name + ".range.part")
    while path.stat().st_size < total:
        start = path.stat().st_size
        end = min(total - 1, start + int(chunk_bytes) - 1)
        expected = end - start + 1
        error = ""
        for attempt in range(1, int(retries) + 1):
            try:
                with requests.get(url, headers={"Range": "bytes=%d-%d" % (start, end)},
                                  stream=True, timeout=(30, 90)) as response:
                    if response.status_code != 206:
                        raise RuntimeError("range status %s" % response.status_code)
                    content_range = response.headers.get("Content-Range", "")
                    wanted = "bytes %d-%d/%d" % (start, end, total)
                    if content_range != wanted:
                        raise RuntimeError("Content-Range %r != %r" %
                                           (content_range, wanted))
                    with part.open("wb") as output:
                        for block in response.iter_content(chunk_size=1024 * 1024):
                            if block:
                                output.write(block)
                if part.stat().st_size != expected:
                    raise RuntimeError("range length %d != %d" %
                                       (part.stat().st_size, expected))
                break
            except Exception as exc:
                error = "%s: %s" % (type(exc).__name__, exc)
                if attempt == retries:
                    raise RuntimeError("range %d-%d failed: %s" %
                                       (start, end, error))
                time.sleep(min(30, 2 * attempt))
        # Append only after the complete range has been validated.  A broken
        # connection can at worst discard this temporary chunk, never a prior
        # completed prefix.
        with path.open("ab") as output, part.open("rb") as source:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        if path.stat().st_size != end + 1:
            raise RuntimeError("append invariant failed at byte %d" % (end + 1))
        part.unlink()
        print("range %d-%d committed; %.2f%%" %
              (start, end, 100.0 * path.stat().st_size / total), flush=True)
    print("complete: %d bytes" % path.stat().st_size, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--path", required=True)
    ap.add_argument("--expected-bytes", type=int, default=EXPECTED_BYTES)
    ap.add_argument("--chunk-mb", type=int, default=128)
    args = ap.parse_args()
    download(args.url, args.path, total=args.expected_bytes,
             chunk_bytes=args.chunk_mb * 1024 * 1024)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
