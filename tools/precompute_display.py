#!/usr/bin/env python3
"""Precompute the resized display copies served by the viewer/slideshow.

The server makes them on demand, except in lite mode (PHOTOAI_LITE=1), where it
only serves what is already cached: run this on the main machine after ingest,
then sync the cache to the lite machine. Videos are skipped (served as is).

    python tools/precompute_display.py [--max 3840] [--workers 4] [--prune] [--dry-run]

--prune also removes cached copies (of any size) whose photo is no longer in
the database, e.g. after verify/remove_files.py or a manual deletion, and
temporary files left by an interrupted run.

Reads PHOTOAI_PHOTOS_DIR, PHOTOAI_SQLITE_DIR, PHOTOAI_DISPLAY_CACHE_DIR and
PHOTOAI_DISPLAY_MAX from the environment (.env). Never modifies the archive:
the database is opened read-only and only the display cache is written.
"""
from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from lib.display_cache import display_cache_path, make_display_image
from lib.media_types import is_video_mime


def _work(job: Tuple[str, str, str, int]) -> Tuple[str, str]:
    sha1, src, out, max_side = job
    try:
        made = make_display_image(Path(src), Path(out), max_side)
        return sha1, "made" if made else "small"
    except Exception as e:
        return sha1, f"error: {e}"


SHA1_JPG = re.compile(r"^[0-9a-f]{40}\.jpg$")
TMP_MIN_AGE_SEC = 3600  # leave alone temporary files of a run still going


def prune(cache_dir: Path, known: set, dry_run: bool) -> Tuple[int, int, int]:
    """Remove copies whose sha1 is not in the database, and stale temporary
    files. Only <cache_dir>/<number>/ folders are looked at. Returns (orphan
    copies, temporary files, bytes)."""
    orphans = tmps = size = 0
    if not cache_dir.is_dir():
        return 0, 0, 0
    now = time.time()
    for sub in cache_dir.iterdir():
        if not sub.is_dir() or not sub.name.isdigit():
            continue
        for f in sub.iterdir():
            name = f.name
            if SHA1_JPG.match(name):
                if name[:40] in known:
                    continue
                orphans += 1
            elif name.startswith(".") and name.endswith(".tmp"):
                try:
                    if now - f.stat().st_mtime < TMP_MIN_AGE_SEC:
                        continue
                except OSError:
                    continue
                tmps += 1
            else:
                continue
            try:
                size += f.stat().st_size
                if not dry_run:
                    f.unlink()
            except OSError as e:
                print(f"cannot remove {f}: {e}", file=sys.stderr)
    return orphans, tmps, size


def main() -> int:
    load_dotenv()
    base = PROJECT_ROOT
    env_path = lambda name, default: Path(os.environ.get(name, default)).expanduser().resolve()
    photos_dir = env_path("PHOTOAI_PHOTOS_DIR", str(base / "photos"))
    db_path = env_path("PHOTOAI_SQLITE_DIR", str(base / "db" / "sqlite")) / "photo_ai.sqlite"
    cache_dir = env_path("PHOTOAI_DISPLAY_CACHE_DIR", str(base / "cache" / "display"))
    default_max = max(640, min(int(os.environ.get("PHOTOAI_DISPLAY_MAX", "3840")), 8192))

    ap = argparse.ArgumentParser(description="Precompute resized display copies of photos.")
    ap.add_argument("--max", type=int, default=default_max, help=f"Longest side in px (default {default_max})")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--prune", action="store_true", help="Also remove copies of photos no longer in the database")
    ap.add_argument("--dry-run", action="store_true", help="Only count what is missing (and what --prune would remove)")
    args = ap.parse_args()
    max_side = max(640, min(args.max, 8192))

    if not db_path.exists():
        print(f"Database not found: {db_path}", file=sys.stderr)
        return 1
    con = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT sha1, path, mime FROM images").fetchall()
    finally:
        con.close()

    if args.prune:
        known = {str(r[0]).strip().lower() for r in rows}
        orphans, tmps, size = prune(cache_dir, known, args.dry_run)
        verb = "would remove" if args.dry_run else "removed"
        print(f"Prune: {verb} {orphans} copies no longer in the database and {tmps} stale temporary files ({size / 1e6:.1f} MB)")

    jobs = []
    cached = videos = missing_files = 0
    for sha1, rel, mime in rows:
        if is_video_mime((mime or "").strip().lower()):
            videos += 1
            continue
        out = display_cache_path(cache_dir, sha1, max_side)
        if out.exists():
            cached += 1
            continue
        src = photos_dir / (rel or "")
        if not rel or not src.is_file():
            missing_files += 1
            continue
        jobs.append((sha1, str(src), str(out), max_side))

    print(
        f"{len(rows)} media: {cached} already cached, {len(jobs)} to process, "
        f"{videos} videos skipped, {missing_files} missing originals. Size {max_side}px, cache {cache_dir}"
    )
    if args.dry_run or not jobs:
        return 0

    counts = {"made": 0, "small": 0, "error": 0}
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (sha1, result) in enumerate(pool.map(_work, jobs, chunksize=8), 1):
            key = "error" if result.startswith("error") else result
            counts[key] += 1
            if key == "error":
                print(f"{sha1}: {result}", file=sys.stderr)
            if i % 200 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done ({time.monotonic() - start:.0f}s)", flush=True)

    print(
        f"Made {counts['made']}, already small enough (served as is) {counts['small']}, errors {counts['error']}."
    )
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
