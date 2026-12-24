#!/usr/bin/env python3
"""Remove what is left of photos no longer in the database.

Looks at the Chroma collections (image and caption embeddings), the thumbnail
cache and the display copies, and removes the entries whose sha1 has no row in
the images table, e.g. caption embeddings of photos deleted from the web UI
before it cleaned them, or caches of files deleted by hand.

    python verify/prune_orphans.py [--dry-run] [--force]

Prints only counts. Refuses to run during an ingest (it writes Chroma before
the database) and, without --force, when orphans are more than half of a
collection or cache, which suggests a wrong database or folder.
"""
from __future__ import annotations

import argparse
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

SHA1_JPG = re.compile(r"^[0-9a-f]{40}\.jpg$")
BATCH = 500


def env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser().resolve()


def ingest_running() -> bool:
    try:
        out = subprocess.run(["pgrep", "-f", r"photoai\.py"], capture_output=True, text=True)
    except FileNotFoundError:
        return False
    return any(pid.strip() and int(pid) != os.getpid() for pid in out.stdout.split())


def too_many(orphans: int, total: int, force: bool, what: str) -> bool:
    if not force and total and orphans * 2 > total:
        print(f"  {what}: {orphans} orphans out of {total}, more than half: skipped (check paths, or use --force)")
        return True
    return False


def cache_orphans(folders: Iterable[Path], known: Set[str]) -> List[Path]:
    return [f for d in folders if d.is_dir() for f in d.iterdir() if SHA1_JPG.match(f.name) and f.name[:40] not in known]


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Remove Chroma entries and cached images of photos no longer in the database.")
    ap.add_argument("--dry-run", action="store_true", help="Only count")
    ap.add_argument("--force", action="store_true", help="Also when orphans are more than half")
    args = ap.parse_args()

    db_path = env_path("PHOTOAI_SQLITE_DIR", str(PROJECT_ROOT / "db" / "sqlite")) / "photo_ai.sqlite"
    if not db_path.exists():
        print(f"Database not found: {db_path}", file=sys.stderr)
        return 1
    if ingest_running():
        print("An ingest (photoai.py) is running: try again when it is over.", file=sys.stderr)
        return 1
    con = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    try:
        known = {str(r[0]).strip().lower() for r in con.execute("SELECT sha1 FROM images")}
    finally:
        con.close()
    if not known:
        print("The database has no images: nothing done.", file=sys.stderr)
        return 1
    verb = "would remove" if args.dry_run else "removed"
    print(f"{len(known)} images in the database.")

    # Chroma: image and caption embeddings.
    chroma_dir = env_path("PHOTOAI_CHROMA_DIR", str(PROJECT_ROOT / "db" / "chroma"))
    names = [
        os.environ.get("PHOTOAI_COLLECTION", "images_openclip_vitl14_336").strip(),
        os.environ.get("PHOTOAI_CAPTIONS_COLLECTION", "captions_openclip_vitl14_336").strip(),
    ]
    if chroma_dir.is_dir():
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))
        for name in filter(None, names):
            try:
                col = client.get_collection(name)
            except Exception:
                print(f"  Chroma {name}: not found")
                continue
            ids = col.get(include=[])["ids"]
            orphans = [i for i in ids if i not in known]
            if too_many(len(orphans), len(ids), args.force, f"Chroma {name}"):
                continue
            if not args.dry_run:
                for i in range(0, len(orphans), BATCH):
                    col.delete(ids=orphans[i:i + BATCH])
            print(f"  Chroma {name}: {verb} {len(orphans)} of {len(ids)}")
    else:
        print("  Chroma: folder not found, skipped")

    # Thumbnails and display copies (one folder per size).
    thumb_dir = env_path("PHOTOAI_THUMB_DIR", str(PROJECT_ROOT / "cache" / "thumbs"))
    display_dir = env_path("PHOTOAI_DISPLAY_CACHE_DIR", str(PROJECT_ROOT / "cache" / "display"))
    sizes = [d for d in display_dir.iterdir() if d.is_dir() and d.name.isdigit()] if display_dir.is_dir() else []
    for what, folders in (("Thumbnails", [thumb_dir]), ("Display copies", sizes)):
        total = sum(1 for d in folders if d.is_dir() for f in d.iterdir() if SHA1_JPG.match(f.name))
        orphans = cache_orphans(folders, known)
        if too_many(len(orphans), total, args.force, what):
            continue
        size = 0
        for f in orphans:
            try:
                size += f.stat().st_size
                if not args.dry_run:
                    f.unlink()
            except OSError as e:
                print(f"  cannot remove a file: {e.strerror}", file=sys.stderr)
        print(f"  {what}: {verb} {len(orphans)} of {total} ({size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
