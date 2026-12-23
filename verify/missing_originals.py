#!/usr/bin/env python3
"""Explain the database entries whose original file is missing.

For every image whose file is not at PHOTOAI_PHOTOS_DIR/<path>, look for:
  - the same path differing only in case or Unicode normalization (NFC/NFD);
  - a file with the same name elsewhere in PHOTOAI_PHOTOS_DIR, and whether it
    has the same sha1 (moved) or not (another file with that name);
  - whether its folder still exists (whole folder renamed/moved or deleted).

The terminal shows only counts per category. The details (paths, thumbnails
and links to the web UI) go to an HTML report on disk, for the user to open:

    python verify/missing_originals.py --report ~/missing-originals.html \\
        [--base-url http://127.0.0.1:8000]

Read-only: the database is opened read-only and no file is changed.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import os
import sqlite3
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

CATEGORIES = {
    "moved": "Same name elsewhere, same sha1: moved or renamed folder",
    "case_or_unicode": "Same path except case or accents encoding (NFC/NFD)",
    "name_elsewhere_other_content": "Same name elsewhere, different content (edited copy or a different photo)",
    "folder_missing": "Not found, and its folder no longer exists",
    "file_missing": "Not found, its folder still exists",
}


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).casefold()


def main() -> int:
    load_dotenv()
    photos_dir = Path(os.environ.get("PHOTOAI_PHOTOS_DIR", str(PROJECT_ROOT / "photos"))).expanduser().resolve()
    db_path = Path(os.environ.get("PHOTOAI_SQLITE_DIR", str(PROJECT_ROOT / "db" / "sqlite"))).expanduser().resolve() / "photo_ai.sqlite"

    ap = argparse.ArgumentParser(description="Explain database entries whose original file is missing.")
    ap.add_argument("--report", required=True, help="HTML report to write (paths, thumbnails, links)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="Web UI address used in the report links")
    args = ap.parse_args()

    if not db_path.exists() or not photos_dir.is_dir():
        print(f"Database or photos folder not found ({db_path}, {photos_dir})", file=sys.stderr)
        return 1
    con = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT sha1, path, mime, taken_at, added_at FROM images").fetchall()
    finally:
        con.close()

    missing = [r for r in rows if not r[1] or not (photos_dir / r[1]).is_file()]
    print(f"{len(rows)} entries, {len(missing)} with a missing original.")
    if not missing:
        return 0

    # Index of every file in the archive: by name and by normalized relative path.
    by_name: Dict[str, List[Path]] = defaultdict(list)
    by_norm_path: Dict[str, Path] = {}
    for root, _dirs, files in os.walk(photos_dir):
        for name in files:
            p = Path(root) / name
            by_name[norm(name)].append(p)
            by_norm_path[norm(str(p.relative_to(photos_dir)))] = p

    results: List[Tuple[str, Tuple, List[str]]] = []
    for sha1, rel, mime, taken_at, added_at in missing:
        rel = rel or ""
        found: List[str] = []
        exact = by_norm_path.get(norm(rel))
        if exact is not None:
            cat = "case_or_unicode"
            found = [str(exact.relative_to(photos_dir))]
        else:
            same_name = by_name.get(norm(Path(rel).name), [])
            same_content = [p for p in same_name if sha1_file(p) == sha1]
            if same_content:
                cat = "moved"
                found = [str(p.relative_to(photos_dir)) for p in same_content]
            elif same_name:
                cat = "name_elsewhere_other_content"
                found = [str(p.relative_to(photos_dir)) for p in same_name]
            elif not (photos_dir / rel).parent.is_dir():
                cat = "folder_missing"
            else:
                cat = "file_missing"
        results.append((cat, (sha1, rel, mime, taken_at, added_at), found))

    counts = Counter(cat for cat, _, _ in results)
    for cat, label in CATEGORIES.items():
        print(f"  {counts.get(cat, 0):6d}  {label}")
    folders = Counter(str(Path(r[1]).parent) for cat, r, _ in results if cat == "folder_missing")
    if folders:
        print(f"  Missing folders: {len(folders)} (largest holds {max(folders.values())} entries)")
    added = Counter(
        time.strftime("%Y-%m", time.localtime(r[4])) for _, r, _ in results if r[4]
    )
    if added:
        print("  Imported in (year-month: entries): " + ", ".join(f"{k}: {v}" for k, v in sorted(added.items())))

    base = args.base_url.rstrip("/")
    out = ["<!DOCTYPE html><meta charset='utf-8'><title>Missing originals</title>",
           "<style>body{font-family:system-ui,sans-serif;margin:24px}td{vertical-align:top;padding:6px 10px;"
           "border-bottom:1px solid #ddd}img{width:120px;border-radius:6px}code{font-size:12px}</style>",
           f"<h1>Missing originals: {len(results)}</h1>",
           "<p>Database entries whose file is not at its path in the photos folder. Open a photo page to see "
           "date, place and caption.</p>"]
    for cat, label in CATEGORIES.items():
        items = [(r, f) for c, r, f in results if c == cat]
        if not items:
            continue
        out.append(f"<h2>{html.escape(label)} ({len(items)})</h2><table>")
        for (sha1, rel, mime, taken_at, added_at), found in sorted(items, key=lambda x: x[0][1]):
            s = html.escape(sha1)
            found_html = "".join(f"<br>now at: <code>{html.escape(x)}</code>" for x in found)
            out.append(
                f"<tr><td><a href='{base}/photo/{s}'><img src='{base}/thumb/{s}.jpg' alt=''></a></td>"
                f"<td><code>{html.escape(rel)}</code>{found_html}<br><small>{html.escape(mime or '')} · sha1 {s}</small>"
                f"<br><a href='{base}/photo/{s}'>photo page</a></td></tr>"
            )
        out.append("</table>")
    report = Path(args.report).expanduser()
    report.write_text("\n".join(out), encoding="utf-8")
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
