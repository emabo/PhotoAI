# server/app.py
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import sqlite3
import uuid
import warnings
import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone
from urllib.parse import urlencode, quote_plus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, Query, UploadFile, File, HTTPException, Body, Request
from fastapi.responses import HTMLResponse, FileResponse, Response

from PIL import Image, ImageFile, ImageOps
from dotenv import load_dotenv
from lib.media_types import SUPPORTED_MIME_TYPES, is_video_mime
from lib.mime_sqlite import detect_mime as detect_path_mime
from lib.display_cache import apply_exif_orientation, display_cache_path, make_display_image

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:
    pass

load_dotenv()


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


# Lite mode, for small machines: no AI models (torch, open_clip and chromadb are
# never imported and need not be installed), no semantic or by-image search, no
# thumbnail or display-copy generation: only what is already cached is served.
LITE = env_flag("PHOTOAI_LITE")
# Read-only mode: no deletion or copy of files, SQLite opened read-only.
READ_ONLY = env_flag("PHOTOAI_READ_ONLY")

if not LITE:
    import chromadb
    from chromadb.config import Settings

    import torch
    import open_clip

ImageFile.LOAD_TRUNCATED_IMAGES = True

warnings.filterwarnings(
    "ignore",
    message="QuickGELU mismatch.*"
)

# Ensure logging is configured so startup info is visible under uvicorn
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO)


# ---------------------------
# Config (override via env)
# ---------------------------

BASE = Path(__file__).resolve().parents[1]

CHROMA_DIR = Path(os.environ.get("PHOTOAI_CHROMA_DIR", str(BASE / "db" / "chroma"))).expanduser().resolve()
THUMB_DIR = Path(os.environ.get("PHOTOAI_THUMB_DIR", str(BASE / "cache" / "thumbs"))).expanduser().resolve()
PHOTOS_DIR = Path(os.environ.get("PHOTOAI_PHOTOS_DIR", str(BASE / "photos"))).expanduser().resolve()

COLLECTION = os.environ.get("PHOTOAI_COLLECTION", "images_openclip_vitl14_336")
# Caption embeddings written by the ingest (photoai.py): deletions clean it too.
CAPTIONS_COLLECTION = os.environ.get("PHOTOAI_CAPTIONS_COLLECTION", "captions_openclip_vitl14_336")
DEVICE = "cpu" if LITE else os.environ.get("PHOTOAI_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
THUMB_SIZE = int(os.environ.get("PHOTOAI_THUMB_SIZE", "256"))
DEFAULT_K = int(os.environ.get("PHOTOAI_DEFAULT_K", "60"))
MAX_K = int(os.environ.get("PHOTOAI_MAX_K", "200"))
MAX_CANDIDATES = int(os.environ.get("PHOTOAI_MAX_CANDIDATES", "1000"))
SQLITE_DIR = Path(os.environ.get("PHOTOAI_SQLITE_DIR", str(BASE / "db" / "sqlite"))).expanduser().resolve()
SQLITE_DB_PATH = SQLITE_DIR / "photo_ai.sqlite"

# Resized copies of photos for the viewer/slideshow (TVs and monitors don't need
# 24+ MP originals). Cached as <DISPLAY_CACHE_DIR>/<max>/<sha1>.jpg.
DISPLAY_CACHE_DIR = Path(
    os.environ.get("PHOTOAI_DISPLAY_CACHE_DIR", str(BASE / "cache" / "display"))
).expanduser().resolve()
DISPLAY_MAX = max(640, min(int(os.environ.get("PHOTOAI_DISPLAY_MAX", "3840")), 8192))

# Safety: if true, only serve images whose resolved path is under PHOTOS_DIR
RESTRICT_TO_PHOTOS_DIR = os.environ.get("PHOTOAI_RESTRICT_TO_PHOTOS_DIR", "1").strip() not in ("0", "false", "False")

# Destination folder for "Copy selected" (read-only export of original files)
SELECTED_DIR = Path(
    os.environ.get("PHOTOAI_SELECTED_DIR", str(Path.home() / "Pictures" / "PhotoAISelectedImages"))
).expanduser().resolve()

# Lite and read-only modes create nothing: the data may be a read-only copy.
if not LITE:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    DISPLAY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
if not LITE and not READ_ONLY:
    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)


logger = logging.getLogger("photoai")
logger.info(
    "PHOTOAI config | LITE=%s READ_ONLY=%s CHROMA_DIR=%s THUMB_DIR=%s DISPLAY_CACHE_DIR=%s DISPLAY_MAX=%s PHOTOS_DIR=%s SQLITE_DB=%s COLLECTION=%s DEVICE=%s THUMB_SIZE=%s DEFAULT_K=%s MAX_K=%s MAX_CANDIDATES=%s RESTRICT_TO_PHOTOS_DIR=%s",
    LITE,
    READ_ONLY,
    CHROMA_DIR,
    THUMB_DIR,
    DISPLAY_CACHE_DIR,
    DISPLAY_MAX,
    PHOTOS_DIR,
    SQLITE_DB_PATH,
    COLLECTION,
    DEVICE,
    THUMB_SIZE,
    DEFAULT_K,
    MAX_K,
    MAX_CANDIDATES,
    RESTRICT_TO_PHOTOS_DIR,
)

SEARCH_CONTEXT_TTL_SEC = 30 * 60
# Each search stores its whole result list too (for slideshows): cap memory use.
SEARCH_CONTEXT_MAX = 300
# Cap on the ids kept by all contexts together (a search over the whole archive
# stores every id); they are packed as 20-byte digests (about 20 MB in all).
SEARCH_CONTEXT_MAX_IDS = 1_000_000
SEARCH_CONTEXTS: Dict[str, Dict[str, Any]] = {}

# ---------------------------
# Model + Chroma helpers
# ---------------------------

def chroma_client(persist_dir: str):
    return chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )


def chroma_collection():
    client = chroma_client(str(CHROMA_DIR))
    return client.get_collection(COLLECTION)


def load_openclip(device: str):
    model_name = "ViT-L-14-336"
    pretrained = "openai"
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name=model_name,
        pretrained=pretrained,
        force_image_size=336,
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.to(device).eval()
    return model, preprocess, tokenizer


if LITE:
    MODEL = PREPROCESS = TOKENIZER = None
else:
    MODEL, PREPROCESS, TOKENIZER = load_openclip(DEVICE)


def embed_text(model, tokenizer, device: str, text: str) -> List[float]:
    with torch.inference_mode():
        tokens = tokenizer([text]).to(device)
        feats = model.encode_text(tokens)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.detach().cpu().float().tolist()[0]


_apply_exif_orientation = apply_exif_orientation


def load_and_orient_image(path: Path) -> Image.Image:
    """
    Load image from path and apply EXIF orientation if present.
    """
    img = Image.open(path)
    return _apply_exif_orientation(img)


def orient_image(img: Image.Image) -> Image.Image:
    """
    Apply EXIF orientation to an already-loaded image.
    Used for images loaded from bytes (e.g., uploaded files).
    """
    return _apply_exif_orientation(img)


def embed_image(model, preprocess, device: str, image: Image.Image) -> List[float]:
    with torch.inference_mode():
        im = image.convert("RGB")
        x = preprocess(im).unsqueeze(0).to(device)
        feats = model.encode_image(x)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.detach().cpu().float().tolist()[0]


def is_video_media(path: Path, mime: Optional[str] = None) -> bool:
    mime_clean = (mime or "").strip().lower() or detect_path_mime(path)
    return is_video_mime(mime_clean)


def ensure_thumb(sha1: str, img_path: Path, size: int = THUMB_SIZE, mime: Optional[str] = None) -> Optional[Path]:
    out = THUMB_DIR / f"{sha1}.jpg"
    if out.exists():
        return out
    if LITE:
        return None
    # Use ffmpeg for video files
    if is_video_media(img_path, mime):
        try:
            import subprocess
            scale_filter = f"scale={size}:{size}:force_original_aspect_ratio=decrease"
            def _run(extra_args: list) -> bool:
                result = subprocess.run(
                    ["ffmpeg", "-y"] + extra_args + [
                        "-i", str(img_path),
                        "-vframes", "1",
                        "-vf", scale_filter,
                        str(out),
                    ],
                    capture_output=True,
                    timeout=30,
                )
                return result.returncode == 0 and out.exists()
            out.parent.mkdir(parents=True, exist_ok=True)
            if _run(["-ss", "00:00:01"]) or _run([]):
                return out
        except Exception:
            pass
        return None
    try:
        im = load_and_orient_image(img_path)
        im = im.convert("RGB")
        im.thumbnail((size, size))
        out.parent.mkdir(parents=True, exist_ok=True)
        im.save(out, "JPEG", quality=85, optimize=True)
        return out
    except Exception:
        return None


def display_cache_paths(sha1: str) -> List[Path]:
    """All cached resized copies of a photo (one per requested max size)."""
    if not DISPLAY_CACHE_DIR.exists():
        return []
    return [d / f"{sha1}.jpg" for d in DISPLAY_CACHE_DIR.iterdir() if d.is_dir()]


def cached_display_copy(sha1: str, max_side: int, allow_smaller: bool = False) -> Optional[Path]:
    """
    An existing resized copy for max_side: the exact size, else the smallest
    cached larger one (so a single size, e.g. PHOTOAI_DISPLAY_MAX, serves every
    request), else with allow_smaller the largest cached smaller one.
    """
    exact = display_cache_path(DISPLAY_CACHE_DIR, sha1, max_side)
    if exact.exists():
        return exact
    try:
        sizes = sorted(int(d.name) for d in DISPLAY_CACHE_DIR.iterdir() if d.is_dir() and d.name.isdigit())
    except OSError:
        return None
    candidates = [s for s in sizes if s > max_side]
    if allow_smaller:
        candidates += [s for s in reversed(sizes) if s < max_side]
    for size in candidates:
        p = display_cache_path(DISPLAY_CACHE_DIR, sha1, size)
        if p.exists():
            return p
    return None


def ensure_display_image(sha1: str, img_path: Path, max_side: int) -> Optional[Path]:
    """
    Return a JPEG copy of the photo for max_side, EXIF-oriented, cached on disk:
    an existing copy of that size or larger (see cached_display_copy), else a new
    one whose longest side is at most max_side. Returns None if the original is
    already small enough to be served as is (or cannot be decoded). In lite mode
    only an existing copy is returned (see tools/precompute_display.py).
    """
    cached = cached_display_copy(sha1, max_side, allow_smaller=LITE)
    if cached is not None:
        return cached
    out = display_cache_path(DISPLAY_CACHE_DIR, sha1, max_side)
    if LITE:
        return None
    try:
        return out if make_display_image(img_path, out, max_side) else None
    except Exception as e:
        logger.warning("display image failed for %s: %s", sha1, e)
        return None


def lite_poster(sha1: str) -> str:
    """Video poster attribute in lite mode: the thumbnail stays visible when the
    original is not on the lite machine."""
    return f" poster='/thumb/{html_escape(sha1)}.jpg'" if LITE else ""


def display_src(sha1: str, is_video: bool = False) -> str:
    """URL used by viewer/slideshow pages: resized for photos, original for videos."""
    if is_video:
        return f"/img/{sha1}"
    return f"/img/{sha1}?max={DISPLAY_MAX}"


TV_COOKIE = "photoai_tv"
TV_UA_RE = re.compile(r"web0s|webos|smart-?tv|tizen|bravia|hbbtv|googletv|android tv|aftm|aftb|aftt|crkey|netcast", re.I)


def tv_mode_for(request: Request, tv: str = "") -> tuple[bool, Optional[str]]:
    """
    Decide whether to render the TV-friendly layout.
    Order: explicit ?tv=1/0 (also remembered in a cookie), then the cookie, then
    the browser User-Agent (LG webOS, Samsung Tizen, Android TV, ...).
    Returns (is_tv, cookie_value_to_set_or_None).
    """
    v = (tv or "").strip().lower()
    if v in ("1", "true", "on", "yes"):
        return True, "1"
    if v in ("0", "false", "off", "no"):
        return False, "0"
    if v == "auto":
        return bool(TV_UA_RE.search(request.headers.get("user-agent", ""))), ""
    c = request.cookies.get(TV_COOKIE, "")
    if c in ("1", "0"):
        return c == "1", None
    return bool(TV_UA_RE.search(request.headers.get("user-agent", ""))), None


def html_page(content: str, cookie_value: Optional[str]) -> HTMLResponse:
    resp = HTMLResponse(content)
    if cookie_value == "":
        resp.delete_cookie(TV_COOKIE)
    elif cookie_value is not None:
        resp.set_cookie(TV_COOKIE, cookie_value, max_age=5 * 365 * 24 * 3600, samesite="lax")
    return resp


def html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
         .replace("<", "&lt;")
         .replace(">", "&gt;")
         .replace('"', "&quot;")
    )


def within_photos_dir(p: Path) -> bool:
    try:
        p_res = p.resolve()
        root = PHOTOS_DIR.resolve()
        return root == p_res or root in p_res.parents
    except Exception:
        return False


def pick_image_path(meta: Dict[str, Any]) -> Optional[Path]:
    """
    Prefer relpath if present (portable). Fallback to absolute path.
    Both are resolved relative to PHOTOS_DIR when needed.
    """
    # Try relative path first (more portable)
    rel = meta.get("relpath")
    if rel:
        p = (PHOTOS_DIR / rel).expanduser()
        return p
    
    # Fallback to absolute path
    abs_path = meta.get("path")
    if abs_path:
        p = Path(abs_path).expanduser()
        # If it's already absolute, use it directly
        if p.is_absolute():
            return p
        # Otherwise treat as relative to PHOTOS_DIR
        return PHOTOS_DIR / abs_path
    
    return None


def sqlite_connect() -> sqlite3.Connection:
    if READ_ONLY:
        con = sqlite3.connect(f"{SQLITE_DB_PATH.as_uri()}?mode=ro", uri=True)
    else:
        con = sqlite3.connect(str(SQLITE_DB_PATH))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON;")
    return con


def parse_date_to_epoch(date_str: str, end_of_day: bool = False) -> Optional[int]:
    s = (date_str or "").strip()
    if not s:
        return None
    try:
        dt = datetime.strptime(s, "%Y-%m-%d")
    except ValueError:
        return None
    if end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59)
    dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def fetch_images_filtered(
    candidate_ids: Optional[List[str]],
    folder: str,
    mime: str,
    country_code: str,
    region: str,
    city: str,
    date_from: str,
    date_to: str,
    has_caption_en: bool,
    only_complete: bool,
    text_query: str = "",
    ids_only_order: str = "",
) -> List[Any]:
    """
    Rows of the images matching the filters, in no particular order. With
    ids_only_order ("date_asc" or "date_desc") only the sha1 strings, sorted by
    SQLite like the date sorts of search_html: far less memory than every row.
    """
    if not SQLITE_DB_PATH.exists():
        return []

    where = []
    params: List[Any] = []

    # Text search without a model (lite mode): every word must appear in the
    # Italian caption (FTS, word prefix, accents ignored), the English caption
    # or a tag.
    terms = text_query_terms(text_query)
    if terms:
        con = sqlite_connect()
        try:
            has_fts = sqlite_table_exists(con, "captions_fts")
        finally:
            con.close()
        for term in terms:
            like = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            # IN (SELECT ...) scans tags and captions once instead of looking
            # them up for every image: about 3x faster on a large archive.
            # An ASCII word is first matched against the raw JSON (cheap, and
            # like lower() LIKE only ASCII-case-insensitive), so json_extract
            # runs only on candidate rows (non-ASCII may be escaped as \uXXXX there).
            en_prefilter = "params_json LIKE ? ESCAPE '\\' AND " if term.isascii() else ""
            alternatives = [
                "i.sha1 IN (SELECT sha1 FROM tags WHERE lower(tag) LIKE ? ESCAPE '\\')",
                f"i.sha1 IN (SELECT sha1 FROM captions WHERE {en_prefilter}"
                "lower(ifnull(json_extract(params_json, '$.caption_en'), '')) LIKE ? ESCAPE '\\')",
            ]
            term_params: List[Any] = [f"{like}%"] + ([f"%{like}%"] if en_prefilter else []) + [f"%{like}%"]
            if has_fts:
                alternatives.insert(0, "i.sha1 IN (SELECT sha1 FROM captions_fts WHERE captions_fts MATCH ?)")
                term_params.insert(0, '"' + term.replace('"', '""') + '"*')
            else:
                alternatives.append("i.sha1 IN (SELECT sha1 FROM captions WHERE lower(caption) LIKE ? ESCAPE '\\')")
                term_params.append(f"%{like}%")
            where.append("(" + " OR ".join(alternatives) + ")")
            params.extend(term_params)

    if candidate_ids is not None:
        if not candidate_ids:
            return []
        placeholders = ",".join(["?"] * len(candidate_ids))
        where.append(f"i.sha1 IN ({placeholders})")
        params.extend(candidate_ids)

    folder_clean = (folder or "").strip()
    if folder_clean:
        where.append("i.path LIKE ?")
        params.append(f"%{folder_clean}%")

    mime_clean = (mime or "").strip().lower()
    if mime_clean:
        where.append("lower(ifnull(i.mime,'')) = ?")
        params.append(mime_clean)

    cc = (country_code or "").strip().upper()
    if cc:
        where.append("upper(ifnull(i.country_code,'')) = ?")
        params.append(cc)

    region_clean = (region or "").strip()
    if region_clean:
        where.append("lower(ifnull(i.region,'')) LIKE lower(?)")
        params.append(f"%{region_clean}%")

    city_clean = (city or "").strip()
    if city_clean:
        where.append("lower(ifnull(i.city,'')) LIKE lower(?)")
        params.append(f"%{city_clean}%")

    ts_from = parse_date_to_epoch(date_from, end_of_day=False)
    ts_to = parse_date_to_epoch(date_to, end_of_day=True)
    if ts_from is not None:
        where.append("i.taken_at >= ?")
        params.append(ts_from)
    if ts_to is not None:
        where.append("i.taken_at <= ?")
        params.append(ts_to)

    if has_caption_en:
        where.append(
            "EXISTS ("
            "SELECT 1 FROM captions c "
            "WHERE c.sha1 = i.sha1 "
            "AND json_extract(c.params_json, '$.caption_en') IS NOT NULL "
            "AND trim(json_extract(c.params_json, '$.caption_en')) <> ''"
            ")"
        )

    if only_complete:
        where.append("i.taken_at IS NOT NULL")
        where.append("i.gps_lat IS NOT NULL AND i.gps_lon IS NOT NULL")
        where.append("i.country_code IS NOT NULL AND trim(i.country_code) <> ''")
        where.append("i.city IS NOT NULL AND trim(i.city) <> ''")
        where.append("i.place_name IS NOT NULL AND trim(i.place_name) <> ''")

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""

    sql = f"""
        SELECT
          i.sha1,
          i.path,
          i.mime,
          i.w,
          i.h,
          i.mtime,
          i.taken_at,
          i.gps_lat,
          i.gps_lon,
          i.country,
          i.country_code,
          i.region,
          i.city,
          i.place_name,
          i.location_source
        FROM images i
        {where_sql}
    """

    if ids_only_order:
        direction = "DESC" if ids_only_order == "date_desc" else "ASC"
        sql = (
            f"SELECT i.sha1 FROM images i {where_sql} "
            f"ORDER BY (i.taken_at IS NULL) ASC, i.taken_at {direction}, i.path ASC"
        )
        con = sqlite_connect()
        try:
            return [r[0] for r in con.execute(sql, tuple(params))]
        finally:
            con.close()

    con = sqlite_connect()
    try:
        return con.execute(sql, tuple(params)).fetchall()
    finally:
        con.close()


def text_query_terms(text: str) -> List[str]:
    """Lower-case words of a text query (at most 8, at least 2 characters each)."""
    return [w for w in re.findall(r"\w+", (text or "").lower()) if len(w) >= 2][:8]


def resolve_image_path_from_rel(rel_path: Optional[str]) -> Optional[Path]:
    rel = (rel_path or "").strip()
    if not rel:
        return None
    p = (PHOTOS_DIR / rel).expanduser()
    return p


def fetch_distinct_mimes() -> List[str]:
    db_mimes: set[str] = set()
    if SQLITE_DB_PATH.exists():
        con = sqlite_connect()
        try:
            rows = con.execute(
                """
                SELECT DISTINCT trim(mime) AS mime
                FROM images
                WHERE mime IS NOT NULL AND trim(mime) <> ''
                ORDER BY lower(trim(mime)) ASC
                """
            ).fetchall()
            db_mimes = {
                str(r["mime"]).strip().lower()
                for r in rows
                if r["mime"] and str(r["mime"]).strip().lower() in SUPPORTED_MIME_TYPES
            }
        finally:
            con.close()
    # Frontend and backend use the same supported MIME list.
    all_mimes = db_mimes | SUPPORTED_MIME_TYPES
    return sorted(all_mimes, key=str.lower)


def get_photo_detail(sha1: str) -> Optional[Dict[str, Any]]:
    if not SQLITE_DB_PATH.exists():
        return None

    con = sqlite_connect()
    try:
        image_row = con.execute(
            """
            SELECT *
            FROM images
            WHERE sha1 = ?
            LIMIT 1
            """,
            (sha1,),
        ).fetchone()
        if not image_row:
            return None

        caption_row = con.execute(
            """
            SELECT caption, lang, model, params_json, created_at, updated_at
            FROM captions
            WHERE sha1 = ?
            LIMIT 1
            """,
            (sha1,),
        ).fetchone()

        tags_rows = con.execute(
            """
            SELECT tag, score, source
            FROM tags
            WHERE sha1 = ?
            ORDER BY score DESC, tag ASC
            """,
            (sha1,),
        ).fetchall()

        jobs_rows = con.execute(
            """
            SELECT step, status, detail, updated_at
            FROM jobs
            WHERE sha1 = ?
            ORDER BY step ASC, updated_at DESC
            """,
            (sha1,),
        ).fetchall()

        nav_row = global_nav(sha1)

        return {
            "image": image_row,
            "caption": caption_row,
            "tags": tags_rows,
            "jobs": jobs_rows,
            "prev_sha1": nav_row["prev_sha1"] if nav_row else None,
            "next_sha1": nav_row["next_sha1"] if nav_row else None,
            "first_sha1": nav_row["first_sha1"] if nav_row else None,
            "last_sha1": nav_row["last_sha1"] if nav_row else None,
        }
    finally:
        con.close()


def format_epoch_local(ts: Any) -> str:
    if isinstance(ts, (int, float)):
        return time.strftime("%d/%m/%Y %H:%M:%S", time.localtime(ts))
    return "-"


def _fmt_duration(seconds: Any) -> str:
    """Format a duration in seconds to mm:ss or h:mm:ss."""
    if seconds is None:
        return "-"
    try:
        total = int(float(seconds))
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        if h:
            return f"{h}:{m:02d}:{s:02d}"
        return f"{m}:{s:02d}"
    except Exception:
        return "-"


def store_search_context(ids: List[str], full: Optional[str] = None) -> str:
    """
    Store an ordered list of ids and return its token. `full` optionally links a
    page-sized context to the context holding the whole (unpaginated) result,
    used to start a slideshow from the viewer over the entire search.
    """
    now = time.time()
    expired = [k for k, v in SEARCH_CONTEXTS.items() if now - float(v.get("created_at", 0)) > SEARCH_CONTEXT_TTL_SEC]
    for k in expired:
        SEARCH_CONTEXTS.pop(k, None)
    while len(SEARCH_CONTEXTS) >= SEARCH_CONTEXT_MAX:
        SEARCH_CONTEXTS.pop(next(iter(SEARCH_CONTEXTS)), None)  # oldest first
    stored = sum(context_size(v) for v in SEARCH_CONTEXTS.values())
    while SEARCH_CONTEXTS and stored + len(ids) > SEARCH_CONTEXT_MAX_IDS:
        stored -= context_size(SEARCH_CONTEXTS.pop(next(iter(SEARCH_CONTEXTS))))

    token = uuid.uuid4().hex
    SEARCH_CONTEXTS[token] = {"created_at": now}
    set_context_ids(SEARCH_CONTEXTS[token], ids)
    if full:
        SEARCH_CONTEXTS[token]["full"] = full
    return token


def set_context_ids(item: Dict[str, Any], ids: List[str]) -> None:
    """Store ids in a context packed as 20-byte digests (about a fifth of the
    memory of a list of strings); as a list if they are not all hex sha1."""
    item.pop("ids", None)
    item.pop("packed", None)
    try:
        if all(len(x) == 40 for x in ids):
            item["packed"] = bytes.fromhex("".join(ids))
            return
    except (TypeError, ValueError):
        pass
    item["ids"] = list(ids)


def context_ids(item: Dict[str, Any]) -> Optional[List[str]]:
    packed = item.get("packed")
    if isinstance(packed, bytes):
        h = packed.hex()
        return [h[i:i + 40] for i in range(0, len(h), 40)]
    ids = item.get("ids")
    return [str(x) for x in ids] if isinstance(ids, list) else None


def context_size(item: Dict[str, Any]) -> int:
    packed = item.get("packed")
    if isinstance(packed, bytes):
        return len(packed) // 20
    ids = item.get("ids")
    return len(ids) if isinstance(ids, list) else 0


def full_context_token(token: str) -> str:
    """Token of the whole-result context linked to a page context (or the token itself)."""
    item = SEARCH_CONTEXTS.get((token or "").strip()) or {}
    full = str(item.get("full") or "")
    if full and load_search_context(full) is not None:
        return full
    return token if load_search_context(token) is not None else ""


def load_search_context(token: str) -> Optional[List[str]]:
    t = (token or "").strip()
    if not t:
        return None
    item = SEARCH_CONTEXTS.get(t)
    if not item:
        return None

    now = time.time()
    created = float(item.get("created_at", 0))
    if now - created > SEARCH_CONTEXT_TTL_SEC:
        SEARCH_CONTEXTS.pop(t, None)
        return None

    return context_ids(item)


def all_ids_in_date_order() -> List[str]:
    """Whole archive in the same order used by the detail/viewer fallback navigation."""
    if not SQLITE_DB_PATH.exists():
        return []
    con = sqlite_connect()
    try:
        rows = con.execute(
            "SELECT sha1 FROM images ORDER BY (taken_at IS NULL) ASC, taken_at ASC, path ASC"
        ).fetchall()
        return [r["sha1"] for r in rows]
    finally:
        con.close()


# The whole archive in date order, packed as 20-byte digests (about 2 MB for
# 100k photos), for the detail/viewer navigation without a search context.
# Rebuilt when the database or its WAL file changes.
_GLOBAL_ORDER: Dict[str, Any] = {"key": None, "packed": b""}


def global_order() -> bytes:
    key = []
    for f in (SQLITE_DB_PATH, SQLITE_DB_PATH.with_name(SQLITE_DB_PATH.name + "-wal")):
        try:
            st = f.stat()
            key.append((st.st_mtime_ns, st.st_size))
        except OSError:
            key.append(None)
    if _GLOBAL_ORDER["key"] != key:
        _GLOBAL_ORDER["packed"] = bytes.fromhex("".join(all_ids_in_date_order()))
        _GLOBAL_ORDER["key"] = key
    return _GLOBAL_ORDER["packed"]


def global_nav(sha1: str) -> Optional[Dict[str, Optional[str]]]:
    """prev/next/first/last of sha1 in the global date order."""
    try:
        packed = global_order()
        digest = bytes.fromhex(sha1)
    except (OSError, ValueError):
        return None
    if len(digest) != 20:
        return None
    i = packed.find(digest)
    while i >= 0 and i % 20:
        i = packed.find(digest, i + 1)
    if i < 0:
        return None
    n, k = len(packed) // 20, i // 20
    at = lambda j: packed[j * 20:(j + 1) * 20].hex()  # noqa: E731
    return {
        "prev_sha1": at(k - 1) if k > 0 else None,
        "next_sha1": at(k + 1) if k < n - 1 else None,
        "first_sha1": at(0),
        "last_sha1": at(n - 1),
    }


def fetch_slideshow_items(ids: List[str]) -> List[List[Any]]:
    """
    Compact per-item data for the slideshow page, preserving the order of `ids`:
    [sha1, is_video (0/1), date label, place label]. Unknown ids are dropped.
    """
    if not ids or not SQLITE_DB_PATH.exists():
        return []
    info: Dict[str, List[Any]] = {}
    con = sqlite_connect()
    try:
        chunk = 900  # stay below SQLite's bound-parameter limit
        for i in range(0, len(ids), chunk):
            part = ids[i:i + chunk]
            placeholders = ",".join(["?"] * len(part))
            rows = con.execute(
                f"SELECT sha1, path, mime, taken_at, place_name, city, country "
                f"FROM images WHERE sha1 IN ({placeholders})",
                tuple(part),
            ).fetchall()
            for r in rows:
                is_vid = is_video_media(Path(str(r["path"] or "")), str(r["mime"] or "").lower())
                ts = r["taken_at"]
                # Same date formatting as the grid cards.
                date_label = time.strftime("%d/%m/%Y", time.gmtime(ts)) if isinstance(ts, (int, float)) else ""
                place = str(r["place_name"] or "").strip()
                if not place:
                    place = ", ".join(x for x in (str(r["city"] or "").strip(), str(r["country"] or "").strip()) if x)
                info[r["sha1"]] = [r["sha1"], 1 if is_vid else 0, date_label, place]
    finally:
        con.close()
    return [info[sid] for sid in ids if sid in info]


def fetch_mimes(ids: List[str]) -> Dict[str, bool]:
    """sha1 -> is_video for a handful of ids (viewer preloading)."""
    ids = [i for i in ids if i]
    if not ids or not SQLITE_DB_PATH.exists():
        return {}
    con = sqlite_connect()
    try:
        placeholders = ",".join(["?"] * len(ids))
        rows = con.execute(
            f"SELECT sha1, path, mime FROM images WHERE sha1 IN ({placeholders})", tuple(ids)
        ).fetchall()
        return {
            r["sha1"]: is_video_media(Path(str(r["path"] or "")), str(r["mime"] or "").lower())
            for r in rows
        }
    finally:
        con.close()


def safe_local_href(href: str, default: str = "/") -> str:
    """Only allow same-site relative URLs (avoid open redirects via ?back=)."""
    h = (href or "").strip()
    if h.startswith("/") and not h.startswith("//") and "\\" not in h:
        return h
    return default


def sqlite_table_exists(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=? LIMIT 1",
        (name,),
    ).fetchone()
    return row is not None


def purge_context_ids(ids_to_remove: List[str]) -> None:
    if not ids_to_remove:
        return
    removed = set(ids_to_remove)
    for key in list(SEARCH_CONTEXTS.keys()):
        item = SEARCH_CONTEXTS.get(key) or {}
        ids = context_ids(item)
        if ids is None:
            continue
        new_ids = [sid for sid in ids if sid not in removed]
        if not new_ids:
            SEARCH_CONTEXTS.pop(key, None)
        elif len(new_ids) != len(ids):
            set_context_ids(item, new_ids)


def delete_images_everywhere(ids: List[str]) -> Dict[str, Any]:
    ordered_ids: List[str] = []
    seen = set()
    for raw in ids:
        sid = str(raw or "").strip()
        if not sid or sid in seen:
            continue
        seen.add(sid)
        ordered_ids.append(sid)

    if not ordered_ids:
        return {
            "requested": 0,
            "deleted_db": 0,
            "deleted_chroma": 0,
            "deleted_files": 0,
            "missing_files": 0,
            "deleted_thumbs": 0,
            "missing_thumbs": 0,
            "file_delete_errors": 0,
            "thumb_delete_errors": 0,
        }

    file_paths_by_id: Dict[str, Optional[Path]] = {}
    db_rows_found = 0

    con = sqlite_connect()
    try:
        placeholders = ",".join(["?"] * len(ordered_ids))
        rows = con.execute(
            f"SELECT sha1, path FROM images WHERE sha1 IN ({placeholders})",
            tuple(ordered_ids),
        ).fetchall()
        db_rows_found = len(rows)
        for row in rows:
            file_paths_by_id[row["sha1"]] = resolve_image_path_from_rel(row["path"])

        deleted_files = 0
        missing_files = 0
        file_delete_errors = 0
        deleted_thumbs = 0
        missing_thumbs = 0
        thumb_delete_errors = 0

        for sid in ordered_ids:
            p = file_paths_by_id.get(sid)
            if p is None:
                missing_files += 1
            else:
                try:
                    p_res = p.resolve()
                    if not within_photos_dir(p_res):
                        file_delete_errors += 1
                    elif p_res.exists():
                        p_res.unlink()
                        deleted_files += 1
                    else:
                        missing_files += 1
                except Exception:
                    file_delete_errors += 1

            thumb = THUMB_DIR / f"{sid}.jpg"
            try:
                if thumb.exists():
                    thumb.unlink()
                    deleted_thumbs += 1
                else:
                    missing_thumbs += 1
            except Exception:
                thumb_delete_errors += 1

            for display_copy in display_cache_paths(sid):
                try:
                    display_copy.unlink(missing_ok=True)
                except Exception:
                    pass

        if sqlite_table_exists(con, "captions_fts"):
            con.execute(
                f"DELETE FROM captions_fts WHERE sha1 IN ({placeholders})",
                tuple(ordered_ids),
            )

        con.execute(
            f"DELETE FROM captions WHERE sha1 IN ({placeholders})",
            tuple(ordered_ids),
        )
        con.execute(
            f"DELETE FROM tags WHERE sha1 IN ({placeholders})",
            tuple(ordered_ids),
        )
        con.execute(
            f"DELETE FROM jobs WHERE sha1 IN ({placeholders})",
            tuple(ordered_ids),
        )
        cur = con.execute(
            f"DELETE FROM images WHERE sha1 IN ({placeholders})",
            tuple(ordered_ids),
        )
        deleted_db = cur.rowcount if cur.rowcount is not None else 0
        con.commit()
    finally:
        con.close()

    deleted_chroma = 0
    chroma_error = None
    if LITE:
        chroma_error = "lite mode: Chroma not updated"
    else:
        try:
            col = chroma_collection()
            col.delete(ids=ordered_ids)
            deleted_chroma = len(ordered_ids)
        except Exception as e:
            chroma_error = str(e)
        # Caption embeddings: missing collection or ids are not an error.
        if CAPTIONS_COLLECTION.strip():
            try:
                chroma_client(str(CHROMA_DIR)).get_collection(CAPTIONS_COLLECTION).delete(ids=ordered_ids)
            except Exception as e:
                logger.warning("caption embeddings not deleted: %s", e)

    purge_context_ids(ordered_ids)

    out = {
        "requested": len(ordered_ids),
        "db_rows_found": db_rows_found,
        "deleted_db": deleted_db,
        "deleted_chroma": deleted_chroma,
        "deleted_files": deleted_files,
        "missing_files": missing_files,
        "deleted_thumbs": deleted_thumbs,
        "missing_thumbs": missing_thumbs,
        "file_delete_errors": file_delete_errors,
        "thumb_delete_errors": thumb_delete_errors,
    }
    if chroma_error:
        out["chroma_error"] = chroma_error
    return out


def _is_within(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def _file_sha1(p: Path) -> str:
    h = hashlib.sha1()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_images_to_selected_dir(ids: List[str]) -> Dict[str, Any]:
    """
    Copy the original files of the given sha1s into SELECTED_DIR.

    Strictly read-only towards the archive: SQLite is opened with mode=ro,
    sources are only read, and nothing is written to PHOTOS_DIR, the DB,
    Chroma or the thumbnail cache.
    """
    ordered_ids: List[str] = []
    seen = set()
    for raw in ids:
        sid = str(raw or "").strip().lower()
        if re.fullmatch(r"[0-9a-f]{40}", sid) and sid not in seen:
            seen.add(sid)
            ordered_ids.append(sid)

    dest_dir = SELECTED_DIR
    for protected in (PHOTOS_DIR, SQLITE_DIR, CHROMA_DIR, THUMB_DIR):
        if _is_within(dest_dir, protected) or _is_within(protected, dest_dir):
            raise HTTPException(400, f"PHOTOAI_SELECTED_DIR must be outside the archive ({protected})")

    out: Dict[str, Any] = {
        "dest_dir": str(dest_dir),
        "requested": len(ordered_ids),
        "copied": 0,
        "already_present": 0,
        "missing": 0,
        "errors": 0,
        "files": [],
    }
    if not ordered_ids:
        return out

    con = sqlite3.connect(f"{SQLITE_DB_PATH.as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        placeholders = ",".join(["?"] * len(ordered_ids))
        rows = con.execute(
            f"SELECT sha1, path FROM images WHERE sha1 IN ({placeholders})",
            tuple(ordered_ids),
        ).fetchall()
    finally:
        con.close()
    path_by_id = {r["sha1"]: r["path"] for r in rows}

    dest_dir.mkdir(parents=True, exist_ok=True)

    for sid in ordered_ids:
        src = resolve_image_path_from_rel(path_by_id.get(sid))
        if src is None or not src.is_file() or not within_photos_dir(src):
            out["missing"] += 1
            continue
        src = src.resolve()

        # Keep the original filename; on a name clash with a different file,
        # append the short sha1 so nothing in the destination is overwritten.
        candidates = [
            dest_dir / src.name,
            dest_dir / f"{src.stem}_{sid[:8]}{src.suffix}",
        ]
        target: Optional[Path] = None
        already = False
        try:
            for cand in candidates:
                if not cand.exists():
                    target = cand
                    break
                if cand.is_file() and _file_sha1(cand) == sid:
                    already = True
                    break
            if already:
                out["already_present"] += 1
                out["files"].append({"sha1": sid, "name": cand.name, "status": "already_present"})
                continue
            if target is None:
                out["errors"] += 1
                out["files"].append({"sha1": sid, "name": src.name, "status": "name_conflict"})
                continue

            tmp = target.with_name(f".{target.name}.part")
            shutil.copy2(src, tmp)
            os.replace(tmp, target)
            out["copied"] += 1
            out["files"].append({"sha1": sid, "name": target.name, "status": "copied"})
        except Exception as e:
            logger.warning("copy to selected dir failed for %s: %s", sid, e)
            out["errors"] += 1
            out["files"].append({"sha1": sid, "name": src.name, "status": "error"})

    return out


# ---------------------------
# App
# ---------------------------

app = FastAPI(title="photo_ai search", version="0.1")


@app.get("/", response_class=HTMLResponse)
def index(request: Request, tv: str = Query(default="", min_length=0)):
    is_tv, tv_cookie = tv_mode_for(request, tv)
    mime_options = fetch_distinct_mimes()
    mime_options_html = "".join(
        f"<option value=\"{html_escape(m)}\">{html_escape(m)}</option>"
        for m in mime_options
    )
    if LITE:
        q_placeholder = "Search captions and tags: 'mare', 'cane', 'beach'…"
        semantic_option_html = ""
        mode_chip_html = f'<span class="chip" title="No AI models{", read-only" if READ_ONLY else ""}"><span class="dot"></span>lite{" · read-only" if READ_ONLY else ""}</span>'
    else:
        q_placeholder = "Describe what you are looking for: 'sunset on the sea', 'dog in the mountains'…"
        semantic_option_html = '<option value="semantic">Relevance</option>'
        mode_chip_html = f'<span class="chip" title="Chroma: {html_escape(str(CHROMA_DIR))}"><span class="dot"></span>{html_escape(COLLECTION)}</span>'
    hide_if_read_only = ' style="display:none"' if READ_ONLY else ""

    return html_page(f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Photo AI Search</title>
  <script src="https://unpkg.com/htmx.org@1.9.12"></script>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/flatpickr/dist/flatpickr.min.css" />
  <script src="https://cdn.jsdelivr.net/npm/flatpickr"></script>
  <script src="https://cdn.jsdelivr.net/npm/flatpickr/dist/l10n/it.js"></script>
  <style>
    :root {{
      --bg: #f5f6fb;
      --bg-glow-1: rgba(124, 92, 255, .16);
      --bg-glow-2: rgba(255, 106, 150, .12);
      --surface: #ffffff;
      --surface-2: #f0f2f9;
      --text: #191b2a;
      --muted: #6a7088;
      --border: #e2e5f0;
      --accent: #6c5cff;
      --accent-2: #ff6a96;
      --accent-soft: rgba(108, 92, 255, .12);
      --ok: #16a36d;
      --danger: #e5484d;
      --danger-soft: rgba(229, 72, 77, .10);
      --shadow: 0 1px 2px rgba(20, 22, 45, .05), 0 10px 30px rgba(20, 22, 45, .07);
      --shadow-lift: 0 4px 10px rgba(20, 22, 45, .10), 0 18px 40px rgba(20, 22, 45, .14);
      --radius: 16px;
      color-scheme: light;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0d0f17;
        --bg-glow-1: rgba(124, 92, 255, .22);
        --bg-glow-2: rgba(255, 106, 150, .12);
        --surface: #161925;
        --surface-2: #1e2231;
        --text: #e9ebf5;
        --muted: #949bb3;
        --border: #2a2f42;
        --accent: #8d80ff;
        --accent-2: #ff7aa2;
        --accent-soft: rgba(141, 128, 255, .16);
        --ok: #34c88a;
        --danger: #ff6369;
        --danger-soft: rgba(255, 99, 105, .14);
        --shadow: 0 1px 2px rgba(0, 0, 0, .3), 0 10px 30px rgba(0, 0, 0, .25);
        --shadow-lift: 0 4px 10px rgba(0, 0, 0, .35), 0 18px 40px rgba(0, 0, 0, .45);
        color-scheme: dark;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      color: var(--text);
      background:
        radial-gradient(900px 500px at 10% -10%, var(--bg-glow-1), transparent 60%),
        radial-gradient(800px 500px at 100% 0%, var(--bg-glow-2), transparent 60%),
        var(--bg);
      background-attachment: fixed;
      min-height: 100vh;
    }}
    .wrap {{ max-width: 1440px; margin: 0 auto; padding: 28px 20px 120px; }}

    /* Header */
    header.hero {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin-bottom: 22px; }}
    .brand {{ display: flex; align-items: center; gap: 14px; }}
    .logo {{
      width: 48px; height: 48px; border-radius: 14px; display: grid; place-items: center;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      box-shadow: 0 8px 22px var(--accent-soft); color: #fff;
    }}
    h1 {{
      margin: 0; font-size: clamp(24px, 3vw, 32px); letter-spacing: -.02em; font-weight: 800;
      background: linear-gradient(90deg, var(--accent), var(--accent-2));
      -webkit-background-clip: text; background-clip: text; color: transparent;
    }}
    .tagline {{ color: var(--muted); font-size: 13px; margin-top: 2px; }}
    .chip {{
      display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted);
      background: var(--surface); border: 1px solid var(--border); padding: 6px 12px; border-radius: 999px;
    }}
    .dot {{ width: 8px; height: 8px; border-radius: 50%; background: var(--ok); box-shadow: 0 0 0 3px rgba(22,163,109,.18); }}

    /* Panels */
    .panel {{ background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); box-shadow: var(--shadow); padding: 18px; }}
    .panel + .panel {{ margin-top: 16px; }}

    /* Search bar */
    .searchbar {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: stretch; }}
    .search-input {{ position: relative; flex: 1 1 420px; }}
    .search-input svg {{ position: absolute; left: 16px; top: 50%; transform: translateY(-50%); color: var(--muted); pointer-events: none; }}
    #q {{
      width: 100%; font-size: 16px; padding: 15px 16px 15px 48px; border-radius: 14px;
      border: 1.5px solid var(--border); background: var(--surface-2); color: var(--text);
      transition: border-color .15s, box-shadow .15s, background .15s;
    }}
    #q:focus {{ outline: none; border-color: var(--accent); background: var(--surface); box-shadow: 0 0 0 4px var(--accent-soft); }}

    input[type="text"], input[type="number"], select {{
      font: inherit; font-size: 14px; padding: 10px 12px; border-radius: 10px;
      border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
      transition: border-color .15s, box-shadow .15s;
    }}
    input[type="text"]:focus, input[type="number"]:focus, select:focus {{
      outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft);
    }}
    input[type="number"] {{ width: 90px; }}
    .field {{ display: flex; flex-direction: column; gap: 5px; min-width: 0; }}
    .field > span {{ font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }}
    .field input, .field select {{ width: 100%; }}
    .inline-fields {{ display: flex; gap: 10px; align-items: end; }}

    details.filters {{ margin-top: 14px; }}
    details.filters > summary {{
      cursor: pointer; list-style: none; display: inline-flex; align-items: center; gap: 8px;
      font-size: 13px; font-weight: 600; color: var(--accent); user-select: none;
    }}
    details.filters > summary::-webkit-details-marker {{ display: none; }}
    details.filters > summary .chev {{ transition: transform .2s; }}
    details.filters[open] > summary .chev {{ transform: rotate(90deg); }}
    .filter-grid {{
      display: grid; gap: 12px; margin-top: 14px;
      grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
    }}
    .toggles {{ display: flex; gap: 16px; flex-wrap: wrap; align-items: center; margin-top: 12px; font-size: 14px; }}
    .toggles label {{ display: inline-flex; align-items: center; gap: 8px; cursor: pointer; }}
    input[type="checkbox"] {{ accent-color: var(--accent); width: 16px; height: 16px; }}

    /* Buttons */
    .btn {{
      font: inherit; font-size: 14px; font-weight: 600; display: inline-flex; align-items: center; gap: 8px;
      padding: 9px 16px; border-radius: 10px; border: 1px solid var(--border);
      background: var(--surface); color: var(--text); cursor: pointer;
      transition: transform .08s, background .15s, border-color .15s, box-shadow .15s;
    }}
    .btn:hover:not(:disabled) {{ border-color: var(--accent); }}
    .btn:active:not(:disabled) {{ transform: translateY(1px); }}
    .btn:disabled {{ opacity: .45; cursor: not-allowed; }}
    .btn-primary {{ border: none; color: #fff; background: linear-gradient(135deg, var(--accent), var(--accent-2)); box-shadow: 0 6px 18px var(--accent-soft); }}
    .btn-primary:hover:not(:disabled) {{ filter: brightness(1.07); }}
    .btn-danger {{ color: var(--danger); background: var(--danger-soft); border-color: transparent; }}
    .btn-danger:hover:not(:disabled) {{ border-color: var(--danger); }}
    .btn-ghost {{ background: transparent; border-color: transparent; color: var(--muted); }}
    .btn-solid-danger {{ border: none; background: var(--danger); color: #fff; }}

    /* Results */
    /* Results bar: info on the left, navigation centered (same layout top and bottom) */
    /* No scroll anchoring on the results: when a page replaces another, Chrome
       would pick a new anchor in the new content and jump to the bottom. */
    #results {{ overflow-anchor: none; }}
    .results-head {{ display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 12px; margin: 22px 2px 14px; }}
    .results-foot {{ margin: 24px 2px 8px; }}
    .results-count {{ font-size: 14px; color: var(--muted); white-space: nowrap; }}
    .results-count b {{ color: var(--text); }}
    .pager {{ display: flex; gap: 6px; align-items: center; justify-content: center; flex-wrap: wrap; }}
    .pager .btn {{ padding: 8px 12px; }}
    .pager .btn-icon {{ min-width: 44px; justify-content: center; font-variant-numeric: tabular-nums; }}
    .pager-pos {{ font-size: 13px; font-weight: 600; color: var(--muted); padding: 0 6px; font-variant-numeric: tabular-nums; }}
    @media (max-width: 900px) {{
      .results-head {{ grid-template-columns: 1fr; justify-items: center; }}
      .results-head > span:empty {{ display: none; }}
    }}
    .empty {{ text-align: center; color: var(--muted); padding: 48px 16px; border: 1.5px dashed var(--border); border-radius: var(--radius); margin-top: 22px; }}
    /* Justified layout: same height per row, width proportional to the real aspect ratio (--r) */
    .grid {{ --row-h: 210px; display: flex; flex-wrap: wrap; gap: 16px; }}
    .grid::after {{ content: ""; flex: 10000 1 0px; }}
    .card {{
      flex: var(--r, 1) 1 calc(var(--r, 1) * var(--row-h)); min-width: 0;
      position: relative; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
      overflow: hidden; box-shadow: var(--shadow); transition: transform .18s ease, box-shadow .18s ease, border-color .18s;
    }}
    .card:hover {{ transform: translateY(-3px); box-shadow: var(--shadow-lift); }}
    .card.selected {{ border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft), var(--shadow-lift); }}
    .card.focused {{ animation: focus-pulse 2.2s ease-out; }}
    @keyframes focus-pulse {{
      0%, 35% {{ box-shadow: 0 0 0 4px var(--accent), var(--shadow-lift); }}
      100% {{ box-shadow: 0 0 0 0 transparent, var(--shadow); }}
    }}
    .thumb-wrap {{ position: relative; aspect-ratio: var(--r, 1); background: var(--surface-2); overflow: hidden; }}
    .thumb-wrap a {{ display: block; width: 100%; height: 100%; }}
    .thumb {{ width: 100%; height: 100%; object-fit: cover; display: block; transition: transform .35s ease; }}
    .card:hover .thumb {{ transform: scale(1.04); }}
    .thumb-video {{ display: grid; place-items: center; background: linear-gradient(135deg, #22263a, #0d0f17); color: #fff; font-size: 2.2rem; }}
    .badge-video {{
      position: absolute; right: 10px; bottom: 10px; font-size: 11px; font-weight: 700; letter-spacing: .05em;
      background: rgba(0,0,0,.62); color: #fff; padding: 4px 8px; border-radius: 999px; pointer-events: none;
    }}
    .pick {{ position: absolute; top: 10px; left: 10px; z-index: 2; cursor: pointer; }}
    .pick input {{ position: absolute; opacity: 0; pointer-events: none; }}
    .pick-mark {{
      width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center;
      background: rgba(255,255,255,.88); border: 2px solid rgba(0,0,0,.15); color: transparent;
      box-shadow: 0 2px 8px rgba(0,0,0,.25); opacity: 0; transform: scale(.85);
      transition: opacity .15s, transform .15s, background .15s;
    }}
    .card:hover .pick-mark, .pick input:focus-visible + .pick-mark, .selecting .pick-mark {{ opacity: 1; transform: scale(1); }}
    .pick input:checked + .pick-mark {{ opacity: 1; transform: scale(1); background: var(--accent); border-color: #fff; color: #fff; }}
    @media (hover: none) {{ .pick-mark {{ opacity: 1; transform: scale(1); }} }}
    .meta {{ padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 4px; font-size: 13px; }}
    .meta-date {{ font-weight: 600; font-variant-numeric: tabular-nums; }}
    .meta-place {{ color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .meta-path {{ color: var(--muted); font-size: 11px; opacity: .8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; direction: rtl; text-align: left; }}
    .score {{ align-self: flex-start; margin-top: 4px; font-size: 11px; font-weight: 600; color: var(--accent); background: var(--accent-soft); padding: 3px 8px; border-radius: 999px; font-variant-numeric: tabular-nums; }}

    /* Image search */
    .section-title {{ display: flex; align-items: center; gap: 10px; margin: 0 0 12px; font-size: 16px; }}
    .upload-row {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
    input[type="file"] {{ font: inherit; font-size: 14px; color: var(--muted); }}
    input[type="file"]::file-selector-button {{
      font: inherit; font-weight: 600; margin-right: 12px; padding: 9px 14px; border-radius: 10px;
      border: 1px dashed var(--accent); background: var(--accent-soft); color: var(--accent); cursor: pointer;
    }}

    /* Loading */
    .pa-loader {{ display: none; align-items: center; gap: 8px; color: var(--muted); font-size: 13px; }}
    .pa-loader.htmx-request {{ display: inline-flex; }}
    .spinner {{ width: 16px; height: 16px; border-radius: 50%; border: 2px solid var(--accent-soft); border-top-color: var(--accent); animation: spin .7s linear infinite; }}
    @keyframes spin {{ to {{ transform: rotate(360deg); }} }}

    /* Selection bar */
    .selbar {{
      position: fixed; left: 50%; bottom: 22px; transform: translate(-50%, 140%); z-index: 50;
      display: flex; align-items: center; gap: 10px; flex-wrap: wrap; justify-content: center;
      padding: 10px 12px 10px 18px; border-radius: 18px; max-width: calc(100vw - 32px);
      background: color-mix(in srgb, var(--surface) 88%, transparent); backdrop-filter: blur(14px);
      border: 1px solid var(--border); box-shadow: var(--shadow-lift);
      transition: transform .25s cubic-bezier(.2,.9,.3,1.2);
    }}
    .selbar.show {{ transform: translate(-50%, 0); }}
    .selbar .count {{ font-weight: 700; font-size: 14px; margin-right: 4px; }}
    .selbar .count small {{ font-weight: 400; color: var(--muted); }}

    /* Back to top */
    .to-top {{
      position: fixed; right: 22px; bottom: 22px; z-index: 40; width: 48px; height: 48px; border-radius: 50%;
      display: grid; place-items: center; border: none; cursor: pointer; color: #fff;
      background: linear-gradient(135deg, var(--accent), var(--accent-2)); box-shadow: var(--shadow-lift);
      opacity: 0; transform: translateY(16px); pointer-events: none; transition: opacity .2s, transform .2s;
    }}
    .to-top.show {{ opacity: 1; transform: none; pointer-events: auto; }}
    @media (max-width: 600px) {{ .to-top {{ bottom: 86px; right: 14px; }} }}

    /* Toast */
    .toast {{
      position: fixed; right: 20px; top: 20px; z-index: 60; max-width: min(440px, calc(100vw - 40px));
      background: var(--surface); color: var(--text); border: 1px solid var(--border); border-left: 4px solid var(--ok);
      padding: 12px 16px; border-radius: 12px; box-shadow: var(--shadow-lift); font-size: 14px;
      opacity: 0; transform: translateY(-10px); transition: opacity .2s, transform .2s; pointer-events: none;
    }}
    .toast.show {{ opacity: 1; transform: none; }}
    .toast.error {{ border-left-color: var(--danger); }}
    .toast small {{ display: block; color: var(--muted); margin-top: 4px; word-break: break-all; }}

    /* Dialog */
    dialog {{
      max-width: min(760px, 95vw); width: 95vw; border: 1px solid var(--border); border-radius: var(--radius);
      padding: 20px; background: var(--surface); color: var(--text); box-shadow: var(--shadow-lift);
    }}
    dialog::backdrop {{ background: rgba(10, 12, 20, .55); backdrop-filter: blur(3px); }}
    dialog h3 {{ margin: 0 0 6px; }}
    dialog .muted {{ color: var(--muted); font-size: 13px; margin: 0 0 10px; }}
    #delete-list {{ max-height: 40vh; overflow: auto; margin: 0 0 16px; padding-left: 18px; font-size: 13px; color: var(--muted); }}
    .dialog-actions {{ display: flex; justify-content: flex-end; gap: 10px; }}

    .flatpickr-calendar {{ border-radius: 12px; }}

    /* Slideshow launcher */
    .results-actions {{ justify-self: end; display: flex; gap: 8px; }}
    .seg {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 6px 0 16px; }}
    .seg .btn[aria-pressed="true"] {{ border-color: var(--accent); background: var(--accent-soft); color: var(--accent); }}
    .seg-label {{ font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }}
    #slideshow-dialog {{ max-width: min(560px, 95vw); }}
    #slideshow-dialog .dialog-actions .btn {{ min-width: 110px; justify-content: center; }}

    /* Keyboard / TV-remote focus must be clearly visible */
    :focus-visible {{ outline: 3px solid var(--accent); outline-offset: 2px; }}
    body.tv .wrap {{ zoom: 1.25; }}
    body.tv :focus-visible {{ outline-width: 5px; outline-offset: 4px; }}
    body.tv .btn {{ font-size: 16px; padding: 12px 20px; }}
    body.tv .slideshow-btn {{ font-size: 18px; padding: 14px 26px; }}
    body.tv #slideshow-dialog {{ zoom: 1.4; }}
    body.tv .pick-mark {{ opacity: 1; transform: scale(1); }}
    @media (max-width: 600px) {{
      .wrap {{ padding: 18px 14px 120px; }}
      .grid {{ --row-h: 130px; gap: 10px; }}
      .meta {{ padding: 8px 10px 10px; font-size: 12px; }}
      .meta-path {{ display: none; }}
    }}
  </style>
</head>
<body class="{'tv' if is_tv else ''}">
<div class="wrap">
  <header class="hero">
    <div class="brand">
      <div class="logo" aria-hidden="true">
        <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3.5"/></svg>
      </div>
      <div>
        <h1>Photo AI Search</h1>
        <div class="tagline">Find moments in your archive by describing them</div>
      </div>
    </div>
    {mode_chip_html}
  </header>

  <section class="panel">
    <form id="filters" hx-get="/api/search_html" hx-trigger="submit, change, keyup changed delay:350ms from:#q, keyup changed delay:350ms from:#folder" hx-target="#results" hx-indicator="#search-loader" style="margin:0;">
      <div class="searchbar">
        <div class="search-input">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
          <input id="q" type="text" name="q" placeholder="{html_escape(q_placeholder)}" autocomplete="off" />
        </div>
        <div class="inline-fields">
          <label class="field"><span>Sort</span>
            <select id="sort_by" name="sort_by">
              {semantic_option_html}
              <option value="date_desc">Newest first</option>
              <option value="date_asc" selected>Oldest first</option>
            </select>
          </label>
          <label class="field"><span>Per page</span>
            <input id="k" type="number" name="k" value="{DEFAULT_K}" min="1" max="{MAX_K}" title="Number of results per page" />
          </label>
        </div>
      </div>

      <details class="filters" id="more-filters">
        <summary>
          <svg class="chev" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="m9 6 6 6-6 6"/></svg>
          Filters: date, place, folder, type
        </summary>
        <div class="filter-grid">
          <label class="field"><span>From</span><input id="date_from" type="text" name="date_from" placeholder="DD/MM/YYYY" autocomplete="off" /></label>
          <label class="field"><span>To</span><input id="date_to" type="text" name="date_to" placeholder="DD/MM/YYYY" autocomplete="off" /></label>
          <label class="field"><span>City</span><input id="city" type="text" name="city" placeholder="e.g. Roma" /></label>
          <label class="field"><span>Region</span><input id="region" type="text" name="region" placeholder="e.g. Lazio" /></label>
          <label class="field"><span>Country code</span><input id="country_code" type="text" name="country_code" placeholder="e.g. IT" /></label>
          <label class="field"><span>Path contains</span><input id="folder" type="text" name="folder" placeholder="e.g. 2024/08" /></label>
          <label class="field"><span>Type</span>
            <select id="mime" name="mime">
              <option value="" selected>All types</option>
              {mime_options_html}
            </select>
          </label>
        </div>
        <div class="toggles">
          <label><input type="checkbox" name="has_caption_en" value="true" />With English caption</label>
          <label><input type="checkbox" name="only_complete" value="true" />Only fully processed</label>
        </div>
      </details>
    </form>
  </section>

  <section class="panel"{' style="display:none"' if LITE else ""}>
    <h2 class="section-title">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="9" cy="9" r="2"/><path d="m21 15-5-5L5 21"/></svg>
      Search by image
    </h2>
    <form hx-post="/api/search_by_image_html" hx-target="#results_img" hx-encoding="multipart/form-data" hx-indicator="#img-loader">
      <div class="upload-row">
        <input type="file" name="file" accept="image/*" />
        <label class="field" style="flex-direction:row; align-items:center; gap:8px;"><span>Results</span>
          <input type="number" name="k" value="{DEFAULT_K}" min="1" max="{MAX_K}" />
        </label>
        <button type="submit" class="btn btn-primary">Find similar</button>
        <span class="pa-loader" id="img-loader"><span class="spinner"></span>Searching…</span>
      </div>
    </form>
    <div id="results_img" style="margin-top: 16px;"></div>
  </section>

  <div class="results-head" style="margin-bottom:0;">
    <span class="pa-loader" id="search-loader"><span class="spinner"></span>Searching…</span>
  </div>
  <div id="results"></div>

</div>

<div class="selbar" id="selbar" role="region" aria-label="Selection">
  <span class="count" id="selected-count">0 selected</span>
  <button id="copy-selected-btn" type="button" class="btn btn-primary"{hide_if_read_only} title="Copy the original files to {html_escape(str(SELECTED_DIR))}">
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"/></svg>
    Copy to folder
  </button>
  <button id="slideshow-selected-btn" type="button" class="btn" title="Slideshow of the selected photos">▶ Slideshow</button>
  <button id="clear-selected-btn" type="button" class="btn btn-ghost">Clear</button>
  <button id="delete-selected-btn" type="button" class="btn btn-danger"{hide_if_read_only}>Delete…</button>
</div>

<button type="button" class="to-top" id="to-top" title="Back to top" aria-label="Back to top">
  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>
</button>

<div class="toast" id="toast" role="status" aria-live="polite"></div>

<dialog id="slideshow-dialog">
  <h3>Slideshow</h3>
  <p class="muted" id="slideshow-what"></p>
  <div class="seg-label">Interval</div>
  <div class="seg" data-opt="interval">
    <button type="button" class="btn" data-val="3">3 s</button>
    <button type="button" class="btn" data-val="5">5 s</button>
    <button type="button" class="btn" data-val="8">8 s</button>
    <button type="button" class="btn" data-val="15">15 s</button>
    <button type="button" class="btn" data-val="30">30 s</button>
  </div>
  <div class="seg-label">Order</div>
  <div class="seg" data-opt="order">
    <button type="button" class="btn" data-val="original">As listed</button>
    <button type="button" class="btn" data-val="shuffle">Shuffle</button>
  </div>
  <div class="seg-label">Videos</div>
  <div class="seg" data-opt="videos">
    <button type="button" class="btn" data-val="skip">Skip</button>
    <button type="button" class="btn" data-val="play">Play</button>
  </div>
  <div class="dialog-actions">
    <button id="slideshow-cancel-btn" type="button" class="btn">Cancel</button>
    <button id="slideshow-start-btn" type="button" class="btn btn-primary">▶ Start</button>
  </div>
</dialog>

<dialog id="delete-dialog">
  <h3>Delete these files?</h3>
  <p class="muted">They will be removed from disk, SQLite, Chroma and the thumbnail cache. This cannot be undone.</p>
  <ul id="delete-list"></ul>
  <div class="dialog-actions">
    <button id="delete-cancel-btn" type="button" class="btn">Cancel</button>
    <button id="delete-confirm-btn" type="button" class="btn btn-solid-danger">Delete permanently</button>
  </div>
</dialog>

<script>
  (function () {{
    const STORE_KEY = "photoai.selected";
    const SELECTED_DIR = {json.dumps(str(SELECTED_DIR))};

    let fpDateFrom = null, fpDateTo = null;
    if (window.flatpickr) {{
      if (window.flatpickr.l10ns && window.flatpickr.l10ns.it) window.flatpickr.localize(window.flatpickr.l10ns.it);
      const opts = {{ allowInput: true, dateFormat: "Y-m-d", altInput: true, altFormat: "d/m/Y" }};
      fpDateFrom = window.flatpickr("#date_from", opts);
      fpDateTo = window.flatpickr("#date_to", opts);
    }}

    const selected = new Map();
    const $ = (id) => document.getElementById(id);
    const selbar = $("selbar");
    const selectedCount = $("selected-count");
    const copyBtn = $("copy-selected-btn");
    const clearBtn = $("clear-selected-btn");
    const deleteBtn = $("delete-selected-btn");
    const dialog = $("delete-dialog");
    const deleteList = $("delete-list");
    const deleteCancelBtn = $("delete-cancel-btn");
    const deleteConfirmBtn = $("delete-confirm-btn");
    const filters = $("filters");
    const qInput = $("q");
    const sortByInput = $("sort_by");
    const toastEl = $("toast");

    function loadSelection() {{
      try {{
        const raw = sessionStorage.getItem(STORE_KEY);
        if (!raw) return;
        JSON.parse(raw).forEach((it) => {{ if (it && it.sha1) selected.set(it.sha1, it); }});
      }} catch (e) {{}}
    }}
    function saveSelection() {{
      try {{ sessionStorage.setItem(STORE_KEY, JSON.stringify(Array.from(selected.values()))); }} catch (e) {{}}
    }}

    let toastTimer = null;
    function toast(msg, detail, isError) {{
      if (!toastEl) return;
      toastEl.textContent = msg;
      if (detail) {{
        const s = document.createElement("small");
        s.textContent = detail;
        toastEl.appendChild(s);
      }}
      toastEl.classList.toggle("error", !!isError);
      toastEl.classList.add("show");
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => toastEl.classList.remove("show"), isError ? 8000 : 5000);
    }}

    function updateSelectionUI() {{
      const n = selected.size;
      if (selectedCount) selectedCount.textContent = `${{n}} selected`;
      if (selbar) selbar.classList.toggle("show", n > 0);
      document.body.classList.toggle("selecting", n > 0);
      saveSelection();
    }}

    function applySelectionToDOM() {{
      document.querySelectorAll("input.photo-select[type='checkbox']").forEach((cb) => {{
        const sid = cb.getAttribute("data-sha1") || "";
        cb.checked = selected.has(sid);
        const card = cb.closest(".card");
        if (card) card.classList.toggle("selected", cb.checked);
      }});
    }}

    function clearSelection() {{
      selected.clear();
      applySelectionToDOM();
      updateSelectionUI();
    }}

    document.addEventListener("change", (ev) => {{
      const target = ev.target;
      if (!(target instanceof HTMLInputElement) || !target.classList.contains("photo-select")) return;
      const sid = target.getAttribute("data-sha1") || "";
      if (!sid) return;
      const path = target.getAttribute("data-path") || sid;
      if (target.checked) selected.set(sid, {{ sha1: sid, path }});
      else selected.delete(sid);
      // The same photo can appear in both result grids: keep them in sync.
      applySelectionToDOM();
      updateSelectionUI();
    }});

    async function copySelected() {{
      if (selected.size === 0) return;
      const ids = Array.from(selected.keys());
      copyBtn.disabled = true;
      try {{
        const res = await fetch("/api/copy_selected", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ ids }}),
        }});
        if (!res.ok) throw new Error((await res.text()) || `HTTP ${{res.status}}`);
        const r = await res.json();
        const parts = [`${{r.copied}} copied`];
        if (r.already_present) parts.push(`${{r.already_present}} already there`);
        if (r.missing) parts.push(`${{r.missing}} not found`);
        if (r.errors) parts.push(`${{r.errors}} failed`);
        const failed = (r.missing || 0) + (r.errors || 0);
        toast(parts.join(" · "), r.dest_dir, failed > 0);
        if (failed === 0) clearSelection();
      }} catch (err) {{
        toast("Copy failed", String(err?.message || err), true);
      }} finally {{
        copyBtn.disabled = false;
      }}
    }}

    function openDeleteDialog() {{
      if (!dialog || !deleteList || selected.size === 0) return;
      deleteList.innerHTML = "";
      Array.from(selected.values()).forEach((item) => {{
        const li = document.createElement("li");
        li.textContent = item.path || item.sha1;
        deleteList.appendChild(li);
      }});
      dialog.showModal();
    }}

    async function confirmDelete() {{
      if (selected.size === 0) return;
      const ids = Array.from(selected.keys());
      deleteConfirmBtn.disabled = true;
      try {{
        const res = await fetch("/api/delete_images", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ ids }}),
        }});
        if (!res.ok) throw new Error((await res.text()) || `HTTP ${{res.status}}`);
        const p = await res.json();
        dialog.close();
        clearSelection();
        // Drop deleted cards from the image-search grid, then reload the text/filter
        // results on the page the user was on (the server clamps it if it no longer exists).
        ids.forEach((sid) => {{
          document.querySelectorAll(`#results_img input.photo-select[data-sha1="${{sid}}"]`).forEach((cb) => cb.closest(".card")?.remove());
        }});
        if (filters && window.htmx && $("results").innerHTML.trim()) {{
          const head = document.querySelector("#results [data-page]");
          const page = head ? head.getAttribute("data-page") : "1";
          const params = new URLSearchParams(new FormData(filters));
          params.set("page", page || "1");
          window.htmx.ajax("GET", "/api/search_html?" + params.toString(), {{ target: "#results", swap: "innerHTML" }});
        }}
        toast("Deletion completed", `DB: ${{p.deleted_db}} · Chroma: ${{p.deleted_chroma}} · Files: ${{p.deleted_files}} · Thumbs: ${{p.deleted_thumbs}}`);
      }} catch (err) {{
        toast("Deletion error", String(err?.message || err), true);
      }} finally {{
        deleteConfirmBtn.disabled = false;
      }}
    }}

    const toTop = $("to-top");
    const onScroll = () => toTop.classList.toggle("show", window.scrollY > 300);
    window.addEventListener("scroll", onScroll, {{ passive: true }});
    toTop.addEventListener("click", () => window.scrollTo({{ top: 0, behavior: "smooth" }}));
    onScroll();

    copyBtn.addEventListener("click", copySelected);
    clearBtn.addEventListener("click", clearSelection);
    deleteBtn.addEventListener("click", openDeleteDialog);
    deleteCancelBtn.addEventListener("click", () => dialog.close());
    deleteConfirmBtn.addEventListener("click", confirmDelete);

    // Coming back from /photo or /viewer: scroll to the photo that was open (only once).
    let focusSha1 = (new URLSearchParams(window.location.search || "").get("focus") || "").toLowerCase();
    function focusReturnedPhoto() {{
      if (!/^[0-9a-f]{{40}}$/.test(focusSha1)) return;
      const cb = document.querySelector(`#results input.photo-select[data-sha1="${{focusSha1}}"]`);
      focusSha1 = "";
      const card = cb ? cb.closest(".card") : null;
      if (!card) return;
      card.scrollIntoView({{ block: "center", behavior: "instant" }});
      card.classList.add("focused");
      setTimeout(() => card.classList.remove("focused"), 2200);
      // Drop focus from the URL so a reload doesn't jump again.
      try {{
        const url = new URL(window.location.href);
        url.searchParams.delete("focus");
        history.replaceState(history.state, "", url);
      }} catch (e) {{}}
    }}

    // Bottom pager: once the new page has settled, bring its top bar into view
    // (htmx's show: modifier scrolls too early and leaves it partly hidden).
    document.body.addEventListener("htmx:afterSettle", (ev) => {{
      const elt = ev?.detail?.requestConfig?.elt;
      if (ev?.detail?.target?.id === "results" && elt && elt.closest && elt.closest(".results-foot")) {{
        document.getElementById("results").scrollIntoView({{ block: "start", behavior: "instant" }});
      }}
    }});

    document.body.addEventListener("htmx:afterSwap", (ev) => {{
      const target = ev?.detail?.target;
      if (target && (target.id === "results" || target.id === "results_img")) applySelectionToDOM();
      if (target && target.id === "results") focusReturnedPhoto();
    }});

    function syncSortWithSemanticQuery() {{
      if (!(qInput instanceof HTMLInputElement) || !(sortByInput instanceof HTMLSelectElement)) return;
      if ({json.dumps(LITE)}) return;  // lite mode: no semantic sort
      const hasQuery = !!(qInput.value || "").trim();
      if (hasQuery && sortByInput.value !== "semantic") sortByInput.value = "semantic";
      else if (!hasQuery && sortByInput.value === "semantic") sortByInput.value = "date_asc";
    }}
    if (qInput instanceof HTMLInputElement) qInput.addEventListener("input", syncSortWithSemanticQuery);

    function restoreFromUrlAndSearch() {{
      let params = new URLSearchParams(window.location.search || "");
      // ?tv=1 / ?tv=0 is handled server-side (and remembered in a cookie).
      if (params.has("tv")) {{
        params.delete("tv");
        try {{
          const url = new URL(window.location.href);
          url.searchParams.delete("tv");
          history.replaceState(history.state, "", url);
        }} catch (e) {{}}
      }}
      if (params.has("ret")) {{
        const nested = new URLSearchParams(params.get("ret") || "");
        if (nested.toString()) params = nested;
      }}
      if (!params.toString()) return;

      const setValue = (id, key) => {{
        const el = document.getElementById(id);
        if (!el || !(el instanceof HTMLInputElement || el instanceof HTMLSelectElement)) return;
        if (!params.has(key)) return;
        el.value = params.get(key) || "";
      }};
      ["q", "folder", "mime", "city", "region", "country_code", "date_from", "date_to", "k", "sort_by"]
        .forEach((key) => setValue(key, key));

      const restoreDate = (fp, key) => {{
        if (!fp || !params.has(key)) return;
        const v = params.get(key) || "";
        if (v) fp.setDate(v, false, "Y-m-d");
      }};
      restoreDate(fpDateFrom, "date_from");
      restoreDate(fpDateTo, "date_to");

      const setChecked = (name) => {{
        const el = document.querySelector(`input[name="${{name}}"]`);
        if (!(el instanceof HTMLInputElement)) return;
        const v = (params.get(name) || "").toLowerCase();
        el.checked = v === "true" || v === "1" || v === "on" || v === "yes";
      }};
      setChecked("has_caption_en");
      setChecked("only_complete");

      const hasFilter = ["folder", "mime", "city", "region", "country_code", "date_from", "date_to"]
        .some((key) => (params.get(key) || "").trim() !== "")
        || ["has_caption_en", "only_complete"].some((key) => (params.get(key) || "") === "true");
      const details = $("more-filters");
      if (details && hasFilter) details.open = true;

      if (window.htmx) {{
        window.htmx.ajax("GET", "/api/search_html?" + params.toString(), {{ target: "#results", swap: "innerHTML", indicator: "#search-loader" }});
      }}
    }}

    // ---- Slideshow launcher ----
    const SLIDE_PREF_KEY = "photoai.slideshow";
    const slideDialog = $("slideshow-dialog");
    const slideStartBtn = $("slideshow-start-btn");
    const slideshowSelectedBtn = $("slideshow-selected-btn");
    let slideTarget = null;  // {{ ctx, back, label }} or {{ ids, back, label }}

    function slidePrefs() {{
      let p = {{}};
      try {{ p = JSON.parse(localStorage.getItem(SLIDE_PREF_KEY) || "{{}}") || {{}}; }} catch (e) {{}}
      return {{
        interval: String(p.interval || "8"),
        order: p.order === "shuffle" ? "shuffle" : "original",
        videos: p.videos === "play" ? "play" : "skip",
        info: p.info === "0" ? "0" : "1",
      }};
    }}
    function renderSlidePrefs() {{
      const p = slidePrefs();
      slideDialog.querySelectorAll(".seg").forEach((seg) => {{
        const opt = seg.getAttribute("data-opt");
        let matched = false;
        seg.querySelectorAll(".btn").forEach((b) => {{
          const on = b.getAttribute("data-val") === p[opt];
          matched = matched || on;
          b.setAttribute("aria-pressed", on ? "true" : "false");
        }});
        // Interval changed from the slideshow (e.g. 10 s): preselect the closest button.
        if (!matched && opt === "interval") {{
          const btns = Array.from(seg.querySelectorAll(".btn"));
          const n = parseInt(p.interval, 10) || 8;
          const best = btns.reduce((a, b) => Math.abs(+b.dataset.val - n) < Math.abs(+a.dataset.val - n) ? b : a);
          best.setAttribute("aria-pressed", "true");
        }}
      }});
    }}
    slideDialog.querySelectorAll(".seg .btn").forEach((b) => {{
      b.addEventListener("click", () => {{
        const seg = b.closest(".seg");
        const opt = seg.getAttribute("data-opt");
        const p = (() => {{ try {{ return JSON.parse(localStorage.getItem(SLIDE_PREF_KEY) || "{{}}") || {{}}; }} catch (e) {{ return {{}}; }} }})();
        p[opt] = b.getAttribute("data-val");
        try {{ localStorage.setItem(SLIDE_PREF_KEY, JSON.stringify(p)); }} catch (e) {{}}
        renderSlidePrefs();
      }});
    }});

    function openSlideshowDialog(target) {{
      slideTarget = target;
      $("slideshow-what").textContent = target.label || "";
      renderSlidePrefs();
      slideDialog.showModal();
      slideStartBtn.focus();
    }}

    async function startSlideshow() {{
      if (!slideTarget) return;
      let ctx = slideTarget.ctx || "";
      slideStartBtn.disabled = true;
      try {{
        if (!ctx && slideTarget.ids) {{
          const res = await fetch("/api/slideshow_context", {{
            method: "POST",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify({{ ids: slideTarget.ids }}),
          }});
          if (!res.ok) throw new Error((await res.text()) || `HTTP ${{res.status}}`);
          ctx = (await res.json()).ctx;
        }}
        const p = slidePrefs();
        const params = new URLSearchParams({{
          ctx, interval: p.interval, order: p.order, videos: p.videos, back: slideTarget.back || "/",
        }});
        window.location.href = "/slideshow?" + params.toString();
      }} catch (err) {{
        toast("Cannot start the slideshow", String(err?.message || err), true);
        slideStartBtn.disabled = false;
      }}
    }}

    document.addEventListener("click", (ev) => {{
      const btn = ev.target instanceof Element ? ev.target.closest(".slideshow-btn") : null;
      if (!btn) return;
      const head = btn.closest(".results-head");
      const count = head ? (head.querySelector(".results-count b:last-of-type")?.textContent || "") : "";
      openSlideshowDialog({{
        ctx: btn.getAttribute("data-ctx") || "",
        back: btn.getAttribute("data-back") || "/",
        label: count ? `All ${{count}} results of the current search.` : "All results of the current search.",
      }});
    }});
    slideshowSelectedBtn.addEventListener("click", () => {{
      if (selected.size === 0) return;
      const head = document.querySelector("#results .slideshow-btn");
      openSlideshowDialog({{
        ids: Array.from(selected.keys()),
        back: head ? (head.getAttribute("data-back") || "/") : "/",
        label: `${{selected.size}} selected photo${{selected.size === 1 ? "" : "s"}}.`,
      }});
    }});
    slideStartBtn.addEventListener("click", startSlideshow);
    $("slideshow-cancel-btn").addEventListener("click", () => slideDialog.close());
    window.addEventListener("pageshow", () => {{ slideStartBtn.disabled = false; }});

    loadSelection();
    restoreFromUrlAndSearch();
    syncSortWithSemanticQuery();
    updateSelectionUI();
  }})();
</script>
</body>
</html>
""", tv_cookie)


def render_cards(
    ids: List[str],
    dists: List[Optional[float]],
    metas: List[Dict[str, Any]],
    return_query: str = "",
    full_ctx: Optional[str] = None,
) -> str:
    rows_data: List[Dict[str, Any]] = []
    for _id, dist, meta in zip(ids, dists, metas):
        meta = meta or {}
        p = pick_image_path(meta)
        if not p:
            continue
        if not p.exists():
            # Lite copies may hold only the DB and thumbnails, without originals:
            # the card is shown when its thumbnail exists.
            if not LITE or not (THUMB_DIR / f"{_id}.jpg").exists():
                continue

        # Restrict serving if requested
        if RESTRICT_TO_PHOTOS_DIR and not within_photos_dir(p):
            continue

        mime_str = str(meta.get("mime") or "").lower() or None
        is_vid = is_video_media(p, mime_str)
        thumb = ensure_thumb(_id, p, mime=mime_str)
        if not thumb and not is_vid and not LITE:
            # Image thumbnail generation failed — skip the card
            continue
        # Videos without a thumbnail still get a card (placeholder shown)

        # Prefer relpath for display; fallback to absolute
        display_path = meta.get("relpath") or meta.get("path") or str(p)

        taken_at = meta.get("taken_at")
        if isinstance(taken_at, (int, float)):
            taken_at_str = time.strftime("%d/%m/%Y %H:%M", time.gmtime(taken_at))
        else:
            taken_at_str = "Unknown date"

        place_name = meta.get("place_name") or ""
        dist_str = f"{dist:.4f}" if isinstance(dist, (int, float)) else ""

        # Initial aspect ratio from DB dimensions; corrected client-side from the
        # (EXIF-oriented) thumbnail once it loads.
        try:
            w, h = float(meta.get("w") or 0), float(meta.get("h") or 0)
            ratio = w / h if w > 0 and h > 0 else (16 / 9 if is_vid else 1.0)
        except (TypeError, ValueError):
            ratio = 1.0
        ratio = min(max(ratio, 0.4), 3.0)

        rows_data.append(
            {
                "sha1": _id,
                "dist_str": dist_str,
                "display_path": display_path,
                "taken_at_str": taken_at_str,
                "place_name": str(place_name),
                "has_thumb": thumb is not None,
                "is_video": is_vid,
                "ratio": ratio,
            }
        )

    if not rows_data:
        return "<div class='empty'>No results (or files not accessible / outside PHOTOS_DIR).</div>"

    ctx = store_search_context([r["sha1"] for r in rows_data], full=full_ctx)
    cards = []
    for idx, row in enumerate(rows_data):
        sid = row["sha1"]
        detail_href = f"/photo/{html_escape(sid)}?ctx={html_escape(ctx)}&pos={idx}"
        if return_query:
            detail_href += f"&ret={quote_plus(return_query)}"

        if row["has_thumb"]:
            thumb_html = (
                f'<img class="thumb" src="/thumb/{html_escape(sid)}.jpg" alt="" loading="lazy" '
                'onload="if(this.naturalHeight){var r=Math.min(Math.max(this.naturalWidth/this.naturalHeight,.4),3);'
                'this.closest(\'.card\').style.setProperty(\'--r\',r.toFixed(4));}">'
            )
        else:
            # Video (or, in lite mode, photo) without a pre-generated thumbnail
            thumb_html = f'<div class="thumb thumb-video">{"&#9654;" if row["is_video"] else ""}</div>'
        video_badge = '<span class="badge-video">VIDEO</span>' if row["is_video"] else ""
        place_html = (
            f'<div class="meta-place" title="{html_escape(row["place_name"])}">{html_escape(row["place_name"])}</div>'
            if row["place_name"] else ""
        )
        score_html = (
            f'<span class="score" title="Semantic distance (lower is closer)">dist {row["dist_str"]}</span>'
            if row["dist_str"] else ""
        )
        path_esc = html_escape(str(row["display_path"]))
        cards.append(f"""
<div class="card" style="--r:{row['ratio']:.4f}">
  <div class="thumb-wrap">
    <label class="pick" title="Select">
      <input type="checkbox" class="photo-select" data-sha1="{html_escape(sid)}" data-path="{path_esc}" />
      <span class="pick-mark"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 5 5 9-10"/></svg></span>
    </label>
    <a href="{detail_href}">{thumb_html}</a>
    {video_badge}
  </div>
  <div class="meta">
    <div class="meta-date">{html_escape(row['taken_at_str'])}</div>
    {place_html}
    <div class="meta-path" title="{path_esc}"><bdi>{path_esc}</bdi></div>
    {score_html}
  </div>
</div>""")

    return f"<div class='grid'>{''.join(cards)}</div>"


@app.get("/api/search_html", response_class=HTMLResponse)
def search_html(
    q: str = Query(default="", min_length=0),
    k: int = Query(default=DEFAULT_K, ge=1, le=MAX_K),
    page: int = Query(default=1, ge=1),
    folder: str = Query(default="", min_length=0),
    mime: str = Query(default="", min_length=0),
    country_code: str = Query(default="", min_length=0),
    region: str = Query(default="", min_length=0),
    city: str = Query(default="", min_length=0),
    date_from: str = Query(default="", min_length=0),
    date_to: str = Query(default="", min_length=0),
    has_caption_en: bool = Query(default=False),
    only_complete: bool = Query(default=False),
    sort_by: str = Query(default="date_asc", pattern="^(semantic|date_desc|date_asc|)$"),
):
    q = (q or "").strip()
    effective_sort_by = sort_by or "date_asc"
    if not q and effective_sort_by == "semantic":
        effective_sort_by = "date_asc"
    elif LITE and effective_sort_by == "semantic":
        # No model: text matches are shown newest first.
        effective_sort_by = "date_desc"

    candidate_ids: Optional[List[str]] = None
    dist_map: Dict[str, float] = {}
    chroma_meta_map: Dict[str, Dict[str, Any]] = {}

    # Videos/base-only media are not embedded in Chroma.
    # For an explicit video MIME filter, bypass Chroma entirely.
    # For the "all MIME" case, keep semantic ranking for embedded media and
    # append non-embedded rows afterward without synthetic distances.
    mime_clean_for_check = (mime or "").strip().lower()
    explicit_video_mime = is_video_mime(mime_clean_for_check)
    use_semantic_candidates = bool(q) and effective_sort_by == "semantic" and not explicit_video_mime

    if use_semantic_candidates:
        candidate_k = int(min(max(k * 5, 200), MAX_CANDIDATES))
        col = chroma_collection()
        vec = embed_text(MODEL, TOKENIZER, DEVICE, q)
        res = col.query(
            query_embeddings=[vec],
            n_results=candidate_k,
            include=["metadatas", "distances"],
        )

        candidate_ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        metas = res.get("metadatas", [[]])[0]

        for sid, dist, meta in zip(candidate_ids, dists, metas):
            dist_map[sid] = dist
            chroma_meta_map[sid] = meta or {}

    # SQLite filters and sorts by date and only the ids are loaded (the rows are
    # read below for the current page only): far less memory than every row.
    matching_ids = fetch_images_filtered(
        candidate_ids=candidate_ids if use_semantic_candidates and bool(mime_clean_for_check) else None,
        folder=folder,
        mime=mime,
        country_code=country_code,
        region=region,
        city=city,
        date_from=date_from,
        date_to=date_to,
        has_caption_en=has_caption_en,
        only_complete=only_complete,
        text_query=q if LITE else "",
        ids_only_order="date_asc" if effective_sort_by == "date_asc" else "date_desc",
    )

    if not matching_ids:
        return "<div class='empty'>No results with current filters.</div>"

    total_rows = len(matching_ids)

    if use_semantic_candidates:
        matching = set(matching_ids)
        semantic_ids = [sid for sid in (candidate_ids or []) if sid in matching]
        if mime_clean_for_check:
            ordered_ids = semantic_ids
        else:
            # Semantic matches first, then the rest, most recent first.
            semantic_id_set = set(semantic_ids)
            ordered_ids = semantic_ids + [sid for sid in matching_ids if sid not in semantic_id_set]
    else:
        ordered_ids = matching_ids

    # Whole result (all pages) for the slideshow and the viewer's ▶ button.
    full_ctx = store_search_context(ordered_ids)

    total_pages = max(1, (len(ordered_ids) + k - 1) // k)
    page = min(max(page, 1), total_pages)
    start_idx = (page - 1) * k
    end_idx = start_idx + k
    ordered_ids = ordered_ids[start_idx:end_idx]
    row_map = {
        r["sha1"]: r
        for r in fetch_images_filtered(ordered_ids, "", "", "", "", "", "", "", False, False)
    }

    out_ids: List[str] = []
    out_dists: List[Optional[float]] = []
    out_metas: List[Dict[str, Any]] = []

    return_query = urlencode(
        {
            "q": q,
            "k": k,
            "page": page,
            "folder": folder,
            "mime": mime,
            "country_code": country_code,
            "region": region,
            "city": city,
            "date_from": date_from,
            "date_to": date_to,
            "has_caption_en": str(bool(has_caption_en)).lower(),
            "only_complete": str(bool(only_complete)).lower(),
            "sort_by": sort_by,
        },
        doseq=False,
    )

    for sid in ordered_ids:
        r = row_map.get(sid)
        if not r:
            continue

        meta = dict(chroma_meta_map.get(sid) or {})
        meta["sha1"] = sid
        meta["relpath"] = r["path"]
        meta["path"] = r["path"]
        meta["mime"] = r["mime"]
        meta["w"] = r["w"]
        meta["h"] = r["h"]
        meta["mtime"] = r["mtime"]
        meta["taken_at"] = r["taken_at"]
        meta["gps_lat"] = r["gps_lat"]
        meta["gps_lon"] = r["gps_lon"]
        meta["country"] = r["country"]
        meta["country_code"] = r["country_code"]
        meta["region"] = r["region"]
        meta["city"] = r["city"]
        meta["place_name"] = r["place_name"]
        meta["location_source"] = r["location_source"]

        out_ids.append(sid)
        out_dists.append(dist_map.get(sid))
        out_metas.append(meta)

    cards_html = render_cards(out_ids, out_dists, out_metas, return_query=return_query, full_ctx=full_ctx)

    start_label = start_idx + 1 if total_rows else 0
    end_label = min(end_idx, total_rows)
    def pager(swap: str = "innerHTML") -> str:
        if total_pages <= 1:
            return ""
        common = f"hx-include='#filters' hx-target='#results' hx-swap='{swap}' hx-indicator='#search-loader'"

        def btn(label: str, target: int, enabled: bool, title: str, extra: str = "") -> str:
            dis = "" if enabled else "disabled"
            return (
                f"<button type='button' class='btn {extra}' title='{title}' {dis} "
                f"hx-get='/api/search_html?page={target}' {common}>{label}</button>"
            )

        at_start, at_end = page <= 1, page >= total_pages
        return (
            "<div class='pager'>"
            + btn("«", 1, not at_start, "First page", "btn-icon")
            + btn("−10", max(1, page - 10), not at_start, "Back 10 pages", "btn-icon")
            + btn("‹ Previous", page - 1, not at_start, "Previous page")
            + f"<span class='pager-pos'>{page} / {total_pages}</span>"
            + btn("Next ›", page + 1, not at_end, "Next page")
            + btn("+10", min(total_pages, page + 10), not at_end, "Forward 10 pages", "btn-icon")
            + btn("»", total_pages, not at_end, "Last page", "btn-icon")
            + "</div>"
        )

    info_html = (
        f"<span class='results-count'><b>{start_label}–{end_label}</b> of <b>{total_rows}</b>"
        f" · page {page}/{total_pages}</span>"
    )
    slideshow_btn = (
        f"<span class='results-actions'><button type='button' class='btn btn-primary slideshow-btn' "
        f"data-ctx='{html_escape(full_ctx)}' data-back='/?ret={html_escape(quote_plus(return_query))}' "
        f"title='Slideshow of all {total_rows} results'>▶ Slideshow</button></span>"
    )
    head_html = f"<div class='results-head' data-page='{page}'>{info_html}{pager()}{slideshow_btn}</div>"
    # Bottom bar: after loading the new page, the page scrolls back to the top of
    # the results (htmx:afterSettle handler in the home page script).
    bottom_html = (
        f"<div class='results-head results-foot'>{info_html}"
        f"{pager('innerHTML')}<span></span></div>"
    )

    return head_html + cards_html + bottom_html


@app.post("/api/delete_images")
def api_delete_images(payload: Dict[str, Any] = Body(...)):
    if READ_ONLY:
        raise HTTPException(403, "read-only mode")
    ids = payload.get("ids") if isinstance(payload, dict) else None
    if not isinstance(ids, list):
        raise HTTPException(400, "payload must contain 'ids' list")

    cleaned = [str(x).strip() for x in ids if str(x).strip()]
    if not cleaned:
        raise HTTPException(400, "no ids provided")

    result = delete_images_everywhere(cleaned)
    return result


@app.post("/api/copy_selected")
def api_copy_selected(payload: Dict[str, Any] = Body(...)):
    if READ_ONLY:
        raise HTTPException(403, "read-only mode")
    ids = payload.get("ids") if isinstance(payload, dict) else None
    if not isinstance(ids, list) or not ids:
        raise HTTPException(400, "payload must contain a non-empty 'ids' list")
    return copy_images_to_selected_dir([str(x) for x in ids])


@app.get("/photo/{sha1}", response_class=HTMLResponse)
def photo_detail(
    sha1: str,
    ctx: str = Query(default="", min_length=0),
    pos: int = Query(default=-1),
    ret: str = Query(default="", min_length=0),
):
        detail = get_photo_detail(sha1)
        if not detail:
                raise HTTPException(404, "photo not found")

        image = detail["image"]
        mime_value = str(image["mime"] or "").lower()
        rel_path = image["path"] or ""
        is_video = is_video_media(Path(str(rel_path)), mime_value)
        caption = detail["caption"]
        tags = detail["tags"]
        jobs = detail["jobs"]
        prev_sha1 = detail["prev_sha1"]
        next_sha1 = detail["next_sha1"]
        first_sha1 = detail["first_sha1"]
        last_sha1 = detail["last_sha1"]
        current_pos = -1

        rel_path = image["path"] or ""
        taken_at_str = format_epoch_local(image["taken_at"])
        added_at_str = format_epoch_local(image["added_at"])
        mtime_str = format_epoch_local(image["mtime"])

        caption_text = caption["caption"] if caption else "-"
        caption_lang = caption["lang"] if caption and caption["lang"] else "-"
        caption_model = caption["model"] if caption and caption["model"] else "-"

        tags_html = "".join(
                f"<li>{html_escape(str(t['tag']))}"
                f" (score: {html_escape('-' if t['score'] is None else str(round(float(t['score']), 4)))}, "
                f"source: {html_escape(str(t['source'] or '-'))})</li>"
                for t in tags
        ) or "<li>-</li>"

        jobs_html = "".join(
                f"<li>{html_escape(str(j['step']))}: {html_escape(str(j['status']))}"
                f" | aggiornato: {html_escape(format_epoch_local(j['updated_at']))}"
                f" | dettaglio: {html_escape(str((j['detail'] or '')[:160]))}</li>"
                for j in jobs
        ) or "<li>-</li>"

        ctx_ids = load_search_context(ctx)
        if ctx_ids:
            idx = -1
            if 0 <= pos < len(ctx_ids) and ctx_ids[pos] == sha1:
                idx = pos
            else:
                try:
                    idx = ctx_ids.index(sha1)
                except ValueError:
                    idx = -1

            if idx >= 0:
                prev_sha1 = ctx_ids[idx - 1] if idx > 0 else None
                next_sha1 = ctx_ids[idx + 1] if idx < len(ctx_ids) - 1 else None
                first_sha1 = ctx_ids[0] if ctx_ids else None
                last_sha1 = ctx_ids[-1] if ctx_ids else None
                current_pos = idx
            else:
                # Context was provided but this item is not part of it:
                # avoid falling back to global DB ordering.
                prev_sha1 = None
                next_sha1 = None
                first_sha1 = None
                last_sha1 = None
                current_pos = -1

        original_href = f"/viewer/{html_escape(sha1)}"
        if ctx_ids and current_pos >= 0:
            original_href = f"/viewer/{html_escape(sha1)}?ctx={html_escape(ctx)}&pos={current_pos}"
        if ret:
            sep = "&" if "?" in original_href else "?"
            original_href = f"{original_href}{sep}ret={quote_plus(ret)}"

        # focus=<sha1> lets the home page scroll back to (and highlight) this photo
        home_href = f"/?ret={quote_plus(ret)}&focus={html_escape(sha1)}" if ret else "/"

        def nav_href(target_sha1: Optional[str], target_pos: int) -> Optional[str]:
            if not target_sha1:
                return None
            if ctx_ids:
                href = f"/photo/{html_escape(target_sha1)}?ctx={html_escape(ctx)}&pos={target_pos}"
            else:
                href = f"/photo/{html_escape(target_sha1)}"
            if ret:
                href += f"&ret={quote_plus(ret)}" if "?" in href else f"?ret={quote_plus(ret)}"
            return href

        nav_pos = current_pos if current_pos >= 0 else pos
        detail_self_href = nav_href(sha1, current_pos) or f"/photo/{html_escape(sha1)}"
        slideshow_params = {"start": sha1, "back": detail_self_href}
        full_ctx = full_context_token(ctx) if ctx_ids else ""
        if full_ctx:
            slideshow_params = {"ctx": full_ctx, **slideshow_params}
        slideshow_href = html_escape("/slideshow?" + urlencode(slideshow_params))
        prev_href = nav_href(prev_sha1, (nav_pos - 1) if nav_pos > 0 else -1)
        next_href = nav_href(next_sha1, (nav_pos + 1) if nav_pos >= 0 else -1)
        first_href = nav_href(first_sha1, 0)
        last_href = nav_href(last_sha1, (len(ctx_ids) - 1) if ctx_ids else -1)
        first_swipe_href = first_href or ""
        last_swipe_href = last_href or ""

        first_btn = (
            f"<a class='btn' href='{first_href}'>⏮ Inizio</a>"
            if first_href
            else "<span class='btn disabled'>⏮ Inizio</span>"
        )
        last_btn = (
            f"<a class='btn' href='{last_href}'>Fine ⏭</a>"
            if last_href
            else "<span class='btn disabled'>Fine ⏭</span>"
        )

        prev_btn = (
            f"<a class='btn' href='{prev_href}'>← Previous</a>"
            if prev_href
                else "<span class='btn disabled'>← Previous</span>"
        )
        next_btn = (
            f"<a class='btn' href='{next_href}'>Next →</a>"
            if next_href
                else "<span class='btn disabled'>Next →</span>"
        )

        media_html = (
            f"<video id='detail-photo' class='photo' src='/img/{html_escape(sha1)}'{lite_poster(sha1)} controls playsinline preload='metadata' style='display:block;'></video>"
            if is_video
            else f"<img id='detail-photo' class='photo' src='/img/{html_escape(sha1)}' alt='photo' style='display:block;' />"
        )

        return f"""<!doctype html>
<html lang="en-US">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Photo {html_escape(sha1)}</title>
    <style>
        body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 18px; }}
        .top {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 14px; }}
        .btn {{ border: 1px solid #ccc; border-radius: 10px; padding: 8px 12px; text-decoration: none; color: #222; background: #fff; }}
        .disabled {{ color: #888; background: #f3f3f3; border-color: #ddd; }}
        .photo {{ width: 100%; max-height: 80vh; object-fit: contain; background: #f5f5f5; border-radius: 10px; border: 1px solid #ddd; }}
        .box {{ margin-top: 14px; border: 1px solid #e2e2e2; border-radius: 10px; padding: 12px; }}
        .k {{ color: #666; font-size: 13px; }}
        ul {{ margin: 8px 0 0 20px; }}
    </style>
</head>
<body>
    <div class="top">
        <a class='btn' href='{home_href}'>⌂ Home</a>
        {first_btn}
        {prev_btn}
        {next_btn}
        {last_btn}
        <a class="btn" href="{original_href}" target="_self">Open original file</a>
        <a class="btn" href="{slideshow_href}" title="Slideshow from this photo">▶ Slideshow</a>
    </div>

    {media_html}

    <div class="box">
        <h3 style="margin:0 0 10px;">Information</h3>
        <div><span class="k">sha1:</span> {html_escape(str(image['sha1']))}</div>
        <div><span class="k">path:</span> {html_escape(str(rel_path))}</div>
        <div><span class="k">dimensions:</span> {html_escape(str(image['w']))}×{html_escape(str(image['h']))}</div>
        <div><span class="k">file_size:</span> {html_escape(str(image['file_size']))}</div>
        <div><span class="k">mime:</span> {html_escape(str(image['mime'] or '-'))}</div>
        <div><span class="k">duration:</span> {html_escape(_fmt_duration(image['duration'] if 'duration' in image.keys() else None))}</div>
        <div><span class="k">date:</span> {html_escape(taken_at_str)}</div>
        <div><span class="k">mtime:</span> {html_escape(mtime_str)}</div>
        <div><span class="k">added:</span> {html_escape(added_at_str)}</div>
        <div><span class="k">gps:</span> {html_escape(str(image['gps_lat']))}, {html_escape(str(image['gps_lon']))} (alt: {html_escape(str(image['gps_alt']))})</div>
        <div><span class="k">place:</span> {html_escape(str(image['city'] or '-'))}, {html_escape(str(image['region'] or '-'))}, {html_escape(str(image['country'] or '-'))} [{html_escape(str(image['country_code'] or '-'))}]</div>
        <div><span class="k">place_name:</span> {html_escape(str(image['place_name'] or '-'))}</div>
        <div><span class="k">location_source:</span> {html_escape(str(image['location_source'] or '-'))}</div>
    </div>

    <div class="box">
        <h3 style="margin:0 0 10px;">Caption</h3>
        <div><span class="k">lang:</span> {html_escape(str(caption_lang))}</div>
        <div><span class="k">model:</span> {html_escape(str(caption_model))}</div>
        <div style="margin-top:8px;">{html_escape(str(caption_text))}</div>
    </div>

    <div class="box">
        <h3 style="margin:0 0 10px;">Tags</h3>
        <ul>{tags_html}</ul>
    </div>

    <div class="box">
        <h3 style="margin:0 0 10px;">Jobs</h3>
        <ul>{jobs_html}</ul>
    </div>

        <script>
            (function () {{
                const prevHref = {('"' + prev_href + '"') if prev_href else 'null'};
                const nextHref = {('"' + next_href + '"') if next_href else 'null'};
                const firstHref = {('"' + first_swipe_href + '"') if first_swipe_href else 'null'};
                const lastHref = {('"' + last_swipe_href + '"') if last_swipe_href else 'null'};
                const originalHref = "{original_href}";

                function goPrev() {{ if (prevHref) window.location.href = prevHref; }}
                function goNext() {{ if (nextHref) window.location.href = nextHref; }}
                function goFirst() {{ if (firstHref) window.location.href = firstHref; }}
                function goLast() {{ if (lastHref) window.location.href = lastHref; }}

                document.addEventListener("keydown", (ev) => {{
                    if (ev.key === "ArrowLeft") goPrev();
                    if (ev.key === "ArrowRight") goNext();
                    if (ev.key === "Home") goFirst();
                    if (ev.key === "End") goLast();
                }});

                const img = document.getElementById("detail-photo");
                if (!img) return;
                const isVideo = img.tagName === "VIDEO";

                if (isVideo) {{
                    return;
                }}

                let startX = 0;
                let startY = 0;
                let tracking = false;
                let suppressTapUntil = 0;

                img.addEventListener("touchstart", (ev) => {{
                    const t = ev.changedTouches && ev.changedTouches[0];
                    if (!t) return;
                    tracking = true;
                    startX = t.clientX;
                    startY = t.clientY;
                }}, {{ passive: true }});

                img.addEventListener("touchend", (ev) => {{
                    if (!tracking) return;
                    tracking = false;
                    const t = ev.changedTouches && ev.changedTouches[0];
                    if (!t) return;

                    const dx = t.clientX - startX;
                    const dy = t.clientY - startY;
                    if (Math.abs(dx) < 40 || Math.abs(dx) < Math.abs(dy)) return;
                    suppressTapUntil = Date.now() + 400;
                    if (dx < 0) goNext();
                    else goPrev();
                }}, {{ passive: true }});

                img.addEventListener("click", (ev) => {{
                    if (Date.now() < suppressTapUntil) {{
                        ev.preventDefault();
                        return;
                    }}
                    window.location.href = originalHref;
                }});
            }})();
        </script>
</body>
</html>
"""


@app.get("/viewer/{sha1}", response_class=HTMLResponse)
def photo_viewer(
        request: Request,
        sha1: str,
        ctx: str = Query(default="", min_length=0),
        pos: int = Query(default=-1),
    ret: str = Query(default="", min_length=0),
    tv: str = Query(default="", min_length=0),
):
        is_tv, tv_cookie = tv_mode_for(request, tv)
        detail = get_photo_detail(sha1)
        if not detail:
                raise HTTPException(404, "photo not found")

        image = detail["image"]
        mime_value = str(image["mime"] or "").lower()
        rel_path = image["path"] or ""
        is_video = is_video_media(Path(str(rel_path)), mime_value)
        prev_sha1 = detail["prev_sha1"]
        next_sha1 = detail["next_sha1"]
        current_pos = -1
        first_sha1 = detail["first_sha1"]
        last_sha1 = detail["last_sha1"]

        ctx_ids = load_search_context(ctx)
        if ctx_ids:
            idx = -1
            if 0 <= pos < len(ctx_ids) and ctx_ids[pos] == sha1:
                idx = pos
            else:
                try:
                    idx = ctx_ids.index(sha1)
                except ValueError:
                    idx = -1

            if idx >= 0:
                prev_sha1 = ctx_ids[idx - 1] if idx > 0 else None
                next_sha1 = ctx_ids[idx + 1] if idx < len(ctx_ids) - 1 else None
                first_sha1 = ctx_ids[0] if ctx_ids else None
                last_sha1 = ctx_ids[-1] if ctx_ids else None
                current_pos = idx
            else:
                # Context was provided but this item is not part of it:
                # avoid falling back to global DB ordering.
                prev_sha1 = None
                next_sha1 = None
                first_sha1 = None
                last_sha1 = None
                current_pos = -1

        def viewer_href(target_sha1: Optional[str], target_pos: int) -> str:
            if not target_sha1:
                return ""
            if ctx_ids and target_pos >= 0:
                href = f"/viewer/{html_escape(target_sha1)}?ctx={html_escape(ctx)}&pos={target_pos}"
            else:
                href = f"/viewer/{html_escape(target_sha1)}"
            if ret:
                href += f"&ret={quote_plus(ret)}" if "?" in href else f"?ret={quote_plus(ret)}"
            return href

        prev_href = viewer_href(prev_sha1, (current_pos - 1) if current_pos > 0 else -1)
        next_href = viewer_href(next_sha1, (current_pos + 1) if current_pos >= 0 else -1)
        first_href = viewer_href(first_sha1, 0 if current_pos >= 0 else -1)
        last_href = viewer_href(last_sha1, (len(ctx_ids) - 1) if ctx_ids else -1)
        back_href = f"/photo/{html_escape(sha1)}"
        if ctx_ids and current_pos >= 0:
            back_href = f"/photo/{html_escape(sha1)}?ctx={html_escape(ctx)}&pos={current_pos}"
        if ret:
            back_href += f"&ret={quote_plus(ret)}" if "?" in back_href else f"?ret={quote_plus(ret)}"

        # focus=<sha1> lets the home page scroll back to (and highlight) this photo
        home_href = f"/?ret={quote_plus(ret)}&focus={html_escape(sha1)}" if ret else "/"

        # Slideshow from this photo over the whole search (or the whole archive).
        self_href = viewer_href(sha1, current_pos) or f"/viewer/{html_escape(sha1)}"
        slideshow_params = {"start": sha1, "back": self_href}
        full_ctx = full_context_token(ctx) if ctx_ids else ""
        if full_ctx:
            slideshow_params = {"ctx": full_ctx, **slideshow_params}
        slideshow_href = html_escape("/slideshow?" + urlencode(slideshow_params))

        media_html = (
            f"<video id='viewer-media' class='viewer-media' src='/img/{html_escape(sha1)}'{lite_poster(sha1)} controls playsinline autoplay preload='metadata'></video>"
            if is_video
            else f"<img id='viewer-media' class='viewer-media' src='{html_escape(display_src(sha1))}' alt='photo' />"
        )
        # Neighbouring photos the browser fetches in advance (no wait on ← / →).
        neighbour_video = fetch_mimes([x for x in (next_sha1, prev_sha1) if x])
        preload_srcs = " ".join(
            display_src(x) for x in (next_sha1, prev_sha1) if x and not neighbour_video.get(x, False)
        )
        media_html += (
            f"<span id='viewer-preload' hidden data-srcs='{html_escape(preload_srcs)}'"
            f" data-slideshow='{slideshow_href}' data-original='/img/{html_escape(sha1)}'></span>"
        )

        return html_page(f"""<!doctype html>
<html lang="it-IT">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Viewer {html_escape(sha1)}</title>
    <style>
        html, body {{ margin: 0; height: 100%; background: #000; overflow: hidden; }}
        .wrap {{ position: fixed; inset: 0; display: flex; align-items: center; justify-content: center; }}
        .viewer-media {{ width: 100%; height: 100%; object-fit: contain; user-select: none; -webkit-user-drag: none; }}
        .top {{ position: fixed; top: 10px; left: 10px; right: 10px; display: flex; justify-content: space-between; gap: 8px; z-index: 10; }}
        .btn {{ border: 1px solid rgba(255,255,255,.35); border-radius: 999px; padding: 8px 12px; text-decoration: none; color: #fff; background: rgba(0,0,0,.45); font-size: 14px; }}
        .btn.disabled {{ opacity: .45; pointer-events: none; }}
        .side {{ position: fixed; top: 0; bottom: 0; width: 22%; z-index: 5; }}
        .side.left {{ left: 0; }}
        .side.right {{ right: 0; }}
        .top {{ transition: opacity .4s; }}
        body.idle {{ cursor: none; }}
        body.idle .top {{ opacity: 0; pointer-events: none; }}
        .btn:focus-visible {{ outline: 3px solid #fff; outline-offset: 2px; }}
        body.tv .btn {{ font-size: 22px; padding: 12px 20px; }}
    </style>
</head>
<body class="{'tv' if is_tv else ''}">
    <div class="top">
        <div style="display:flex; gap:8px;">
            <a id="home-btn" class="btn" href="{home_href}" title="Back to the grid (Back / Esc)">⌂ Home</a>
            <a id="back-btn" class="btn" href="{back_href}">← Dettaglio</a>
        </div>
        <div style="display:flex; gap:8px;">
            <a id="slideshow-btn" class="btn" href="{slideshow_href}" title="Slideshow from this photo (OK / Enter)">▶ Slideshow</a>
            <a id="original-btn" class="btn" href="/img/{html_escape(sha1)}" target="_blank" rel="noopener" title="Original file at full resolution">Original</a>
            <button id="fullscreen-btn" class="btn" type="button" title="Fullscreen (F / ▲)">⛶</button>
            <a id="nav-first" class="btn {'disabled' if not first_href else ''}" href="{first_href or '#'}">⏮</a>
            <a id="nav-prev" class="btn {'disabled' if not prev_href else ''}" href="{prev_href or '#'}">←</a>
            <a id="nav-next" class="btn {'disabled' if not next_href else ''}" href="{next_href or '#'}">→</a>
            <a id="nav-last" class="btn {'disabled' if not last_href else ''}" href="{last_href or '#'}">⏭</a>
        </div>
    </div>

    <a id="side-left" class="side left" href="{prev_href or '#'}" {'style="pointer-events:none"' if not prev_href else ''}></a>
    <a id="side-right" class="side right" href="{next_href or '#'}" {'style="pointer-events:none"' if not next_href else ''}></a>

    <div class="wrap" id="viewer-wrap">
        {media_html}
    </div>

    <script>
        (function () {{
            let prevHref = {('"' + prev_href + '"') if prev_href else 'null'};
            let nextHref = {('"' + next_href + '"') if next_href else 'null'};
            let firstHref = {('"' + first_href + '"') if first_href else 'null'};
            let lastHref = {('"' + last_href + '"') if last_href else 'null'};
            let backHref = "{back_href}";
            const fullscreenBtn = document.getElementById("fullscreen-btn");

            let startX = 0;
            let startY = 0;
            let tracking = false;
            let suppressTapUntil = 0;

            const normalizeHref = (href) => href && href !== "#" ? href : null;
            prevHref = normalizeHref(prevHref);
            nextHref = normalizeHref(nextHref);
            firstHref = normalizeHref(firstHref);
            lastHref = normalizeHref(lastHref);

            function setAnchorHref(id, href) {{
                const el = document.getElementById(id);
                if (!(el instanceof HTMLAnchorElement)) return;
                const normalized = normalizeHref(href);
                if (normalized) {{
                    el.setAttribute("href", normalized);
                    el.classList.remove("disabled");
                    el.style.pointerEvents = "auto";
                }} else {{
                    el.setAttribute("href", "#");
                    el.classList.add("disabled");
                    el.style.pointerEvents = "none";
                }}
            }}

            function extractHref(doc, id) {{
                const el = doc.getElementById(id);
                if (!(el instanceof HTMLAnchorElement)) return null;
                return normalizeHref(el.getAttribute("href") || "");
            }}

            async function navigateKeepingFullscreen(href, pushState = true) {{
                const targetHref = normalizeHref(href);
                if (!targetHref) return;

                try {{
                    const res = await fetch(targetHref, {{ credentials: "same-origin" }});
                    if (!res.ok) {{
                        window.location.href = targetHref;
                        return;
                    }}

                    const html = await res.text();
                    const parser = new DOMParser();
                    const doc = parser.parseFromString(html, "text/html");
                    const newWrap = doc.getElementById("viewer-wrap");
                    const wrap = document.getElementById("viewer-wrap");
                    if (!newWrap || !wrap) {{
                        window.location.href = targetHref;
                        return;
                    }}

                    wrap.innerHTML = newWrap.innerHTML;
                    syncFromPreloadInfo();

                    prevHref = extractHref(doc, "nav-prev");
                    nextHref = extractHref(doc, "nav-next");
                    firstHref = extractHref(doc, "nav-first");
                    lastHref = extractHref(doc, "nav-last");
                    backHref = extractHref(doc, "back-btn") || backHref;
                    const homeHref = extractHref(doc, "home-btn");

                    setAnchorHref("nav-prev", prevHref);
                    setAnchorHref("nav-next", nextHref);
                    setAnchorHref("nav-first", firstHref);
                    setAnchorHref("nav-last", lastHref);
                    setAnchorHref("side-left", prevHref);
                    setAnchorHref("side-right", nextHref);
                    setAnchorHref("back-btn", backHref);
                    setAnchorHref("home-btn", homeHref);

                    const media = document.getElementById("viewer-media");
                    if (media instanceof HTMLVideoElement) {{
                        media.play().catch(() => {{}});
                    }}

                    document.title = doc.title || document.title;
                    if (pushState) {{
                        window.history.pushState({{}}, "", targetHref);
                    }}
                }} catch (_err) {{
                    window.location.href = targetHref;
                }}
            }}

            function goPrev() {{ if (prevHref) navigateKeepingFullscreen(prevHref); }}
            function goNext() {{ if (nextHref) navigateKeepingFullscreen(nextHref); }}
            function goFirst() {{ if (firstHref) navigateKeepingFullscreen(firstHref); }}
            function goLast() {{ if (lastHref) navigateKeepingFullscreen(lastHref); }}
            async function toggleFullscreen() {{
                const doc = document;
                const el = document.documentElement;
                const isFs = !!(doc.fullscreenElement || doc.webkitFullscreenElement || doc.msFullscreenElement);
                try {{
                    if (isFs) {{
                        if (doc.exitFullscreen) await doc.exitFullscreen();
                        else if (doc.webkitExitFullscreen) doc.webkitExitFullscreen();
                        else if (doc.msExitFullscreen) doc.msExitFullscreen();
                    }} else {{
                        if (el.requestFullscreen) await el.requestFullscreen();
                        else if (el.webkitRequestFullscreen) el.webkitRequestFullscreen();
                        else if (el.msRequestFullscreen) el.msRequestFullscreen();
                    }}
                }} catch (_err) {{
                    // ignore: browser may refuse fullscreen or not support it
                }}
            }}

            function goHome() {{
                const el = document.getElementById("home-btn");
                window.location.href = (el && el.getAttribute("href")) || "/";
            }}
            function goSlideshow() {{
                const el = document.getElementById("slideshow-btn");
                const href = el && el.getAttribute("href");
                if (href) window.location.href = href;
            }}

            document.addEventListener("keydown", (ev) => {{
                const k = ev.key || "";
                const onControl = document.activeElement && document.activeElement !== document.body
                    && document.activeElement.closest && document.activeElement.closest("a, button, video");
                if (k === "ArrowLeft") goPrev();
                else if (k === "ArrowRight") goNext();
                else if (k === "Home") goFirst();
                else if (k === "End") goLast();
                else if (k.toLowerCase() === "f") toggleFullscreen();
                else if (k === "ArrowUp" && !onControl) {{ ev.preventDefault(); toggleFullscreen(); }}
                // OK on the remote / Enter: start the slideshow (unless a button has focus).
                else if (k === "Enter" && !onControl) {{ ev.preventDefault(); goSlideshow(); }}
                // Back on LG webOS remotes is keyCode 461.
                else if (ev.keyCode === 461 || k === "GoBack" || k === "BrowserBack" || k === "Escape") {{
                    ev.preventDefault();
                    goHome();
                }}
            }});

            // Hide controls and cursor after a few seconds without input
            // (always on TV, in fullscreen elsewhere).
            let idleTimer = null;
            const isTv = document.body.classList.contains("tv");
            function wake() {{
                document.body.classList.remove("idle");
                clearTimeout(idleTimer);
                idleTimer = setTimeout(() => {{
                    if (isTv || document.fullscreenElement || document.webkitFullscreenElement) {{
                        document.body.classList.add("idle");
                    }}
                }}, 3000);
            }}
            ["mousemove", "pointerdown", "keydown", "touchstart"].forEach((t) => document.addEventListener(t, wake, {{ passive: true }}));
            document.addEventListener("fullscreenchange", wake);
            wake();

            // Fetch the neighbouring photos in advance; keep the ▶ / Original links in sync.
            const preloaded = [];
            function syncFromPreloadInfo() {{
                const info = document.getElementById("viewer-preload");
                if (!info) return;
                const slideshow = info.getAttribute("data-slideshow");
                const original = info.getAttribute("data-original");
                const sBtn = document.getElementById("slideshow-btn");
                const oBtn = document.getElementById("original-btn");
                if (sBtn && slideshow) sBtn.setAttribute("href", slideshow);
                if (oBtn && original) oBtn.setAttribute("href", original);
                (info.getAttribute("data-srcs") || "").split(" ").filter(Boolean).forEach((src) => {{
                    const im = new Image();
                    im.src = src;
                    preloaded.push(im);
                    if (preloaded.length > 6) preloaded.shift();
                }});
            }}
            syncFromPreloadInfo();

            const wrap = document.getElementById("viewer-wrap");
            if (!wrap) return;

            function interceptAnchorNavigation(id) {{
                const el = document.getElementById(id);
                if (!(el instanceof HTMLAnchorElement)) return;
                el.addEventListener("click", (ev) => {{
                    const href = normalizeHref(el.getAttribute("href") || "");
                    if (!href) return;
                    ev.preventDefault();
                    navigateKeepingFullscreen(href);
                }});
            }}

            interceptAnchorNavigation("home-btn");
            interceptAnchorNavigation("back-btn");
            interceptAnchorNavigation("nav-first");
            interceptAnchorNavigation("nav-prev");
            interceptAnchorNavigation("nav-next");
            interceptAnchorNavigation("nav-last");
            interceptAnchorNavigation("side-left");
            interceptAnchorNavigation("side-right");

            window.addEventListener("popstate", () => {{
                navigateKeepingFullscreen(window.location.href, false);
            }});

            if (fullscreenBtn) {{
                fullscreenBtn.addEventListener("click", (ev) => {{
                    ev.preventDefault();
                    toggleFullscreen();
                }});
            }}

            wrap.addEventListener("touchstart", (ev) => {{
                const t = ev.changedTouches && ev.changedTouches[0];
                if (!t) return;
                tracking = true;
                startX = t.clientX;
                startY = t.clientY;
            }}, {{ passive: true }});

            wrap.addEventListener("touchend", (ev) => {{
                if (!tracking) return;
                const t = ev.changedTouches && ev.changedTouches[0];
                tracking = false;
                if (!t) return;

                const dx = t.clientX - startX;
                const dy = t.clientY - startY;
                if (Math.abs(dx) < 40 || Math.abs(dx) < Math.abs(dy)) return;
                suppressTapUntil = Date.now() + 400;
                if (dx < 0) goNext();
                else goPrev();
            }}, {{ passive: true }});

            wrap.addEventListener("click", (ev) => {{
                if (Date.now() < suppressTapUntil) {{
                    ev.preventDefault();
                    return;
                }}
                if (ev.target && ev.target.closest && ev.target.closest("video")) {{
                    return;
                }}
                navigateKeepingFullscreen(backHref);
            }});
        }})();
    </script>
</body>
</html>
""", tv_cookie)


@app.post("/api/slideshow_context")
def api_slideshow_context(payload: Dict[str, Any] = Body(...)):
    """Store an explicit list of ids (e.g. the selected photos) for a slideshow."""
    ids = payload.get("ids") if isinstance(payload, dict) else None
    if not isinstance(ids, list):
        raise HTTPException(400, "payload must contain 'ids' list")
    cleaned = [str(x).strip().lower() for x in ids if re.fullmatch(r"[0-9a-fA-F]{40}", str(x).strip())]
    if not cleaned:
        raise HTTPException(400, "no valid ids provided")
    return {"ctx": store_search_context(cleaned)}


SLIDESHOW_CSS = """
    * { box-sizing: border-box; }
    html, body { margin: 0; height: 100%; background: #000; overflow: hidden; color: #fff;
      font-family: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
    .layer { position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
      opacity: 0; transition: opacity .9s ease; }
    .layer.on { opacity: 1; }
    .media { width: 100%; height: 100%; object-fit: contain; user-select: none; -webkit-user-drag: none; }
    #stage { position: fixed; inset: 0; z-index: 5; }
    .bar { position: fixed; top: 0; left: 0; right: 0; z-index: 10; display: flex; align-items: center;
      justify-content: space-between; gap: 10px; padding: 14px 16px 30px;
      background: linear-gradient(rgba(0,0,0,.6), transparent); transition: opacity .4s; }
    .bar .group { display: flex; gap: 8px; align-items: center; }
    .btn { font: inherit; font-size: 15px; color: #fff; background: rgba(0,0,0,.45); cursor: pointer;
      border: 1px solid rgba(255,255,255,.35); border-radius: 999px; padding: 8px 14px; min-width: 42px; }
    .btn:hover, .btn:focus-visible { background: rgba(255,255,255,.18); outline: none; border-color: #fff; }
    .pill { font-size: 14px; opacity: .9; font-variant-numeric: tabular-nums; padding: 0 6px; }
    /* Phones in portrait: compact buttons on two rows, playback controls centred
       on the second one; the rows scroll sideways if they still don't fit. */
    @media (max-width: 560px) {
      .bar { flex-wrap: wrap; gap: 8px 6px; padding: 10px 10px 24px; }
      .bar .group { gap: 6px; max-width: 100%; overflow-x: auto; scrollbar-width: none; }
      .bar .group::-webkit-scrollbar { display: none; }
      .bar .group:nth-child(2) { order: 3; flex-basis: 100%; justify-content: center; }
      .btn { font-size: 14px; padding: 7px 10px; min-width: 38px; flex-shrink: 0; }
      .btn .label { display: none; }
      .pill { font-size: 13px; padding: 0 2px; flex-shrink: 0; }
    }
    .info { position: fixed; left: 28px; bottom: 24px; z-index: 6; max-width: 70vw; pointer-events: none;
      font-size: 18px; line-height: 1.35; text-shadow: 0 1px 4px rgba(0,0,0,.9), 0 0 18px rgba(0,0,0,.6);
      transition: opacity .4s; }
    .info .date { font-weight: 700; }
    .info .place { opacity: .9; }
    .info.hidden { opacity: 0; }
    .flash { position: fixed; left: 50%; top: 50%; transform: translate(-50%, -50%); z-index: 20;
      background: rgba(0,0,0,.6); border-radius: 18px; padding: 16px 26px; font-size: 22px;
      opacity: 0; transition: opacity .25s; pointer-events: none; white-space: nowrap; }
    .flash.show { opacity: 1; }
    .hint { position: fixed; left: 50%; bottom: 28px; transform: translateX(-50%); z-index: 15;
      background: rgba(0,0,0,.65); border-radius: 14px; padding: 10px 18px; font-size: 14px; opacity: .95;
      transition: opacity .6s; pointer-events: none; text-align: center; max-width: 92vw; }
    .hint.gone { opacity: 0; }
    .message { position: fixed; inset: 0; display: grid; place-items: center; text-align: center; z-index: 30; }
    /* display: grid would override [hidden]: the empty layer would swallow every click. */
    .message[hidden] { display: none; }
    .message a { color: #b9b0ff; }
    body.idle { cursor: none; }
    body.idle .bar { opacity: 0; pointer-events: none; }
    body.tv .btn { font-size: 22px; padding: 12px 20px; min-width: 60px; }
    body.tv .pill { font-size: 20px; }
    body.tv .info { font-size: 26px; left: 48px; bottom: 40px; }
    body.tv .hint { font-size: 20px; }
    body.tv .flash { font-size: 30px; }
"""


SLIDESHOW_JS = r"""
(function () {
  const CFG = JSON.parse(document.getElementById("slideshow-config").textContent);
  const PREF_KEY = "photoai.slideshow";
  const STEPS = [3, 5, 8, 10, 15, 20, 30, 45, 60];
  const $ = (id) => document.getElementById(id);
  const esc = (v) => String(v).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));

  let prefs = {};
  try { prefs = JSON.parse(localStorage.getItem(PREF_KEY) || "{}") || {}; } catch (e) { prefs = {}; }
  const savePrefs = () => { try { localStorage.setItem(PREF_KEY, JSON.stringify(prefs)); } catch (e) {} };
  const pick = (urlVal, prefVal, dflt) => (urlVal !== "" && urlVal != null) ? urlVal : (prefVal != null ? prefVal : dflt);

  let interval = parseInt(pick(CFG.interval, prefs.interval, 8), 10);
  if (!(interval >= 2 && interval <= 600)) interval = 8;
  const orderMode = String(pick(CFG.order, prefs.order, "original"));
  const videoMode = String(pick(CFG.videos, prefs.videos, "skip"));
  let showInfo = String(pick(CFG.info, prefs.info, "1")) !== "0";

  // Resolution: ?max= if given, else the configured display size on every
  // device, so that a single set of resized copies is cached.
  let maxSide = parseInt(CFG.max || 0, 10);
  if (!(maxSide > 0)) maxSide = CFG.displayMax;

  let items = CFG.items || [];
  if (videoMode !== "play") items = items.filter((it) => !it[1]);

  const order = items.map((_, i) => i);
  let startIdx = CFG.start ? items.findIndex((it) => it[0] === CFG.start) : -1;
  if (orderMode === "shuffle") {
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    if (startIdx >= 0) {
      order.splice(order.indexOf(startIdx), 1);
      order.unshift(startIdx);
    }
    startIdx = 0;
  }
  let pos = Math.max(0, startIdx);

  const layers = [$("layer-a"), $("layer-b")];
  let front = 0, token = 0, failures = 0, timer = null;
  let playing = true, userActivated = false, fsAsked = false;
  const cache = new Map();

  function message(html) {
    const m = $("message");
    m.innerHTML = html;
    m.hidden = false;
  }
  if (CFG.error) { message(CFG.error); return; }
  if (!order.length) {
    message(`<div><p>Nothing to show${videoMode !== "play" && (CFG.items || []).length ? " (only videos, and videos are skipped)" : ""}.</p><p><a href="${esc(CFG.back)}">Back</a></p></div>`);
    return;
  }

  const imgSrc = (sha1) => `/img/${sha1}?max=${maxSide}`;
  function loadImage(sha1) {
    if (cache.has(sha1)) return cache.get(sha1);
    const p = new Promise((resolve, reject) => {
      const im = new Image();
      im.decoding = "async";
      im.onload = () => {
        const d = im.decode ? im.decode().catch(() => {}) : Promise.resolve();
        d.then(() => resolve(im));
      };
      im.onerror = () => reject(new Error("load failed"));
      im.src = imgSrc(sha1);
    });
    cache.set(sha1, p);
    p.catch(() => cache.delete(sha1));
    while (cache.size > 8) cache.delete(cache.keys().next().value);
    return p;
  }
  const itemAt = (p) => items[order[((p % order.length) + order.length) % order.length]];
  function preloadAround() {
    [1, 2, -1].forEach((d) => {
      const it = itemAt(pos + d);
      if (it && !it[1]) loadImage(it[0]).catch(() => {});
    });
  }

  function flash(text) {
    const f = $("flash");
    f.textContent = text;
    f.classList.add("show");
    clearTimeout(flash.t);
    flash.t = setTimeout(() => f.classList.remove("show"), 1100);
  }

  function updateInfo(it) {
    $("info-date").textContent = it[2] || "";
    $("info-place").textContent = it[3] || "";
    $("info").classList.toggle("hidden", !showInfo || (!it[2] && !it[3]));
    $("counter").textContent = `${pos + 1} / ${order.length}`;
  }
  function updateButtons() {
    $("play-btn").textContent = playing ? "⏸" : "▶";
    $("interval-label").textContent = `${interval} s`;
  }

  function currentVideo() {
    const v = layers[front].querySelector("video");
    return v instanceof HTMLVideoElement ? v : null;
  }

  function schedule() {
    clearTimeout(timer);
    if (!playing || order.length < 2 || currentVideo()) return;
    timer = setTimeout(() => go(1), interval * 1000);
  }

  function startVideo(v, my) {
    v.addEventListener("ended", () => { if (my === token && playing) go(1); });
    v.addEventListener("error", () => { if (my === token) go(1); });
    if (!playing) return;
    v.muted = !userActivated;
    v.play().catch(() => { v.muted = true; v.play().catch(() => {}); });
  }

  async function show(newPos, dir) {
    const my = ++token;
    clearTimeout(timer);
    pos = ((newPos % order.length) + order.length) % order.length;
    const it = itemAt(pos);
    let el;
    if (it[1]) {
      el = document.createElement("video");
      el.src = `/img/${it[0]}`;
      el.playsInline = true;
      el.preload = "auto";
    } else {
      try {
        el = await loadImage(it[0]);
        cache.delete(it[0]);  // this element goes into the page: don't hand it out again
      } catch (e) {
        if (my !== token) return;
        if (++failures >= order.length) { message("<p>No photo could be loaded.</p>"); return; }
        show(pos + (dir || 1), dir);
        return;
      }
      if (my !== token) return;
    }
    failures = 0;
    el.className = "media";
    el.alt = "";
    const old = layers[front];
    const next = layers[1 - front];
    next.replaceChildren(el);
    next.classList.add("on");
    old.classList.remove("on");
    front = 1 - front;
    setTimeout(() => {
      if (old.classList.contains("on")) return;
      old.querySelectorAll("video").forEach((v) => { v.pause(); v.removeAttribute("src"); v.load(); });
      old.replaceChildren();
    }, 1000);
    updateInfo(it);
    if (it[1]) startVideo(el, my); else schedule();
    preloadAround();
  }

  const go = (d) => show(pos + d, d);

  function setPlaying(v) {
    playing = v;
    const vid = currentVideo();
    if (playing) {
      if (vid) {
        if (vid.ended) go(1);
        else vid.play().catch(() => { vid.muted = true; vid.play().catch(() => {}); });
      } else schedule();
    } else {
      clearTimeout(timer);
      if (vid) vid.pause();
    }
    updateButtons();
    flash(playing ? "▶" : "⏸ Paused");
  }

  function changeInterval(delta) {
    let idx = STEPS.findIndex((s) => s >= interval);
    if (idx < 0) idx = STEPS.length - 1;
    if (delta > 0) idx = STEPS[idx] > interval ? idx : Math.min(idx + 1, STEPS.length - 1);
    else idx = Math.max(idx - 1, 0);
    interval = STEPS[idx];
    prefs.interval = interval;
    savePrefs();
    updateButtons();
    flash(`⏱ ${interval} s`);
    schedule();
  }

  function toggleInfo() {
    showInfo = !showInfo;
    prefs.info = showInfo ? "1" : "0";
    savePrefs();
    updateInfo(itemAt(pos));
    flash(showInfo ? "Info on" : "Info off");
  }

  const isFullscreen = () => !!(document.fullscreenElement || document.webkitFullscreenElement);
  const canFullscreen = () => !!(document.documentElement.requestFullscreen || document.documentElement.webkitRequestFullscreen);
  async function toggleFullscreen() {
    try {
      if (isFullscreen()) {
        if (document.exitFullscreen) await document.exitFullscreen();
        else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
      } else {
        const el = document.documentElement;
        if (el.requestFullscreen) await el.requestFullscreen();
        else if (el.webkitRequestFullscreen) el.webkitRequestFullscreen();
      }
    } catch (e) { /* the browser may refuse */ }
  }

  // OK / Enter / click in the middle: the first time it enters fullscreen
  // (browsers only allow it after a key press or click), then play/pause.
  function okPressed() {
    if (!fsAsked && !isFullscreen() && canFullscreen()) {
      fsAsked = true;
      toggleFullscreen();
      return;
    }
    setPlaying(!playing);
  }

  function exit() {
    let url = CFG.back || "/";
    const it = itemAt(pos);
    if (it && (url === "/" || url.startsWith("/?"))) url += (url.includes("?") ? "&" : "?") + "focus=" + it[0];
    window.location.href = url;
  }

  // Toolbar and cursor hide after a few seconds without input.
  let idleTimer = null;
  function wake() {
    document.body.classList.remove("idle");
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => document.body.classList.add("idle"), 3000);
  }

  function activate() {
    if (userActivated) return;
    userActivated = true;
    const v = currentVideo();
    if (v && v.muted) v.muted = false;
  }

  document.addEventListener("keydown", (ev) => {
    const k = ev.key, c = ev.keyCode;
    wokeBar = false;
    activate();
    wake();
    let handled = true;
    if (k === "ArrowRight" || k === "MediaTrackNext" || c === 417) go(1);
    else if (k === "ArrowLeft" || k === "MediaTrackPrevious" || c === 412) go(-1);
    // Enter/Space on a focused button press that button, not OK.
    else if ((k === "Enter" || k === " ") && document.activeElement && document.activeElement.matches("button")) handled = false;
    else if (k === "Enter" || k === " " || k === "MediaPlayPause") okPressed();
    else if (k === "MediaPlay" || c === 415) setPlaying(true);
    else if (k === "MediaPause" || c === 19) setPlaying(false);
    else if (k === "ArrowUp") changeInterval(1);
    else if (k === "ArrowDown") changeInterval(-1);
    else if (k === "Escape" || k === "Backspace" || k === "GoBack" || k === "BrowserBack" || c === 461) exit();
    else if (k === "i" || k === "I" || c === 405) toggleInfo();
    else if (k === "f" || k === "F") toggleFullscreen();
    else handled = false;
    if (handled) ev.preventDefault();
  });

  // A tap or click while the bar is hidden only brings the bar back, on the
  // stage (it would go to prev/next/pause) and on the buttons alike (the user
  // could not see what they were tapping). Captured before wake() clears idle.
  let wokeBar = false;
  window.addEventListener("pointerdown", () => { wokeBar = document.body.classList.contains("idle"); }, { capture: true, passive: true });
  ["mousemove", "pointerdown", "touchstart"].forEach((t) => document.addEventListener(t, wake, { passive: true }));
  document.addEventListener("pointerdown", activate, { passive: true });

  // Stage clicks: left quarter = previous, right quarter = next, middle = OK.
  let touchX = null, touchY = null, swallowClick = 0;
  const stage = $("stage");
  stage.addEventListener("click", (ev) => {
    if (Date.now() < swallowClick) return;
    if (wokeBar) { wokeBar = false; return; }
    const x = ev.clientX / window.innerWidth;
    if (x < 0.25) go(-1);
    else if (x > 0.75) go(1);
    else okPressed();
  });
  stage.addEventListener("touchstart", (ev) => {
    const t = ev.changedTouches && ev.changedTouches[0];
    if (t) { touchX = t.clientX; touchY = t.clientY; }
  }, { passive: true });
  stage.addEventListener("touchend", (ev) => {
    const t = ev.changedTouches && ev.changedTouches[0];
    if (!t || touchX == null) return;
    const dx = t.clientX - touchX, dy = t.clientY - touchY;
    touchX = null;
    if (Math.abs(dx) < 40 || Math.abs(dx) < Math.abs(dy)) return;
    swallowClick = Date.now() + 400;
    go(dx < 0 ? 1 : -1);
  }, { passive: true });

  const bind = (id, fn) => {
    const b = $(id);
    b.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (wokeBar) { wokeBar = false; return; }
      fn();
      b.blur();
    });
  };
  bind("exit-btn", exit);
  bind("prev-btn", () => go(-1));
  bind("play-btn", () => setPlaying(!playing));
  bind("next-btn", () => go(1));
  bind("slower-btn", () => changeInterval(1));
  bind("faster-btn", () => changeInterval(-1));
  bind("info-btn", toggleInfo);
  bind("fs-btn", toggleFullscreen);

  // Keep the screen on where the browser allows it (needs HTTPS or localhost).
  let wakeLock = null;
  async function keepAwake() {
    try {
      if ("wakeLock" in navigator && document.visibilityState === "visible") {
        wakeLock = await navigator.wakeLock.request("screen");
      }
    } catch (e) { wakeLock = null; }
  }
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") keepAwake();
    else if (playing) clearTimeout(timer);
    if (document.visibilityState === "visible" && playing) schedule();
  });
  keepAwake();

  setTimeout(() => $("hint").classList.add("gone"), 7000);
  updateButtons();
  wake();
  show(pos, 1);
})();
"""


@app.get("/slideshow", response_class=HTMLResponse)
def slideshow(
    request: Request,
    ctx: str = Query(default="", min_length=0),
    start: str = Query(default="", min_length=0),
    interval: str = Query(default="", pattern=r"^(\d{1,3})?$"),
    order: str = Query(default="", pattern="^(|original|shuffle)$"),
    videos: str = Query(default="", pattern="^(|skip|play)$"),
    info: str = Query(default="", pattern="^(|0|1)$"),
    back: str = Query(default="/", min_length=0),
    max_side: int = Query(default=0, ge=0, le=8192, alias="max"),
    tv: str = Query(default="", min_length=0),
):
    is_tv, cookie = tv_mode_for(request, tv)
    back_href = safe_local_href(back)
    error = ""
    items: List[List[Any]] = []
    if ctx.strip():
        ids = load_search_context(ctx)
        if ids is None:
            error = (
                f"<div><p>This slideshow has expired (searches are kept for "
                f"{SEARCH_CONTEXT_TTL_SEC // 60} minutes).</p>"
                f'<p><a href="{html_escape(back_href)}">Back</a> and start it again.</p></div>'
            )
        else:
            items = fetch_slideshow_items(ids)
    else:
        items = fetch_slideshow_items(all_ids_in_date_order())

    cfg = {
        "items": items,
        "start": start.strip().lower(),
        "interval": interval,
        "order": order,
        "videos": videos,
        "info": info,
        "back": back_href,
        "max": max_side,
        "displayMax": DISPLAY_MAX,
        "tv": is_tv,
        "error": error,
    }
    cfg_json = json.dumps(cfg, ensure_ascii=False).replace("</", "<\\/")
    if is_tv:
        hint = "OK: fullscreen, then pause · ◀ ▶ photos · ▲ ▼ interval · Back: exit"
    else:
        hint = "Enter/click: fullscreen, then pause · ← → photos · ↑ ↓ interval · I: info · Esc: exit"

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Slideshow · Photo AI</title>
  <style>{SLIDESHOW_CSS}</style>
</head>
<body class="{'tv' if is_tv else ''}">
  <div class="layer" id="layer-a"></div>
  <div class="layer" id="layer-b"></div>
  <div id="stage"></div>

  <div class="bar">
    <div class="group">
      <button id="exit-btn" class="btn" type="button" title="Exit (Back / Esc)">✕<span class="label"> Exit</span></button>
      <span id="counter" class="pill"></span>
    </div>
    <div class="group">
      <button id="prev-btn" class="btn" type="button" title="Previous (←)">‹</button>
      <button id="play-btn" class="btn" type="button" title="Play / pause (OK / Enter)">⏸</button>
      <button id="next-btn" class="btn" type="button" title="Next (→)">›</button>
    </div>
    <div class="group">
      <button id="faster-btn" class="btn" type="button" title="Shorter interval (↓)">−</button>
      <span id="interval-label" class="pill"></span>
      <button id="slower-btn" class="btn" type="button" title="Longer interval (↑)">+</button>
      <button id="info-btn" class="btn" type="button" title="Date and place (I)">ℹ</button>
      <button id="fs-btn" class="btn" type="button" title="Fullscreen (F)">⛶</button>
    </div>
  </div>

  <div class="info" id="info"><div class="date" id="info-date"></div><div class="place" id="info-place"></div></div>
  <div class="flash" id="flash"></div>
  <div class="hint" id="hint">{html_escape(hint)}</div>
  <div class="message" id="message" hidden></div>

  <script type="application/json" id="slideshow-config">{cfg_json}</script>
  <script>{SLIDESHOW_JS}</script>
</body>
</html>
"""
    return html_page(page, cookie)


@app.post("/api/search_by_image_html", response_class=HTMLResponse)
def search_by_image_html(
    file: UploadFile = File(...),
    k: int = Query(default=DEFAULT_K, ge=1, le=MAX_K),
):
    if LITE:
        raise HTTPException(404, "search by image is not available in lite mode")
    try:
        content = file.file.read()
        from io import BytesIO
        im = Image.open(BytesIO(content))
        im = orient_image(im)
    except Exception:
        raise HTTPException(400, "Immagine non valida")

    vec = embed_image(MODEL, PREPROCESS, DEVICE, im)

    col = chroma_collection()
    res = col.query(
        query_embeddings=[vec],
        n_results=int(min(k, MAX_K)),
        include=["metadatas", "distances"],
    )
    ids = res.get("ids", [[]])[0]
    dists = res.get("distances", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    return render_cards(ids, dists, metas)


@app.get("/thumb/{sha1}.jpg")
def thumb(sha1: str):
    p = THUMB_DIR / f"{sha1}.jpg"
    if not p.exists():
        raise HTTPException(404, "thumb not found")
    return FileResponse(str(p), media_type="image/jpeg")


@app.get("/img/{sha1}")
def img(sha1: str, max_side: int = Query(default=0, ge=0, le=8192, alias="max")):
    """
    Original media file. With ?max=N (photos only) serve a cached JPEG for N px
    (viewer/slideshow): a copy of that size, or a larger one already cached,
    else a new one at most N px; the original is served when it is already
    smaller than that.
    """
    p = None
    db_mime: Optional[str] = None
    if SQLITE_DB_PATH.exists():
        con = sqlite_connect()
        try:
            row = con.execute("SELECT path, mime FROM images WHERE sha1 = ? LIMIT 1", (sha1,)).fetchone()
        finally:
            con.close()
        if row:
            p = resolve_image_path_from_rel(row["path"])
            db_mime = str(row["mime"] or "").strip() or None

    if p is None:
        if LITE:
            raise HTTPException(404, "id not found")
        col = chroma_collection()
        got = col.get(ids=[sha1], include=["metadatas"])
        if not got.get("ids"):
            raise HTTPException(404, "id not found")
        meta = (got.get("metadatas") or [None])[0] or {}
        p = pick_image_path(meta)

    # Content is addressed by sha1, so browsers/TVs may cache it for good.
    cache_headers = {"Cache-Control": "private, max-age=31536000, immutable"}

    if not p or not p.exists():
        if LITE and not (p and is_video_media(p, db_mime)):
            # Lite copy without originals: show the resized copy (also when the
            # original is asked for), else the thumbnail. The thumbnail is not
            # cached for good, since a resized copy may be added later.
            size = min(max(max_side, 320), 8192) if max_side > 0 else DISPLAY_MAX
            resized = cached_display_copy(sha1, size, allow_smaller=True)
            if resized is not None:
                return FileResponse(str(resized), media_type="image/jpeg", headers=cache_headers)
            small = THUMB_DIR / f"{sha1}.jpg"
            if small.exists():
                return FileResponse(str(small), media_type="image/jpeg", headers={"Cache-Control": "private, no-cache"})
        raise HTTPException(404, "file missing")

    if RESTRICT_TO_PHOTOS_DIR and not within_photos_dir(p):
        raise HTTPException(403, "file outside PHOTOS_DIR")

    if max_side > 0 and not is_video_media(p, db_mime):
        max_side = min(max(max_side, 320), 8192)
        resized = ensure_display_image(sha1, p, max_side)
        if resized is not None:
            return FileResponse(str(resized), media_type="image/jpeg", headers=cache_headers)

    suffix = p.suffix.lower()
    if suffix in {".heic", ".heif"}:
        if LITE:
            # Browsers cannot show HEIC and lite mode does not convert it.
            raise HTTPException(404, "no display copy (run tools/precompute_display.py)")
        try:
            from io import BytesIO

            im = load_and_orient_image(p).convert("RGB")
            buf = BytesIO()
            im.save(buf, format="JPEG", quality=90)
            return Response(content=buf.getvalue(), media_type="image/jpeg", headers=cache_headers)
        except Exception as e:
            raise HTTPException(500, f"cannot convert HEIC/HEIF: {e}")

    # This serves the original media file. Keep the server bound to localhost.
    if db_mime:
        return FileResponse(str(p), media_type=db_mime, headers=cache_headers)
    return FileResponse(str(p), headers=cache_headers)

