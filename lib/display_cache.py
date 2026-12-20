"""Resized display copies of photos for the viewer/slideshow.

Shared by server/app.py (on demand) and tools/precompute_display.py (in bulk),
so it must not import torch, open_clip or chromadb.
Copies are cached as <cache_dir>/<max_side>/<sha1>.jpg.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

from PIL import Image, ImageFile, ImageOps

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:
    pass

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Formats a browser cannot show: they always need a JPEG copy.
NEEDS_CONVERSION = {"HEIF", "HEIC", "AVIF"}


def apply_exif_orientation(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation, falling back gracefully on missing/corrupted EXIF."""
    try:
        oriented = ImageOps.exif_transpose(img)
        return oriented if oriented is not None else img
    except Exception:
        try:
            exif_data = img._getexif() if hasattr(img, "_getexif") else None
            if exif_data and 274 in exif_data:  # 274 = Orientation tag
                rotations = {3: 180, 6: 270, 8: 90}
                angle = rotations.get(exif_data[274])
                if angle:
                    return img.rotate(angle, expand=True)
        except Exception:
            pass
        return img


def display_cache_path(cache_dir: Path, sha1: str, max_side: int) -> Path:
    return cache_dir / str(max_side) / f"{sha1}.jpg"


def make_display_image(src: Path, out: Path, max_side: int) -> bool:
    """
    Write a JPEG copy of src whose longest side is at most max_side,
    EXIF-oriented, to out (atomically). Returns False, writing nothing, when the
    original is already small enough to be served as is. Raises if src cannot
    be decoded.
    """
    with Image.open(src) as im:
        w, h = im.size
        fmt = (im.format or "").upper()
        if max(w, h) <= max_side and fmt not in NEEDS_CONVERSION:
            return False
        # JPEG: decode directly at a reduced scale (much faster on big files).
        if fmt == "JPEG":
            im.draft("RGB", (max_side, max_side))
        oriented = apply_exif_orientation(im).convert("RGB")
        oriented.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.{uuid.uuid4().hex}.tmp")
        try:
            oriented.save(tmp, "JPEG", quality=88, optimize=True, progressive=True)
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    return True
