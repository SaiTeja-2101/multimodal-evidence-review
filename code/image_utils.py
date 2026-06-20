"""Image loading, downscaling, hashing, and integrity checks.

Turns the semicolon-separated ``image_paths`` field into a list of prepared
images ready to send to Gemini as inline byte parts. Large images are
downscaled (the largest test image is ~7.2 MB) to control tokens/cost/latency.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import List

from PIL import Image, ImageFile, UnidentifiedImageError

import config

# Be tolerant of slightly truncated JPEGs rather than crashing the whole run.
ImageFile.LOAD_TRUNCATED_IMAGES = True


@dataclass
class PreparedImage:
    image_id: str          # filename without extension, e.g. "img_1"
    rel_path: str          # original path as written in the CSV
    ok: bool               # True if loaded & usable
    data: bytes = b""      # downscaled JPEG bytes (empty if not ok)
    mime: str = "image/jpeg"
    sha: str = ""          # content hash of the prepared bytes (for caching)
    error: str = ""        # reason if not ok


def parse_image_paths(image_paths: str) -> List[str]:
    """Split the semicolon-separated path field into clean relative paths."""
    if not image_paths:
        return []
    return [p.strip() for p in image_paths.split(";") if p.strip()]


def image_id_of(rel_path: str) -> str:
    """Image ID = filename without extension (e.g. img_1)."""
    return Path(rel_path).stem


def _downscale_to_jpeg(img: Image.Image) -> bytes:
    img = img.convert("RGB")
    w, h = img.size
    long_edge = max(w, h)
    if long_edge > config.IMAGE_MAX_EDGE:
        scale = config.IMAGE_MAX_EDGE / long_edge
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=config.IMAGE_JPEG_QUALITY, optimize=True)
    return buf.getvalue()


def prepare_image(rel_path: str) -> PreparedImage:
    """Resolve, validate, and downscale one image. Never raises."""
    image_id = image_id_of(rel_path)
    abs_path = (config.IMAGE_BASE_DIR / rel_path).resolve()
    if not abs_path.exists():
        return PreparedImage(image_id, rel_path, ok=False, error="file_missing")
    try:
        with Image.open(abs_path) as img:
            img.load()
            data = _downscale_to_jpeg(img)
    except (UnidentifiedImageError, OSError) as e:
        return PreparedImage(image_id, rel_path, ok=False, error=f"unreadable:{type(e).__name__}")
    sha = hashlib.sha256(data).hexdigest()[:16]
    return PreparedImage(image_id, rel_path, ok=True, data=data, sha=sha)


def prepare_images(image_paths: str) -> List[PreparedImage]:
    """Prepare all images for a claim (capped by MAX_IMAGES_PER_CLAIM)."""
    rels = parse_image_paths(image_paths)[: config.MAX_IMAGES_PER_CLAIM]
    return [prepare_image(r) for r in rels]


def usable(images: List[PreparedImage]) -> List[PreparedImage]:
    return [im for im in images if im.ok]


def claim_image_signature(images: List[PreparedImage]) -> str:
    """Stable hash over the prepared image bytes — part of the cache key."""
    h = hashlib.sha256()
    for im in images:
        h.update((im.image_id + "|" + (im.sha or im.error) + ";").encode())
    return h.hexdigest()[:16]
