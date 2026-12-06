"""AquaGuard AI — Phase 5: Upload Validation, Path Sanitization & Security Helpers.

Provides modular security guards for FastAPI routes without duplicating logic
across image and video inference endpoints:
- Filename sanitization (removing directory traversal segments & control chars).
- Extension, MIME content-type, and magic-byte file signature verification.
- Chunked upload streaming with strict byte-size limits (HTTP 413 on overflow).
- Safe sample path canonicalization restricted to whitelisted project asset dirs.
- Stale temporary upload cleanup and sanitized public path formatting.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Any, BinaryIO, Iterator, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

SAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

ALLOWED_IMAGE_MIMES = {
    ".jpg": {"image/jpeg", "image/jpg", "application/octet-stream"},
    ".jpeg": {"image/jpeg", "image/jpg", "application/octet-stream"},
    ".png": {"image/png", "application/octet-stream"},
    ".bmp": {"image/bmp", "image/x-ms-bmp", "application/octet-stream"},
    ".webp": {"image/webp", "application/octet-stream"},
    ".tif": {"image/tiff", "application/octet-stream"},
    ".tiff": {"image/tiff", "application/octet-stream"},
}

ALLOWED_VIDEO_MIMES = {
    ".mp4": {"video/mp4", "application/octet-stream"},
    ".mov": {"video/quicktime", "video/mp4", "application/octet-stream"},
    ".avi": {"video/x-msvideo", "video/avi", "video/msvideo", "application/octet-stream"},
    ".mkv": {"video/x-matroska", "video/webm", "application/octet-stream"},
}


class UploadTooLargeError(ValueError):
    """Raised when an uploaded stream exceeds the configured size budget."""


def sanitize_filename(filename: Optional[str], fallback: str = "upload") -> str:
    """Strips directory components and unsafe characters from user-supplied filenames."""
    raw = str(filename or "").strip()
    if not raw:
        return fallback
    # Split on both POSIX and Windows separators regardless of host OS
    base = re.split(r"[/\\]+", raw)[-1]
    cleaned = SAFE_FILENAME_CHARS_RE.sub("_", base).strip("._")
    return cleaned[:120] if cleaned else fallback


def check_magic_bytes(header: bytes, ext: str, media_kind: str) -> bool:
    """Verifies binary file signature matches the declared extension."""
    if not header:
        return False
    ext = ext.lower()
    if media_kind == "image":
        if ext in (".jpg", ".jpeg"):
            return header.startswith(b"\xff\xd8\xff")
        if ext == ".png":
            return header.startswith(b"\x89PNG\r\n\x1a\n")
        if ext == ".bmp":
            return header.startswith(b"BM")
        if ext == ".webp":
            return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP"
        if ext in (".tif", ".tiff"):
            return len(header) >= 4 and header[:4] in (b"II*\x00", b"MM\x00*")
        return False

    if media_kind == "video":
        if ext in (".mp4", ".mov"):
            return len(header) >= 8 and header[4:8] in (
                b"ftyp",
                b"moov",
                b"mdat",
                b"wide",
                b"free",
                b"skip",
                b"uuid",
                b"styp",
            )
        if ext == ".avi":
            return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI "
        if ext == ".mkv":
            return len(header) >= 4 and header[:4] == b"\x1a\x45\xdf\xa3"
        return False

    return False


def save_and_validate_upload(
    file_obj: BinaryIO,
    filename: Optional[str],
    content_type: Optional[str],
    dest_dir: Path,
    media_kind: str,
    max_bytes: int,
) -> Tuple[Path, str, int]:
    """
    Validates extension, optional MIME content type, magic bytes, and byte budget,
    writing into a unique server-generated filename inside `dest_dir`.
    Returns (saved_path, sanitized_original_name, total_bytes).
    """
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()

    if media_kind == "image":
        allowed_exts = ALLOWED_IMAGE_EXTENSIONS
        allowed_mimes = ALLOWED_IMAGE_MIMES
        label = "image"
    elif media_kind == "video":
        allowed_exts = ALLOWED_VIDEO_EXTENSIONS
        allowed_mimes = ALLOWED_VIDEO_MIMES
        label = "video"
    else:
        raise ValueError(f"Unsupported media_kind: {media_kind}")

    if ext not in allowed_exts:
        raise ValueError(
            f"Unsupported {label} format '{ext}'. Allowed formats are {', '.join(sorted(allowed_exts))}."
        )

    if content_type:
        mime = content_type.split(";")[0].strip().lower()
        if mime and mime not in allowed_mimes.get(ext, set()):
            raise ValueError(
                f"Content-Type '{mime}' does not match declared {label} extension '{ext}'."
            )

    dest_dir.mkdir(parents=True, exist_ok=True)
    temp_path = dest_dir / f"upload_{uuid.uuid4().hex[:10]}{ext}"
    chunk_size = 64 * 1024
    total_bytes = 0
    header_checked = False
    header_buf = bytearray()

    try:
        file_obj.seek(0)
    except Exception:
        pass

    try:
        with open(temp_path, "wb") as out_f:
            while True:
                chunk = file_obj.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise UploadTooLargeError(
                        f"Uploaded {label} exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
                    )
                if not header_checked:
                    header_buf.extend(chunk[: max(0, 32 - len(header_buf))])
                    if len(header_buf) >= 32:
                        if not check_magic_bytes(bytes(header_buf), ext, media_kind):
                            raise ValueError(
                                f"Uploaded file content does not match a valid {ext} {label} header."
                            )
                        header_checked = True
                out_f.write(chunk)

        if total_bytes == 0:
            raise ValueError(f"Uploaded {label} file is empty (0 bytes).")
        if not header_checked and not check_magic_bytes(bytes(header_buf), ext, media_kind):
            raise ValueError(
                f"Uploaded file content does not match a valid {ext} {label} header."
            )
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise

    return temp_path, safe_name, total_bytes


def resolve_safe_sample_path(
    sample_path: str,
    project_root: Path,
    allowed_roots: Sequence[Path],
) -> Path:
    """
    Canonicalizes `sample_path` and verifies it lies strictly inside an allowed
    sample/dataset root, preventing path traversal and arbitrary file disclosure.
    """
    raw = str(sample_path or "").strip()
    if not raw or "\x00" in raw:
        raise ValueError("Invalid sample path.")

    candidate = Path(raw)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (project_root / candidate).resolve()

    for root in allowed_roots:
        root_resolved = root.resolve()
        try:
            if resolved.is_relative_to(root_resolved):
                if not resolved.exists() or not resolved.is_file():
                    raise FileNotFoundError(f"Sample file does not exist: {raw}")
                return resolved
        except ValueError:
            continue

    raise PermissionError("Access denied: sample_path must stay within approved sample/dataset directories.")


def to_public_relative_path(path: Path, project_root: Path) -> str:
    """Formats a path safely as a workspace-relative POSIX string when inside project_root."""
    try:
        return str(path.resolve().relative_to(project_root.resolve())).replace("\\", "/")
    except ValueError:
        return path.name


_ACTIVE_UPLOADS_LOCK = threading.Lock()
_ACTIVE_UPLOADS: set[Path] = set()


@contextmanager
def active_upload_guard(path: Optional[Path]) -> Iterator[None]:
    """Marks an uploaded temporary file as actively in use during request processing."""
    if path is None:
        yield
        return
    resolved = path.resolve()
    with _ACTIVE_UPLOADS_LOCK:
        _ACTIVE_UPLOADS.add(resolved)
    try:
        yield
    finally:
        with _ACTIVE_UPLOADS_LOCK:
            _ACTIVE_UPLOADS.discard(resolved)


def cleanup_stale_uploads(target_dir: Path, max_age_seconds: int = 3600) -> int:
    """Removes leftover temporary `upload_*` files older than `max_age_seconds`, skipping active uploads."""
    if not target_dir.exists() or not target_dir.is_dir():
        return 0
    removed = 0
    now = time.time()
    with _ACTIVE_UPLOADS_LOCK:
        active_snapshot = set(_ACTIVE_UPLOADS)
    for p in target_dir.glob("upload_*"):
        if not p.is_file():
            continue
        try:
            if p.resolve() in active_snapshot:
                continue
            age = now - p.stat().st_mtime
            if max_age_seconds <= 0 or age >= max_age_seconds:
                p.unlink(missing_ok=True)
                removed += 1
        except Exception as exc:
            logger.warning(f"Failed to remove stale temp upload {p.name}: {exc}")
    return removed
