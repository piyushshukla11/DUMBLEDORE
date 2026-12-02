"""Download a model file safely: HTTPS only, size-capped, checksum-verified."""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import httpx

from dumbledore.models.catalog import FILE_NAME_RE, SHA256_RE

MAX_BYTES = 40 * 1024**3  # nothing here should ever be larger than this
CHUNK = 1024 * 1024


class FetchError(Exception):
    pass


def _check_url(url: str) -> None:
    parsed = urlparse(url)
    loopback = (parsed.hostname or "") in {"localhost", "127.0.0.1", "::1"}
    if parsed.scheme == "https" or (parsed.scheme == "http" and loopback):
        return
    raise FetchError("Models are only downloaded over https.")


def fetch_model(
    url: str,
    sha256: str,
    dest_dir: Path,
    file_name: str,
    *,
    expected_size: int | None = None,
    force: bool = False,
    progress: Callable[[int, int | None], None] | None = None,
    timeout: float = 30.0,
) -> Path:
    """Download `url` into `dest_dir/file_name`, keeping it only if the SHA-256 matches."""
    _check_url(url)
    if not FILE_NAME_RE.match(file_name):
        raise FetchError(
            "The file name must be letters, digits, '.', '_' or '-' and end in .gguf."
        )
    sha256 = sha256.strip().lower()
    if not SHA256_RE.match(sha256):
        raise FetchError("The SHA-256 must be 64 hex characters.")

    dest_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = dest_dir / file_name
    if target.exists() and not force:
        raise FetchError(f"{target} already exists (use --force to replace it).")
    part = dest_dir / f".{file_name}.part"

    digest = hashlib.sha256()
    done = 0
    try:
        with httpx.stream(
            "GET", url, follow_redirects=True, timeout=httpx.Timeout(timeout, read=60.0)
        ) as response:
            response.raise_for_status()
            if (
                urlparse(str(response.url)).scheme != "https"
                and urlparse(url).scheme == "https"
            ):
                raise FetchError("The download was redirected away from https.")
            total = response.headers.get("content-length")
            total_bytes = int(total) if total and total.isdigit() else expected_size
            if total_bytes and total_bytes > MAX_BYTES:
                raise FetchError("The file is larger than the allowed maximum.")
            free = shutil.disk_usage(dest_dir).free
            if total_bytes and free < total_bytes * 1.05:
                raise FetchError(
                    f"Not enough free disk space: need about "
                    f"{total_bytes // 1024**2} MB, have {free // 1024**2} MB."
                )
            fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as out:
                for chunk in response.iter_bytes(CHUNK):
                    done += len(chunk)
                    if done > MAX_BYTES:
                        raise FetchError(
                            "The download is larger than the allowed maximum."
                        )
                    digest.update(chunk)
                    out.write(chunk)
                    if progress:
                        progress(done, total_bytes)
        if digest.hexdigest() != sha256:
            raise FetchError(
                "The downloaded file does not match the expected SHA-256, so it was "
                "deleted. Check the URL and the checksum."
            )
        os.replace(part, target)
        return target
    except httpx.HTTPError as exc:
        raise FetchError(f"Download failed: {exc}") from exc
    finally:
        part.unlink(missing_ok=True)
