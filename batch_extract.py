"""Read ZIP members in memory without extracting paths to the filesystem."""
import zipfile
import zlib
from pathlib import PurePosixPath

import cv2
from pydantic import BaseModel

from image_features import TIFF_HEADERS
from stateless_core import ImageFeatureRecord, extract_bytes

MIB = 1024 * 1024
MAX_UPLOAD = 64 * MIB
MAX_IMAGES = 32
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".jp2"}


class BatchItem(BaseModel):
    filename: str
    features: ImageFeatureRecord | None = None
    error: str | None = None


class BatchResponse(BaseModel):
    results: list[BatchItem]


def image_header(header):
    return (header.startswith(TIFF_HEADERS + (b"\x89PNG", b"\xff\xd8\xff", b"BM", b"\0\0\0\x0cjP  "))
            or (header.startswith(b"RIFF") and header[8:12] == b"WEBP"))


def extract_archive(file):
    with zipfile.ZipFile(file) as archive:
        entries = archive.infolist()
        if len(entries) > 512 or sum(e.file_size for e in entries) > 256 * MIB:
            raise OverflowError("ZIP exceeds 512 entries or 256 MiB uncompressed.")
        results = []
        for entry in entries:
            path = PurePosixPath(entry.filename)
            if entry.is_dir() or "__MACOSX" in path.parts or path.name.startswith("._"):
                continue
            if path.is_absolute() or ".." in path.parts or "\\" in entry.filename:
                raise ValueError("Unsafe ZIP member path.")
            try:
                with archive.open(entry) as member:
                    header = member.read(12)
                    if path.suffix.lower() not in EXTENSIONS and not image_header(header):
                        continue
                    if len(results) >= MAX_IMAGES or entry.file_size > MAX_UPLOAD:
                        raise OverflowError("ZIP exceeds 32 images or 64 MiB per image.")
                    features = extract_bytes(header + member.read()).features
                item = BatchItem(filename=entry.filename, features=features)
            except (ValueError, cv2.error, zipfile.BadZipFile, zlib.error, RuntimeError, EOFError, OSError):
                item = BatchItem(filename=entry.filename, error="Cannot read or decode this image.")
            results.append(item)
            if len(results) > MAX_IMAGES:
                raise OverflowError("ZIP exceeds 32 images.")
        if not results:
            raise ValueError("No supported image entries in ZIP.")
        return BatchResponse(results=results)
