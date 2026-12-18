#!/usr/bin/env python3
"""Fetch exact MJHQ reference JPEGs using bounded HTTP Range requests.

Manifest: JSON array of {"id": "<40 hex chars>", "split": "val|test", ...}.
The optional category must agree with the original meta_data.json. Default is
plan-only; --download explicitly enables image downloads. No GPU is used.
"""

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import re
import struct
import sys
import time
import urllib.request
import uuid
import zlib
from pathlib import Path

from PIL import Image


REVISION = "15b0a659e066e763d0e9a6cd8f00e25f8af5e084"
URL = f"https://huggingface.co/datasets/playgroundai/MJHQ-30K/resolve/{REVISION}/mjhq30k_imgs.zip"
IMAGE_LIMIT = 20 * 1024 * 1024
DIRECTORY_LIMIT = 10 * 1024 * 1024


class RangeReader:
    def __init__(self, url, timeout=30, retries=3):
        self.url = url
        self.timeout = timeout
        self.retries = retries
        self.total_size = None

    def read(self, start=None, end=None, suffix=None):
        spec = f"-{suffix}" if suffix is not None else f"{start}-{end}"
        limit = suffix if suffix is not None else end - start + 1
        for attempt in range(self.retries + 1):
            try:
                request = urllib.request.Request(
                    self.url, headers={"Range": "bytes=" + spec, "Accept-Encoding": "identity"}
                )
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    if response.status != 206:
                        raise ValueError(f"Range {spec}: expected HTTP 206, got {response.status}")
                    value = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
                    if not match:
                        raise ValueError(f"Invalid Content-Range: {value!r}")
                    actual_start, actual_end, total = map(int, match.groups())
                    expected_start = max(0, total - suffix) if suffix is not None else start
                    expected_end = total - 1 if suffix is not None else end
                    if (actual_start, actual_end) != (expected_start, expected_end):
                        raise ValueError(f"Wrong Content-Range for {spec}: {value!r}")
                    if self.total_size is not None and self.total_size != total:
                        raise ValueError("Archive size changed during fetch")
                    self.total_size = total
                    expected = actual_end - actual_start + 1
                    if expected > limit:
                        raise ValueError("Range exceeded requested byte limit")
                    length = response.headers.get("Content-Length")
                    if length is not None and int(length) != expected:
                        raise ValueError("Content-Length disagrees with Content-Range")
                    data = response.read(limit + 1)
                    if len(data) != expected:
                        raise ValueError(f"Incomplete/oversized Range: {len(data)} != {expected}")
                    return data
            except Exception:
                if attempt == self.retries:
                    raise
                time.sleep(min(2**attempt, 4))


def read_directory(reader):
    tail = reader.read(suffix=65557)
    end_offset = tail.rfind(b"PK\x05\x06")
    if end_offset < 0 or end_offset + 22 > len(tail):
        raise ValueError("ZIP end-of-central-directory not found")
    eocd = struct.unpack("<4s4H2LH", tail[end_offset : end_offset + 22])
    _, disk, cd_disk, disk_count, count, length, offset, comment_length = eocd
    if disk or cd_disk or disk_count != count or count == 65535:
        raise ValueError("Multi-disk/ZIP64 archives are unsupported")
    if end_offset + 22 + comment_length != len(tail):
        raise ValueError("Invalid ZIP end record/comment length")
    if length > DIRECTORY_LIMIT or offset + length > reader.total_size - 22:
        raise ValueError("Invalid/oversized ZIP central directory")
    data = reader.read(offset, offset + length - 1)
    entries = {}
    cursor = 0
    while cursor < len(data):
        if data[cursor : cursor + 4] != b"PK\x01\x02":
            raise ValueError("Invalid ZIP central-directory signature")
        v = struct.unpack("<4s6H3L5H2L", data[cursor : cursor + 46])
        name_length, extra_length, comment_length = v[10:13]
        end = cursor + 46 + name_length + extra_length + comment_length
        if end > len(data):
            raise ValueError("Truncated ZIP central-directory record")
        name = data[cursor + 46 : cursor + 46 + name_length].decode("utf-8")
        if name in entries:
            raise ValueError(f"Duplicate ZIP member: {name}")
        entries[name] = {
            "flags": v[3],
            "method": v[4],
            "crc32": v[7],
            "compressed_size": v[8],
            "uncompressed_size": v[9],
            "offset": v[-1],
        }
        cursor = end
    if len(entries) != count:
        raise ValueError("ZIP entry count mismatch")
    return entries, offset


def validate_jpeg(data, entry):
    if len(data) != entry["uncompressed_size"]:
        raise ValueError("JPEG uncompressed length mismatch")
    if zlib.crc32(data) & 0xFFFFFFFF != entry["crc32"]:
        raise ValueError("JPEG CRC32 mismatch")
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "JPEG":
            raise ValueError("Reference member is not a JPEG")
        image.verify()
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return image.size


def validate_manifest(value, metadata):
    if not isinstance(value, list) or not value:
        raise ValueError("Manifest must be a nonempty JSON array")
    result = []
    seen = set()
    for row in value:
        image_id = row.get("id", row.get("filename"))
        split = row.get("split")
        if not isinstance(image_id, str) or not re.fullmatch("[0-9a-f]{40}", image_id):
            raise ValueError(f"Invalid image id: {image_id!r}")
        if not isinstance(split, str) or not re.fullmatch("[A-Za-z0-9_-]+", split):
            raise ValueError(f"Invalid manifest split: {split!r}")
        if image_id in seen:
            raise ValueError(f"Duplicate/overlapping image id: {image_id}")
        seen.add(image_id)
        if image_id not in metadata:
            raise ValueError(f"Missing id in original metadata: {image_id}")
        category = metadata[image_id]["category"]
        if not re.fullmatch("[A-Za-z0-9_-]+", category):
            raise ValueError("Unsafe category in metadata")
        if row.get("category", category) != category:
            raise ValueError(f"Manifest category disagrees with metadata: {image_id}")
        result.append({"id": image_id, "split": split, "category": category, "prompt": metadata[image_id]["prompt"]})
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def fetch_image(reader, row, entry, central_offset, output):
    dest = output / row["split"] / (row["id"] + ".jpg")
    if dest.is_symlink() or dest.parent.is_symlink():
        raise ValueError("Refusing output symlink")
    if dest.exists():
        data = dest.read_bytes()
        width, height = validate_jpeg(data, entry)
        reused = True
    else:
        offset = entry["offset"]
        header = reader.read(offset, offset + 29)
        v = struct.unpack("<4s5H3L2H", header)
        if v[0] != b"PK\x03\x04" or v[3] != entry["method"] or v[2] & 1:
            raise ValueError("Invalid/encrypted local ZIP record")
        start = offset + 30 + v[-2] + v[-1]
        end = start + entry["compressed_size"] - 1
        if end >= central_offset:
            raise ValueError("ZIP member data overlaps central directory")
        payload = reader.read(start, end)
        if entry["method"] == 8:
            stream = zlib.decompressobj(-15)
            data = stream.decompress(payload, entry["uncompressed_size"] + 1)
            if not stream.eof or stream.unused_data or stream.unconsumed_tail:
                raise ValueError("Invalid or oversized deflate stream")
        elif entry["method"] == 0:
            data = payload
        else:
            raise ValueError("Unsupported ZIP member compression")
        width, height = validate_jpeg(data, entry)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_name(dest.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            temp.write_bytes(data)
            os.replace(temp, dest)
        finally:
            temp.unlink(missing_ok=True)
        reused = False
    return dict(
        row,
        path=str(dest),
        sha256=hashlib.sha256(data).hexdigest(),
        crc32=f"{entry['crc32']:08x}",
        crc32_verified=True,
        bytes=len(data),
        width=width,
        height=height,
        reused=reused,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--retries", type=int, choices=range(0, 6), default=3)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    meta_bytes = Path(args.metadata).read_bytes()
    manifest_bytes = Path(args.manifest).read_bytes()
    rows = validate_manifest(json.loads(manifest_bytes), json.loads(meta_bytes))
    output = Path(args.output).absolute()
    if output.is_symlink() or any(p.is_symlink() for p in output.parents):
        raise ValueError("Refusing symlink output path")
    reader = RangeReader(args.url, args.timeout, args.retries)
    entries, central_offset = read_directory(reader)
    chosen = []
    for row in rows:
        name = f"{row['category']}/{row['id']}.jpg"
        if name not in entries:
            raise ValueError(f"Reference image not in archive: {name}")
        entry = entries[name]
        if entry["flags"] & 1 or entry["method"] not in (0, 8):
            raise ValueError("Unsupported/encrypted ZIP member")
        if not (0 < entry["compressed_size"] <= IMAGE_LIMIT and 0 < entry["uncompressed_size"] <= IMAGE_LIMIT):
            raise ValueError("Oversized/empty ZIP image member")
        chosen.append((row, entry))
    info = {
        "url": args.url,
        "archive_bytes": reader.total_size,
        "metadata_sha256": hashlib.sha256(meta_bytes).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "selected_count": len(chosen),
        "compressed_image_bytes": sum(e["compressed_size"] for _, e in chosen),
        "uncompressed_image_bytes": sum(e["uncompressed_size"] for _, e in chosen),
        "split_counts": {s: sum(r["split"] == s for r in rows) for s in sorted({r["split"] for r in rows})},
    }
    print(json.dumps(dict(info, download=args.download), indent=2), flush=True)
    if not args.download:
        return
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_image, reader, row, entry, central_offset, output): row for row, entry in chosen}
        for future in concurrent.futures.as_completed(futures):
            records.append(future.result())
            if len(records) % 25 == 0 or len(records) == len(chosen):
                print(f"Validated {len(records)}/{len(chosen)} reference JPEGs", flush=True)
    by_id = {r["id"]: r for r in records}
    info["records"] = [by_id[row["id"]] for row in rows]
    write_json(output / "references.json", info)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
