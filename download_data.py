"""Download the two audited CIC archives into data/raw with resumable ranges."""

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
RELEASES = ("2017_corrected", "2018_corrected")
BLOCK = 80 * 1024 * 1024


def audited_files(release):
    return {row["name"]: (row["bytes"], row["crc32"]) for row in release["files"]}


def verify_archive(path, release):
    if path.stat().st_size != release["archive_bytes"]:
        raise ValueError(f"Unexpected size: {path}")
    with ZipFile(path) as archive:
        actual = {item.filename: (item.file_size, f"{item.CRC:08x}")
                  for item in archive.infolist() if item.filename.lower().endswith(".csv")}
    if actual != audited_files(release):
        raise ValueError(f"Archive members differ from the audit: {path}")


def get_block(release, start, end, folder):
    target = folder / f"{start:012d}.block"
    size = end - start + 1
    if target.exists() and target.stat().st_size == size:
        return target
    request = Request(release["url"], headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    temporary = target.with_suffix(".tmp")
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response, temporary.open("wb") as stream:
                expected_range = f"bytes {start}-{end}/{release['archive_bytes']}"
                if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                    raise ValueError(f"Unexpected HTTP range: {expected_range}")
                if response.headers.get("ETag") != release["etag"]:
                    raise ValueError("The remote archive ETag changed")
                remaining = size
                while remaining:
                    block = response.read(min(1024 * 1024, remaining))
                    if not block:
                        raise OSError(f"Incomplete HTTP range beginning at {start}")
                    stream.write(block)
                    remaining -= len(block)
            temporary.replace(target)
            return target
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def download(name, release, workers):
    folder = ROOT / "data" / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / release["url"].rsplit("/", 1)[-1]
    if archive.exists():
        verify_archive(archive, release)
        print(f"{name}: {archive.name} already present", flush=True)
        return
    partial = archive.with_suffix(".zip.part")
    blocks = folder / f".{archive.stem}.ranges"
    size = release["archive_bytes"]
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError(f"Unexpected partial download size: {partial}")
    if offset < size:
        blocks.mkdir(exist_ok=True)
        starts = range(offset - offset % BLOCK, size, BLOCK)
        with ThreadPoolExecutor(max_workers=workers) as pool, partial.open("ab") as stream:
            downloads = [(start, pool.submit(get_block, release, start, min(start + BLOCK, size) - 1, blocks))
                         for start in starts]
            for start, future in downloads:
                block = future.result()
                with block.open("rb") as block_stream:
                    block_stream.seek(offset - start)
                    shutil.copyfileobj(block_stream, stream, length=1024 * 1024)
                stream.flush()
                offset = stream.tell()
                block.unlink()
                print(f"{name}: {offset / size:.0%} ({offset:,}/{size:,} bytes)", flush=True)
        if not any(blocks.iterdir()):
            blocks.rmdir()
    verify_archive(partial, release)
    partial.replace(archive)
    print(f"{name}: verified {archive.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", choices=RELEASES, action="append")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    releases = json.loads((ROOT / "audit" / "datasets.audit.json").read_text(encoding="utf-8"))["releases"]
    for name in args.release or RELEASES:
        download(name, releases[name], args.workers)


if __name__ == "__main__":
    main()
