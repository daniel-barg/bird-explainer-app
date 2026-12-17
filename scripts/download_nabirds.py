#!/usr/bin/env python3
"""Download (from a user-supplied authorized URL) and safely extract NABirds.

NABirds access is governed by Cornell Lab's terms. Obtain the archive link
through the official access flow first, then either pass that URL with
--url or download it in a browser and pass it with --archive.

Examples:
    python scripts/download_nabirds.py --archive ~/Downloads/nabirds.zip
    python scripts/download_nabirds.py --url '<authorized direct archive URL>'
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT / "datasets/NABirds"
OFFICIAL_PAGE = "https://dl.allaboutbirds.org/nabirds"

REQUIRED_FILES = (
    "images.txt",
    "image_class_labels.txt",
    "train_test_split.txt",
    "bounding_boxes.txt",
    "classes.txt",
    "parts/parts.txt",
    "parts/part_locs.txt",
)


def download_archive(url: str, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "bird-explainer-app dataset setup"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, archive_path.open("wb") as output:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(f"\rDownloaded {downloaded / 1e9:.2f}/{total / 1e9:.2f} GB", end="", flush=True)
                else:
                    print(f"\rDownloaded {downloaded / 1e9:.2f} GB", end="", flush=True)
        print()
    except urllib.error.HTTPError as exc:
        archive_path.unlink(missing_ok=True)
        if exc.code in (401, 403):
            raise RuntimeError(
                "The archive URL requires authorization. Visit the official NABirds page, "
                "review and accept its terms, download the archive in your browser, then "
                "rerun with --archive /path/to/nabirds.zip."
            ) from exc
        raise RuntimeError(f"Download failed with HTTP {exc.code}: {exc.reason}") from exc
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise


def safe_destination(root: Path, member_name: str) -> Path:
    path = PurePosixPath(member_name)
    if path.is_absolute() or ".." in path.parts:
        raise RuntimeError(f"Archive contains an unsafe path: {member_name}")
    destination = (root / Path(*path.parts)).resolve()
    if root.resolve() not in destination.parents and destination != root.resolve():
        raise RuntimeError(f"Archive path escapes extraction directory: {member_name}")
    return destination


def extract_archive(archive: Path, staging: Path) -> None:
    staging.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            for item in bundle.infolist():
                destination = safe_destination(staging, item.filename)
                # ZIP symlinks are uncommon in dataset archives; reject them.
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise RuntimeError(f"Archive contains a symbolic link: {item.filename}")
                if item.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(item) as src, destination.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive, "r:*") as bundle:
            for item in bundle.getmembers():
                destination = safe_destination(staging, item.name)
                if item.issym() or item.islnk() or not (item.isfile() or item.isdir()):
                    if item.isdir():
                        destination.mkdir(parents=True, exist_ok=True)
                        continue
                    raise RuntimeError(f"Archive contains a link or special file: {item.name}")
                if item.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    src = bundle.extractfile(item)
                    if src is None:
                        raise RuntimeError(f"Could not read archive member: {item.name}")
                    with src, destination.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
    else:
        raise RuntimeError(f"Unsupported archive type: {archive}")


def locate_dataset(staging: Path) -> Path:
    for images_file in staging.rglob("images.txt"):
        candidate = images_file.parent
        if all((candidate / required).is_file() for required in REQUIRED_FILES) and (candidate / "images").is_dir():
            return candidate
    raise RuntimeError(
        "Extraction finished, but the expected NABirds files were not found. "
        "Expected metadata files, parts/part_locs.txt, and an images/ folder."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Previously downloaded NABirds ZIP or TAR archive")
    parser.add_argument("--url", help="Authorized direct archive URL obtained from the official access flow")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DEST,
                        help=f"Extraction directory (default: {DEFAULT_DEST})")
    parser.add_argument("--keep-archive", action="store_true", help="Keep a downloaded archive after extraction")
    args = parser.parse_args()
    if bool(args.archive) == bool(args.url):
        parser.error("provide exactly one of --archive or --url")

    destination = args.destination.expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        if all((destination / required).is_file() for required in REQUIRED_FILES) and (destination / "images").is_dir():
            print(f"NABirds already appears to be prepared at {destination}")
            return 0
        raise RuntimeError(f"Destination already exists and is not empty: {destination}")

    datasets_dir = destination.parent
    datasets_dir.mkdir(parents=True, exist_ok=True)
    downloaded_archive = False
    if args.url:
        archive = datasets_dir / "NABirds_download.zip"
        download_archive(args.url, archive)
        downloaded_archive = True
    else:
        archive = args.archive.expanduser().resolve()
        if not archive.is_file():
            raise FileNotFoundError(f"Archive not found: {archive}")

    staging = datasets_dir / ".NABirds_extracting"
    if staging.exists():
        shutil.rmtree(staging)
    try:
        print(f"Extracting {archive} ...")
        extract_archive(archive, staging)
        dataset_root = locate_dataset(staging)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(dataset_root), str(destination))
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    if downloaded_archive and not args.keep_archive:
        archive.unlink(missing_ok=True)
    print(f"NABirds is ready at: {destination}")
    print(f"Images listed: {(destination / 'images.txt').read_text().count(chr(10)):,}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
