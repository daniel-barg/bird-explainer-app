#!/usr/bin/env python3
"""Download and extract CUB-200-2011 into an ignored local data directory.

Usage:
    python scripts/download_cub.py
    python scripts/download_cub.py --dest /path/to/datasets

The official archive is approximately 1.2 GB. It is downloaded from CaltechDATA,
checked against the MD5 published by Caltech, then extracted. Dataset files are
excluded from Git by the repository's .gitignore.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tarfile
from pathlib import Path

import requests


ARCHIVE_URL = (
    "https://data.caltech.edu/records/65de6-vp158/files/"
    "CUB_200_2011.tgz?download=1"
)
ARCHIVE_NAME = "CUB_200_2011.tgz"
EXPECTED_MD5 = "97eceeb196236b17998738112f37df78"


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_to_extract(member: tarfile.TarInfo, destination: Path) -> bool:
    """Reject archive paths that would extract outside destination."""
    target = (destination / member.name).resolve()
    try:
        target.relative_to(destination.resolve())
    except ValueError:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("datasets"),
        help="directory to store and extract the dataset (default: ./datasets)",
    )
    args = parser.parse_args()

    destination = args.dest.expanduser().resolve()
    dataset_dir = destination / "CUB_200_2011"
    archive_path = destination / ARCHIVE_NAME

    if (dataset_dir / "images.txt").is_file() and (
        dataset_dir / "parts" / "part_locs.txt"
    ).is_file():
        print(f"CUB-200-2011 already appears extracted at {dataset_dir}")
        return 0

    destination.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists():
        print(f"Downloading official CUB-200-2011 archive to {archive_path}")
        try:
            temporary_path = archive_path.with_suffix(archive_path.suffix + ".part")
            with requests.get(
                ARCHIVE_URL,
                headers={"User-Agent": "bird-explainer-app dataset downloader"},
                stream=True,
                timeout=(30, 120),
            ) as response:
                response.raise_for_status()
                with temporary_path.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            file.write(chunk)
            os.replace(temporary_path, archive_path)
        except Exception as exc:
            temporary_path = archive_path.with_suffix(archive_path.suffix + ".part")
            temporary_path.unlink(missing_ok=True)
            print(f"Download failed: {exc}", file=sys.stderr)
            return 1
    else:
        print(f"Using existing archive {archive_path}")

    actual_md5 = md5_file(archive_path)
    if actual_md5 != EXPECTED_MD5:
        print(
            f"Archive checksum mismatch: expected {EXPECTED_MD5}, got {actual_md5}. "
            "The archive was not extracted.",
            file=sys.stderr,
        )
        return 1

    print("Archive checksum verified; extracting CUB-200-2011...")
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        unsafe = [member.name for member in members if not safe_to_extract(member, destination)]
        if unsafe:
            print(f"Archive contains unsafe paths; refusing extraction: {unsafe[:5]}", file=sys.stderr)
            return 1
        archive.extractall(destination, members=members)

    if not (dataset_dir / "images.txt").is_file() or not (
        dataset_dir / "parts" / "part_locs.txt"
    ).is_file():
        print(
            f"Extraction finished, but expected CUB files were not found at {dataset_dir}. "
            "Inspect the extracted directory structure.",
            file=sys.stderr,
        )
        return 1

    print(f"CUB-200-2011 is ready at {dataset_dir}")
    print("The archive and extracted dataset are ignored by Git.")
    print("Source: https://data.caltech.edu/records/65de6-vp158")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
