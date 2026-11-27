#!/usr/bin/env python3
"""Verify and unpack the pinned public FAR-Trans release (standard library only)."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true",
                        help="Download the pinned release if the bundled archive is absent.")
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "data" / "raw" / "FAR-Trans")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "evidence/source_manifest.json").read_text())
    archive = ROOT / "data" / manifest["archive_filename"]
    if not archive.exists():
        if not args.download:
            parser.error("Archive absent. Re-run with --download to retrieve the public release.")
        archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = archive.with_suffix(".download")
        urllib.request.urlretrieve(manifest["archive_url"], temporary)
        if sha256(temporary.read_bytes()) != manifest["archive_sha256"]:
            raise SystemExit("Downloaded archive does not match the pinned SHA-256.")
        temporary.replace(archive)
    if sha256(archive.read_bytes()) != manifest["archive_sha256"]:
        raise SystemExit("Archive does not match the pinned SHA-256; nothing unpacked.")
    expected = manifest["files_sha256"]
    with zipfile.ZipFile(archive) as zipped:
        # Read only the eight named files. Never use paths supplied by the archive
        # as destination paths, and validate every byte before writing anything.
        payloads = {}
        for name, digest in expected.items():
            data = zipped.read("FAR-Trans/" + name)
            if sha256(data) != digest:
                raise SystemExit("Source file checksum mismatch: " + name)
            destination = args.data_dir / name
            if destination.exists() and sha256(destination.read_bytes()) != digest:
                raise SystemExit("Refusing to overwrite modified file: " + str(destination))
            payloads[name] = data
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        destination = args.data_dir / name
        if not destination.exists():
            destination.write_bytes(data)
    print("Verified archive and 8 source files. Data directory: " + str(args.data_dir.resolve()))


if __name__ == "__main__":
    main()
