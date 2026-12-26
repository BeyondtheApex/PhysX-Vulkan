# SPDX-License-Identifier: Apache-2.0
"""Copy an exact, unambiguous set of CUDA captures and separate diagnostic controls to a new directory."""
import argparse
import csv
from pathlib import Path
import shutil
from Validate import REFERENCES, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("source", type=Path, nargs="+")
    args = parser.parse_args()
    if not all(folder.is_dir() for folder in args.source):
        raise SystemExit("Every input must be a directory of reference inputs")
    entries = []
    for name in sorted(REFERENCES):
        candidates = [folder / name for folder in args.source if (folder / name).is_file()]
        if not candidates:
            raise SystemExit(f"Missing reference input {name}")
        path = candidates[0]
        signature = digest(path)
        if not path.stat().st_size or any(digest(other) != signature for other in candidates[1:]):
            raise SystemExit(f"Empty or conflicting captures for {name}")
        entries.append((name, path.resolve(), path.stat().st_size, signature))
    args.destination.mkdir(parents=True, exist_ok=False)
    for name, path, size, signature in entries:
        dest = args.destination / name
        with path.open("rb") as src, dest.open("xb") as out:
            shutil.copyfileobj(src, out)
        if dest.stat().st_size != size or digest(dest) != signature:
            raise SystemExit(f"Copy mismatch for {name}")
    with (args.destination / "sources.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("reference", "source", "bytes", "sha256"))
        writer.writerows(entries)
    print(f"Verified {len(entries)} copies, {sum(row[2] for row in entries)} bytes")


if __name__ == "__main__":
    main()
