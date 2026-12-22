"""Compare full per-frame broadphase outputs with the SDK scene's event semantics."""
import argparse
from pathlib import Path


def read_trace(path: Path, cuda: bool):
    records = {}
    duplicates = 0
    with path.open(encoding="ascii") as stream:
        for line in stream:
            frame, event, size = line.split()
            key = (int(frame), event)
            if key in records or event not in ("+", "-") or int(size) < 0:
                raise ValueError(f"{path}: invalid record {line}")
            pairs = set()
            for _ in range(int(size)):
                i, j = map(int, next(stream).split())
                if i < 0 or i >= j:
                    raise ValueError(f"{path}: invalid canonical pair {i}, {j}")
                if (i, j) in pairs:
                    if not cuda:
                        raise ValueError(f"{path}: duplicate at {key} ({i}, {j})")
                    duplicates += 1
                pairs.add((i, j))
            records[key] = pairs
    if not records or set(records) != {(i, e) for i in range(len(records)//2) for e in "+-"}:
        raise ValueError(f"{path}: incomplete trace")
    return records, duplicates


def compare(reference: Path, candidate: Path):
    expected, repeats = read_trace(reference, True)
    actual, _ = read_trace(candidate, False)
    if actual.keys() != expected.keys():
        raise ValueError("Frame ranges differ")
    for key, pairs in expected.items():
        if pairs != actual[key]:
            raise ValueError(f"{key}: missing {sorted(pairs - actual[key])[:8]}, "
                             f"unexpected {sorted(actual[key] - pairs)[:8]}")
    print(f"{len(actual)//2} frames match, {sum(map(len, actual.values()))} events, "
          f"{repeats} repeated CUDA records, 0 repeated Vulkan records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cuda", type=Path)
    parser.add_argument("vulkan", type=Path)
    args = parser.parse_args()
    compare(args.cuda, args.vulkan)
