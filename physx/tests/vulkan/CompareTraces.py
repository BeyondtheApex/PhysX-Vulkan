"""Compare full per-frame broadphase outputs with the SDK scene's event semantics."""
import argparse
import math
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


def compare_scenes(reference: Path, candidate: Path):
    # Event timing and multiplicity are exact. The remaining columns are
    # unrounded FP32 output printed with nine significant digits.
    names = ("height", "velocity", "wake", "height B", "velocity B", "impulse", "friction",
             "x", "vx", "spin", "signed friction x", "rotation z", "rotation w",
             "z", "vz", "spin x", "spin y", "rotation x", "rotation y",
             "face 0 impulse", "face 1 impulse", "face 2 impulse", "face 3 impulse")
    expected = reference.read_text(encoding="ascii").splitlines()
    actual = candidate.read_text(encoding="ascii").splitlines()
    frames = 17*160
    if len(expected) <= frames or len(expected) != len(actual):
        raise ValueError("Incomplete scene trace")
    maxima = [0.0] * len(names)
    for index, (a, b) in enumerate(zip(expected[:frames], actual[:frames])):
        left, right = a.split(), b.split()
        if len(left) != 9+len(names) or len(right) != 9+len(names) or left[:8] != right[:8] or left[-1] != right[-1] or (
            int(left[0]), int(left[1])
        ) != divmod(index, 160):
            raise ValueError(f"Scene record {index} differs: {a} / {b}")
        for i, name in enumerate(names):
            diff = abs(float(left[8+i]) - float(right[8+i]))
            if not math.isfinite(diff) or diff > 2e-6:
                raise ValueError(f"Scene record {index} {name} differs: {a} / {b}")
            maxima[i] = max(maxima[i], diff)
    print(f"{frames} public GPU dynamics frames match, max abs {max(maxima):.9g}")
    actor = point = count = 0
    worst = 0.0
    for a, b in zip(expected[frames:], actual[frames:]):
        left, right = a.split(), b.split()
        if point == 0:
            count = int(left[3])
        if (len(left) != 14 or len(right) != 14 or left[:4] != right[:4]
                or left[:4] != ["h", str(actor), str(point), str(count)] or not 1 <= count <= 4):
            raise ValueError(f"Hull contact order differs: {a} / {b}")
        for x, y in zip(left[4:], right[4:]):
            diff = abs(float(x) - float(y))
            if not math.isfinite(diff) or diff > 2e-6:
                raise ValueError(f"Hull contact differs: {a} / {b}")
            worst = max(worst, diff)
        point += 1
        if point == count:
            actor += 1
            point = 0
    if actor != 66 or point:
        raise ValueError("Incomplete hull contacts")
    print(f"{len(actual)-frames} ordered convex contacts match, max abs {worst:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cuda", type=Path)
    parser.add_argument("vulkan", type=Path)
    parser.add_argument("--scenes", nargs=2, type=Path)
    args = parser.parse_args()
    compare(args.cuda, args.vulkan)
    if args.scenes:
        compare_scenes(*args.scenes)
