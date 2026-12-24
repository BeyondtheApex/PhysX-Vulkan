# SPDX-License-Identifier: Apache-2.0
"""Inspect repeated, unmodified dense or sparse IsosurfaceClient traces.

The optional prefix control is produced by TEST_SPARSE + TEST_UNUSED_PREFIX.
This reports known contradictions; it never changes the regression verdict.
"""
from argparse import ArgumentParser
from array import array
from math import isfinite
from pathlib import Path
from struct import unpack
from sys import byteorder


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"Truncated trace {stream.name}")
    return data


def floats(data):
    values = array("f")
    values.frombytes(data)
    if byteorder == "big":
        values.byteswap()
    if not all(map(isfinite, values)):
        raise ValueError("Nonfinite trace data")
    return values


def load(path, sparse):
    result = {}
    with path.open("rb") as file:
        for mode in list(range(8)) + ([14] if sparse else []) + list(range(8, 14)):
            key, nv, nt = unpack("<3I", read_exact(file, 12))
            if (key != mode or nv > 4096 or nt > 8192 or
                    (mode == 6 and (nv or nt)) or (mode != 6 and not (nv and nt))):
                raise ValueError(f"Unexpected header {key}, {nv}, {nt} in {path}")
            ids = read_exact(file, nt * 12)
            if any(i >= nv for i in unpack(f"<{3*nt}I", ids)):
                raise ValueError(f"Out-of-range vertex in {path}")
            parts = [bytearray(), bytearray()]
            for start in range(0, nv, 1024):
                for part in parts:
                    part.extend(read_exact(file, 16 * min(nv-start, 1024)))
            result[mode] = ((nv, nt, ids), *(floats(p) for p in parts))
        if file.read(1):
            raise ValueError(f"Trailing bytes in {path}")
    return result


def check_prefix(original, control):
    packed = original[14]
    for mesh in (control[4], control[14]):
        if mesh[0] != packed[0] or mesh[1].tobytes() != packed[1].tobytes():
            raise ValueError("Inactive-prefix control differs from packed geometry")
    print(f"Only unselected prefix slots changed. Indexed mesh {original[4][0][:2]} "
          f"became {control[4][0][:2]}. All indices and vertex bits agree with packed.")


def summarize(paths, sparse, prefix):
    cases = [load(path, sparse) for path in paths]
    if prefix:
        check_prefix(cases[0], load(prefix, sparse))
    for mode in cases[0]:
        entries = [trace[mode] for trace in cases]
        if any(mesh[0] != entries[0][0] for mesh in entries):
            raise ValueError(f"Topology changed between runs for mode {mode}")
        if mode == 6:
            continue
        for channel, name in enumerate(("vertex", "normal"), 1):
            values = [mesh[channel] for mesh in entries]
            spans = [max(col)-min(col) for col in zip(*values)]
            i = spans.index(max(spans))
            lo = min(range(len(paths)), key=lambda j: values[j][i])
            hi = max(range(len(paths)), key=lambda j: values[j][i])
            impossible = sum(span > 2e-6 for span in spans)
            print(f"Mode {mode:2} {name}, peak span {spans[i]:.9g}, "
                  f"{impossible}/{len(spans)} components span > 2e-6")
            if impossible:
                print(f"  vertex {i//4} component {i%4}, {paths[lo].name} {values[lo][i]:.10g}, "
                      f"{paths[hi].name} {values[hi][i]:.10g}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["dense", "sparse"])
    parser.add_argument("raw", nargs="+", type=Path)
    parser.add_argument("--prefix", type=Path)
    args = parser.parse_args()
    if len(args.raw) < 2 or (args.prefix and args.kind != "sparse"):
        parser.error("Use two or more raw traces. --prefix requires sparse.")
    summarize(args.raw, args.kind == "sparse", args.prefix)
