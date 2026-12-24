# SPDX-License-Identifier: Apache-2.0
"""Check the public FEM sleep fixture without relying on a second solver."""
import argparse
from math import isfinite
from pathlib import Path
from struct import Struct


def require(condition, details):
    if not condition:
        raise ValueError(details)


def read(stream, width):
    record = Struct("<%df" % width)
    rows = [record.unpack(stream.read(record.size)) for _ in range(16)]
    require(all(isfinite(x) for row in rows for x in row), "nonfinite state")
    return rows


def check(path):
    with path.open("rb") as src:
        for mode in range(4):
            width = 44 if mode < 2 else 72
            for case, extra in enumerate((0, 16, 16, 16, 16, 44, 72)):
                rows = read(src, width + extra)
                a = [row[:width] for row in rows]
                b = [row[width:] for row in rows]
                if case == 4:
                    require(all(row[-1] == 0 for row in a), (mode, "sleep disabled"))
                    require(a[11][1] < a[8][1], (mode, "gravity disabled unexpectedly"))
                    continue
                require(a[2][-1] == 0 and a[3][-1] == 1, (mode, case, "enter sleep"))
                wake = 7 if case == 3 else 12
                for f in range(4, wake):
                    require(a[f] == a[3], (mode, case, f, "sleeping state changed"))
                require(a[wake][-1] == 0, (mode, case, "not awake"))
                if case == 3:
                    require(a[7][:-1] == a[6][:-1], (mode, "advanced on pair creation"))
                    require(b[6][-2] == 0 and b[7][-2] == 1, (mode, "missing callback"))
                    require(a[8][2] > a[7][2] and b[8][2] < b[7][2], (mode, "contact response"))
                else:
                    require(a[12][1] < a[11][1], (mode, case, "no gravity after wake"))
                if case >= 5:
                    require(all(row[-1] == 0 for row in b) and b[11][0] > b[3][0],
                            (mode, case, "sibling stopped"))
        for tgs in (False, True):
            for frequency in (0, 2, 4):
                for initial in (False, True):
                    rows = read(src, 60)
                    found = lost = 0
                    for f, row in enumerate(rows):
                        # Gap to the sphere excludes its radius. Its shape margin is 0.02.
                        gap = .09375 + .03125 * (f if initial else abs(f - 8))
                        root = 0 if tgs and f == 0 else max(1, frequency) * .0625
                        if gap <= root + .0625 + .02:
                            found = 1
                        elif found:
                            lost = 1
                        require((found, lost) == row[-2:],
                                (tgs, frequency, initial, f, "unexpected broad-phase transition"))
        require(src.tell() == 196096 and not src.read(1), "wrong file size")
    print("FEM sleep: 28 motion cases and 12 pair callback scans passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    check(parser.parse_args().capture)
