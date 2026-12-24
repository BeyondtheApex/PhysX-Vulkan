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


def check_anchor(path, detached):
    modes = (0, 1, 2, 3, 8, 9, 10, 11) if detached else range(8)
    with path.open("rb") as src:
        for mode in modes:
            width = 72 if mode & 2 else 44
            # Move, release, remove rigid actor, release volume-volume attachment.
            count = 2 if detached else 2 + (mode < 4) + (mode in (2, 3))
            for op in range(count):
                actors = 2 if op == 3 else 1
                rows = read(src, 4 + width * actors)
                sleep = 4 if mode & 8 else 3
                wake = 12 if detached else 7
                for i in range(actors):
                    key = mode, op, i
                    start = 4 + i * width
                    body = [row[start:start + width] for row in rows]
                    require(body[sleep - 1][-1] == 0 and body[sleep][-1] == 1, (key, "sleep timing"))
                    for frame in range(sleep + 1, wake):
                        require(body[frame] == body[sleep], (key, frame, "sleeping state changed"))
                    counter, asleep = rows[wake][2*i:2*i + 2]
                    require(abs(counter - .4) < 1e-6 and not asleep and not body[wake][-1],
                            (key, "missing immediate wake"))
                    if op == 0:
                        require(body[wake][0] > body[sleep][0], (key, "target ignored"))
                    else:
                        require(body[wake + 1][1] < body[sleep][1], (key, "gravity ignored"))
        require(src.tell() == (63488 if detached else 98304) and not src.read(1), "wrong file size")
    print("FEM detached controls passed" if detached else "FEM live attachment controls passed")


def check_particles(path):
    with path.open("rb") as src:
        for mode in range(8):
            rows = read(src, 60)
            cloth = [row[:36] + row[52:] for row in rows]
            impact = (mode & 6) == 2
            wake = 7 if impact else 12
            require(cloth[2][-1] == 0 and cloth[3][-1] == 1, (mode, "sleep timing"))
            for frame in range(4, wake):
                require(cloth[frame] == cloth[3], (mode, frame, "sleeping state changed"))
            require(cloth[wake][-1] == 0, (mode, "missing wake"))
            if impact:
                require(cloth[7][:-1] == cloth[6][:-1], (mode, "advanced on pair creation"))
                require(cloth[8][2] > cloth[7][2] and rows[8][38] < rows[7][38],
                        (mode, "particle response"))
            else:
                require(cloth[12][1] < cloth[11][1], (mode, "gravity ignored"))
        require(src.tell() == 30720 and not src.read(1), "wrong file size")
    print("FEM particle controls passed")


def check_late(path):
    with path.open("rb") as src:
        for mode in (4, 5, 6, 7, 12, 13, 14, 15):
            width = 72 if mode & 2 else 44
            rows = read(src, width + 16)
            a = [row[:width] for row in rows]
            b = [row[width:] for row in rows]
            require(a[3][-1] == 1 and a[3] == a[6], (mode, "unexpected sleep state"))
            require(a[7][-1] == 0 and a[7][:-1] == a[6][:-1], (mode, "late rigid wake timing"))
            require(b[6][-2] == 0 and b[7][-2] == int(not mode & 8), (mode, "callback timing"))
            require(a[8][2] > a[7][2] and b[8][2] < b[7][2], (mode, "no impact response"))
        require(src.tell() == 37888 and not src.read(1), "wrong file size")
    print("FEM late insertion controls passed")


def check_transition(path):
    with path.open("rb") as src:
        for mode in range(4, 16):
            for sibling in (44, 72):
                width = 72 if mode & 2 else 44
                a = []
                peer = []
                for frame in range(16):
                    present = frame >= 1 if mode < 8 else (frame == 0 or (mode >= 12 and frame >= 2))
                    record = Struct("<%df" % (width + (sibling if present else 0)))
                    row = record.unpack(src.read(record.size))
                    require(all(isfinite(x) for x in row), (mode, frame, "nonfinite state"))
                    a.append(row[:width])
                    if present:
                        peer.append(row[width:])
                key = mode, sibling
                require(a[2][-1] == 0 and a[3][-1] == 1, (key, "sleep delayed by peer"))
                require(all(a[i] == a[3] for i in range(4, 12)), (key, "sleeping state changed"))
                require(a[12][-1] == 0 and a[12][1] < a[11][1], (key, "manual wake"))
                require(all(row[-1] == 0 for row in peer), (key, "peer asleep"))
                if len(peer) > 1:
                    require(peer[-1][0] > peer[0][0], (key, "peer stopped"))
        require(src.tell() == 146624 and not src.read(1), "wrong file size")
    print("FEM registration transitions passed")


def check_lifetime(path):
    with path.open("rb") as src:
        for mode in range(8):
            dynamic = not mode & 4
            notify = bool(mode & 2)
            for case, first in enumerate((16, 7, 11, 11, 11, 11, 0, 7)):
                rows = read(src, 65)
                key = mode, case
                if case != 6:
                    require(rows[6][47] == 1, (key, "cloth never slept"))
                for frame in range(first):
                    require(rows[frame][6] == 0, (key, frame, "unexpected contact response"))
                    require(rows[frame][63] == 0, (key, frame, "unexpected pair callback"))
                if first == 16:
                    continue
                # The sphere overlaps the cloth from below. With gravity
                # disabled the first Z motion must be opposite on both ends.
                row = rows[first]
                require(row[6] > 0, (key, first, "cloth did not separate"))
                require(row[63] == int(notify), (key, first, "wrong pair callback count"))
                require(row[50] < -.234375 if dynamic else row[50] == -.234375,
                        (key, first, "incorrect rigid reaction"))
        require(src.tell() == 266240 and not src.read(1), "wrong file size")
    print("FEM contact filter lifetimes passed")



def check_driver(path):
    peak = 0
    with path.open("rb") as src:
        for mode in range(4):
            for edit in range(8):
                rows = read(src, 63)
                key = mode, edit
                require(all(row[47] == row[62] == 1 for row in rows[3:7]), (key, "island did not sleep"))
                require(rows[7][47] == 0, (key, "cloth did not wake"))
                if edit in (1, 7):
                    require(all(row[6] == row[50] == 0 for row in rows), (key, "unexpected Z motion"))
                elif edit in (0, 6):
                    require(rows[7][6] > 0, (key, "direct cloth wake delayed"))
                else:
                    require(rows[7][6] == 0 and rows[8][6] > 0, (key, "unexpected active-list timing"))
                if edit == 0:
                    require(rows[7][50] < 0, (key, "missing attachment reaction"))
                if edit == 5:
                    # Prescribed kinematic targets supply external momentum.
                    continue
                for f, row in enumerate(rows[7:], 7):
                    target = .75 * .125 if edit == 2 else 0
                    pz = sum(row[k] for k in (18, 22, 26)) + .75 * row[57]
                    peak = max(peak, abs(pz - target))
                    require(abs(pz - target) <= 1e-5, (key, f, "unbalanced Z momentum"))
        require(src.tell() == 129024 and not src.read(1), "wrong file size")
    print("Dynamic attachment sleep and Z reactions passed, maximum momentum error", peak)


def check_stretch(path):
    strain = []
    first_peak = peak = 0
    with path.open("rb") as src:
        for mode in range(16):
            rows = read(src, 63)
            row = rows[7]
            sign = 1 if mode & 8 else -1
            require(rows[6][47] == rows[6][62] == 1, (mode, "island did not sleep"))
            require(row[4] * sign > 0 and (row[48] + 1/512) * sign < 0, (mode, "wrong reaction"))
            length = sum((row[4+i] - row[8+i]) ** 2 for i in range(3)) ** .5
            require((length - 1) * sign < 0, (mode, "wrong axial strain"))
            strain.append(abs(length - 1))
            if mode & 4:
                require(strain[mode] < strain[mode-4], (mode, "stiffer material strained more"))
            for f, sample in enumerate(rows[7:], 7):
                # Unit mass at each cloth vertex, rigid mass 3/4, no X force.
                dx = abs(sample[4] + sample[8] + sample[12] - 1 + .75 * (sample[48] + 1/512))
                peak = max(peak, dx)
                if f == 7:
                    first_peak = max(first_peak, dx)
                    require(dx <= 1e-5, (mode, "unbalanced initial displacement"))
        require(src.tell() == 64512 and not src.read(1), "wrong file size")
    print("Stretch direction and stiffness passed, mass-weighted X residual at first step", first_peak,
          "maximum over entire trajectory", peak)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--suite", choices=("base", "anchor", "detached", "particles", "late", "transition", "lifetime",
                                              "driver", "stretch"), default="base")
    args = parser.parse_args()
    if args.suite == "base":
        check(args.capture)
    elif args.suite == "lifetime":
        check_lifetime(args.capture)
    elif args.suite == "driver":
        check_driver(args.capture)
    elif args.suite == "stretch":
        check_stretch(args.capture)
    elif args.suite == "transition":
        check_transition(args.capture)
    elif args.suite == "late":
        check_late(args.capture)
    elif args.suite == "particles":
        check_particles(args.capture)
    else:
        check_anchor(args.capture, args.suite == "detached")
