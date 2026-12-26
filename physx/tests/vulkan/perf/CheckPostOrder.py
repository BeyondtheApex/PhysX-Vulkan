# SPDX-License-Identifier: Apache-2.0
"""Compare ordered fine-grid visits with the M210 z-slab filter.

This is an independent integer model of ParticleNeighborhoodQuery.slangh.
It does not run the shader or replace device, floating-point or API checks.
Coordinates below are in sign-bit-flipped unsigned space. Keys are tuples
(z, y, x, particle ID), in the exact order of ParticleNeighborhood.slang.
"""
from bisect import bisect_left
from random import Random


MAX = (1 << 32) - 1
SEED = 912733


def query(cells, center, radius):
    lo = [max(0, v - radius) for v in center]
    hi = [min(MAX, v + radius) for v in center]
    # Python's shorter tuple sorts before every ID on a coordinate tie.
    j = bisect_left(cells, tuple(lo))
    while j < len(cells):
        z, y, x, index = cells[j]
        if z == MAX or z > hi[0]:
            break
        if lo[1] <= y <= hi[1] and lo[2] <= x <= hi[2]:
            yield index
            j += 1
            continue
        key = lo.copy()
        key[0] = z
        if y > hi[1] or (y == hi[1] and x > hi[2]):
            if z == hi[0]:
                break
            key[0] += 1
        elif y >= lo[1]:
            key[1] = y + int(x > hi[2])
        nxt = bisect_left(cells, tuple(key))
        if not j < nxt <= len(cells) or max(key) > MAX:
            raise AssertionError((j, nxt, cells[j], key))
        j = nxt


def main():
    rng = Random(SEED)

    def coord():
        return rng.choice((0, 1, 2, MAX-4, MAX-3, MAX-1, 1 << 31, 1 << 30,
                           rng.randrange(MAX), rng.randrange(80)))

    tests = selected = 0
    for trial in range(2000):
        n = rng.randrange(1, 117)
        cells = sorted((coord(), coord(), coord(), i) for i in range(n))
        # Inactive slot. A search can also return one past the sentinel.
        cells.append((MAX, 0, 0, n))
        for radius in (2, 3, 4, 5, 31, 1 << 30, (1 << 31)-1, MAX-1, MAX):
            center = cells[rng.randrange(n)][:3]
            expected = [row[3] for row in cells if row[0] != MAX and
                        all(abs(row[d] - center[d]) <= radius for d in range(3))]
            actual = list(query(cells, center, radius))
            if actual != expected:
                raise AssertionError((trial, radius, center, actual, expected))
            tests += 1
            selected += len(actual)
    print(f'PASS seed={SEED} queries={tests} ordered_entries={selected}')


if __name__ == '__main__':
    main()
