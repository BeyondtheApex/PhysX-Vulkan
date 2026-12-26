"""Compare field-mode FemBench diag/check logs at the existing absolute tolerance."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct

ROW = struct.Struct("<72f")
TOL = 1e-5


def read(path):
    raw = path.read_bytes()
    body = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig", "replace")
    meta = re.findall(r"^FIELD mode=(\d+) frames=(\d+)\r?$", body, re.M)
    done = re.findall(r"^STATE .* traced=(\d+)\r?$", body, re.M)
    if len(meta) != 1 or done != [meta[0][1]]:
        raise ValueError(f"{path}: need one complete field diag/check run")
    mode, count = map(int, meta[0])
    if not 0 < mode < 48 or not count:
        raise ValueError(f"{path}: invalid mode/frame count")
    rows = []
    for line in body.splitlines():
        if not line.startswith("TRACE "):
            continue
        parts = line.split()
        if len(parts) != 79 or int(parts[1]) != len(rows):
            raise ValueError(f"{path}: missing, duplicate or malformed frame {len(rows)}")
        # Restore IEEE single values before comparing to archived binary rows.
        data = ROW.unpack(ROW.pack(*map(float, parts[2:74])))
        metrics = tuple(map(float, parts[74:]))
        if not all(map(math.isfinite, data + metrics)) or metrics[2] <= 0 or metrics[4] not in range(5):
            raise ValueError(f"{path}: nonfinite, inverted or invalid frame {len(rows)}")
        rows.append(data + metrics)
    if len(rows) != count:
        raise ValueError(f"{path}: {len(rows)} of {count} frames")
    return mode, rows, hashlib.sha256(raw).hexdigest()


def compare(a, b):
    if len(a) != len(b):
        raise ValueError("Frame counts must match")
    peak, first, first_over = None, None, None
    count = 0
    for frame, (left, right) in enumerate(zip(a, b)):
        for index in range(72):
            x, y = left[index], right[index]
            delta = abs(x-y)
            sample = dict(frame=frame, field=index, left=x, right=y, abs=delta)
            if delta and first is None:
                first = sample
            if peak is None or delta > peak["abs"]:
                peak = sample
            if delta > TOL:
                count += 1
                if first_over is None:
                    first_over = sample
    position_peak = max(abs(x[j]-y[j]) for x, y in zip(a, b) for j in range(16) if j % 4 != 3)
    velocity_peak = max(abs(x[j]-y[j]) for x, y in zip(a, b) for j in range(16, 32) if j % 4 != 3)
    return dict(values=72*len(a), over=count, peak=peak, first_difference=first, first_over=first_over,
                max_position_component=position_peak, max_velocity_component=velocity_peak,
                sleep_disagreements=sum(x[71] != y[71] for x, y in zip(a, b)))


def deformation(row):
    # Unit rest tetrahedron. Compute principal stretches from F^T F,
    # independently of the rotation iteration in the production kernel.
    def det(matrix):
        (a, b, c), (d, e, f), (g, h, i) = matrix
        return a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)

    cols = [[row[i+j]-row[j] for j in range(3)] for i in (4, 8, 12)]
    gram = [[sum(x*y for x, y in zip(a, b)) for a in cols] for b in cols]
    q = sum(gram[i][i] for i in range(3))/3
    for i in range(3):
        gram[i][i] -= q
    shear = .5*math.hypot(*(x for v in gram for x in v))
    scale = shear*2/math.sqrt(6)
    theta = math.acos(max(-1., min(1., det(gram)/(2*scale**3))))/3 if scale else 0.
    stretch = [math.sqrt(q+2*scale*math.cos(theta+2*k*math.pi/3)) for k in range(3)]
    jacobian = det(cols)
    if not jacobian > 0:
        raise ValueError("inverted field tetrahedron")
    mu = 200000/(2*1.3)
    lame = 200000*.3/(1.3*.4)
    elastic = (mu*sum((s-1)**2 for s in stretch)+.5*lame*(jacobian-1)**2)/100.
    specific = elastic + 9.8125*sum(row[:16:4])/4 + sum(row[i]**2 for i in range(16, 32) if i % 4 != 3)/8
    return shear, elastic, specific


def stability(rows):
    def summary(values):
        return dict(first=values[0], last=values[-1], low=min(values), high=max(values),
                    peak_frame=values.index(max(values)), tail_mean=statistics.fmean(values[-128:]))

    energy = [r[72]+r[73] for r in rows]
    shear, elastic, specific = zip(*(deformation(row) for row in rows))
    speed = [max(math.hypot(*r[i:i+3]) for i in range(16, 32, 4)) for r in rows]
    # Peak change in vertex velocity over the final 128 frames (or fewer).
    tail = rows[-128:]
    jitter = max((math.dist(x[i:i+3], y[i:i+3]) for x, y in zip(tail, tail[1:])
                  for i in range(16, 32, 4)), default=None)
    return dict(kinetic=summary([r[72] for r in rows]), potential=summary([r[73] for r in rows]),
                kinetic_plus_gravity=summary(energy), energy_change=energy[-1]-energy[0],
                specific_corotated_energy=summary(specific), peak_shear=max(shear), peak_specific_elastic=max(elastic),
                max_specific_energy_rise=max((b-a for a, b in zip(specific, specific[1:])), default=None),
                max_speed=summary(speed), tail_peak_velocity_change=jitter,
                signed_volume_ratio=summary([r[74] for r in rows]),
                projected_vertex_penetration=summary([r[75] for r in rows]),
                projected_vertices=int(sum(r[76] for r in rows)),
                frames_without_solid_projection=sum(r[76] == 0 for r in rows),
                sleeping_frames=sum(r[71] == 1 for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", help="CUDA M210 candidate [more candidates ...]")
    parser.add_argument("--reference", type=Path, help="optional original volume-field-v1.ref")
    args = parser.parse_args()
    if len(args.logs) < 3:
        parser.error("expected CUDA, M210 and at least one candidate log")
    traces = [read(path) for path in args.logs]
    mode = traces[0][0]
    count = len(traces[0][1])
    if any(m != mode or len(rows) != count for m, rows, _ in traces):
        parser.error("inconsistent modes or frame counts")
    result = dict(mode=mode, frames=count, tolerance=TOL, tail_frames=min(count, 128),
                  energy_scope="K and gravitational U in joules. Specific corotated energy estimates (K+U+elastic)/mass in J/kg.",
                  runs=[dict(path=str(path), sha256=digest, **stability(rows))
                        for path, (_, rows, digest) in zip(args.logs, traces)])
    comparisons = {}
    if args.reference:
        raw = args.reference.read_bytes()
        if len(raw) != 48*32*ROW.size:
            parser.error("expected volume-field-v1.ref (48 modes x 32 frames x 72 float32)")
        result["reference_sha256"] = hashlib.sha256(raw).hexdigest()
        ref = [ROW.unpack_from(raw, (mode*32+i)*ROW.size) for i in range(min(count, 32))]
        for i, (_, rows, _) in enumerate(traces):
            comparisons[f"archive_vs_{i}"] = compare(ref, rows[:len(ref)])
    for i, (_, rows, _) in enumerate(traces):
        for j in range(min(2, i)):
            comparisons[f"{j}_vs_{i}"] = compare(traces[j][1], rows)
    result["comparisons"] = comparisons
    result["strict_pass"] = all(not c["over"] for c in comparisons.values())
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["strict_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
