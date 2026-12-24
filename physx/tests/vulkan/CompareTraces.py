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


def compare_fields(expected, actual):
    run = 6*169
    total = 2*run
    if len(expected) != total+30 or len(expected) != len(actual):
        raise ValueError("Incomplete heightfield trace")
    worst = points = patches = 0
    for index, (a, b) in enumerate(zip(expected[:total], actual[:total])):
        left, right = a.split(), b.split()
        frame, actor = divmod(index, 169)
        if left[:3] != ["g", str(frame), str(actor)] or left[:6] != right[:6] or len(left) != len(right):
            raise ValueError(f"Heightfield event differs: {a} / {b}")
        count = int(left[5])
        if not 0 <= count <= 24 or len(left) != 12+12*count:
            raise ValueError(f"Invalid heightfield contact count: {a}")
        # Multi-contact padded face offsets conflict in CUDA. Require
        # Vulkan's face IDs and ordering to match unpadded CUDA exactly.
        faces = expected[index-run].split() if index >= run and count > 1 else left
        if faces[2:6] != left[2:6]:
            raise ValueError(f"Heightfield padded events differ at {index}")
        points += count
        patches += int(left[4])
        for col in range(6, len(left)):
            if col >= 12 and col % 12 < 2:
                if faces[col] != right[col]:
                    raise ValueError(f"Heightfield face order differs: {a} / {b}")
                continue
            diff = abs(float(left[col]) - float(right[col]))
            if not math.isfinite(diff) or diff > 2e-6:
                raise ValueError(f"Heightfield frame {frame} actor {actor} column {col} differs: {a} / {b}")
            worst = max(worst, diff)
    print(f"{points} heightfield contacts in {patches} patches match, max abs {worst:.9g}")
    for index, (a, b) in enumerate(zip(expected[total:], actual[total:])):
        left, right = a.split(), b.split()
        frame, actor = divmod(index, 3)
        if (len(left) != 8 or len(right) != 8 or left[:3] != ["e", str(frame), str(actor)]
                or left[:7] != right[:7] or not abs(float(left[7])-float(right[7])) <= 2e-6):
            raise ValueError(f"Heightfield update differs: {a} / {b}")
    print("30 mixed heightfield edit and triangle mesh records match")


def compare_thresholds(expected, actual, tag):
    cases = (1, 1, 1, 257, 2, 1)
    if len(expected) != 10*sum(cases) or len(actual) != len(expected):
        raise ValueError("Incomplete threshold trace")
    index = 0
    anomalies = set()
    worst = 0.0
    for kind, count in enumerate(cases):
        for frame in range(10):
            for pair in range(count):
                a, b = expected[index].split(), actual[index].split()
                index += 1
                if (len(a) != 8 or len(b) != 8 or a[:4] != [tag, str(kind), str(frame), str(pair)]
                        or a[:4] != b[:4] or a[5:7] != b[5:7]):
                    raise ValueError(f"Threshold contact mismatch {a} vs {b}")
                diff = abs(float(a[7]) - float(b[7]))
                if not math.isfinite(diff) or diff > 2e-6:
                    raise ValueError(f"Threshold impulse mismatch {a} vs {b}")
                worst = max(worst, diff)
                cuda, vk = int(a[4]), int(b[4])
                if cuda != vk:
                    # The original GPU solver can emit two transitions for one shape interaction.
                    # Vulkan must also pass independent analytic checks for EVERY row.
                    # Which compound shape receives the duplicate varies
                    # with scheduling. Never accept two for the same frame.
                    known_persist = ((kind == 4 and frame in (2, 7)) or
                                     (kind == 5 and frame in (2, 3, 4, 7)))
                    known_start = kind == 5 and frame in (1, 6, 9)
                    if (kind, frame) in anomalies or not (
                            (known_persist and (cuda, vk) == (0x148, 0x88)) or
                            (known_start and (cuda, vk) == (0xc8, 0x48))):
                        raise ValueError(f"Threshold event mismatch {a} vs {b}")
                    print(f"SDK duplicate threshold flags at {kind}/{frame}/{pair}: CUDA {cuda:#x} Vulkan {vk:#x}")
                    anomalies.add((kind, frame))
    print(f"{index} threshold samples, {len(anomalies)} CUDA flag anomalies, max impulse delta {worst:.9g}")


def compare_accelerations(expected, actual, tag):
    index = 0
    maxima = [0.0]*4
    for mode, count in enumerate((8, 513, 513, 1, 513, 8)):
        if tag == "A" and mode == 2:
            continue  # eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS
        for frame in range(12):
            inv_dt = 128 if frame % 3 == 1 or frame == 3 else 64
            n = 8 if mode == 4 and frame < 3 else count
            for body in range(n):
                if index >= min(len(expected), len(actual)):
                    raise ValueError("Missing body acceleration results")
                a, b = expected[index].split(), actual[index].split()
                index += 1
                if (len(a) != 17 or len(b) != 17 or a[:5] != b[:5] or a[4] not in ("0", "1")
                        or a[:4] != [tag, str(mode), str(frame), str(body)]):
                    raise ValueError(f"Acceleration identity or sleep mismatch {a} vs {b}")
                for k, (x, y) in enumerate(zip(a[5:], b[5:])):
                    # Only the multi-axis case performs non-exact inertia
                    # transforms. Bound the velocity delta before scaling by 1/dt.
                    angular = mode == 4 and body >= 8 and k//3 in (1, 3)
                    bound = (inv_dt if k < 6 else 1) * 2**-23 if angular else 0
                    diff = abs(float(x) - float(y))
                    if not math.isfinite(diff) or diff > bound:
                        raise ValueError(f"Acceleration column {k}: {a} vs {b}")
                    maxima[k//3] = max(maxima[k//3], diff)
    if index != len(expected) or index != len(actual):
        raise ValueError("Unexpected acceleration samples")
    print(f"{index} body samples, max abs linear/angular acceleration and velocity: {maxima}")


def compare_modifications(expected, actual, tag):
    index = 0
    worst = 0.0
    for kind, count in enumerate((259, 1, 1, 1, 1, 1, 1, 1)):
        for frame in range(12):
            for body in range(count):
                if index >= min(len(expected), len(actual)):
                    raise ValueError("Missing modified contact results")
                a, b = expected[index].split(), actual[index].split()
                index += 1
                if (len(a) != 18 or len(b) != 18 or a[:9] != b[:9]
                        or a[:4] != [tag, str(kind), str(frame), str(body)]):
                    raise ValueError(f"Modified contact event or count mismatch {a} vs {b}")
                for k, (x, y) in enumerate(zip(a[9:], b[9:])):
                    diff = abs(float(x) - float(y))
                    if not math.isfinite(diff) or diff > 2e-6:
                        raise ValueError(f"Modified contact column {k}: {a} vs {b}")
                    worst = max(worst, diff)
    if index != len(expected) or index != len(actual):
        raise ValueError("Unexpected modified contact samples")
    print(f"{index} contact modification samples match, max abs {worst:.9g}")


def compare_joints(expected, actual):
    index = 0
    worst = 0.0
    d6_worst = [0.0] * 4
    impulse_error = 0.0

    def sample(key, prefix, size, reports=None, inv_dt=0):
        nonlocal index, worst, impulse_error
        if index >= min(len(expected), len(actual)):
            raise ValueError(f"Missing joint sample {key}")
        a, b = expected[index].split(), actual[index].split()
        index += 1
        if (len(a) != size or len(b) != size or a[:prefix] != b[:prefix]
                or a[:len(key)] != list(map(str, key))):
            raise ValueError(f"Joint event or identity mismatch {a} vs {b}")
        for k, (x, y) in enumerate(zip(a[prefix:], b[prefix:])):
            diff = abs(float(x) - float(y))
            if reports is not None:
                group = 0
                if reports <= k < reports+6:
                    group = 2 if k < reports+3 else 3
                    # getForce multiplies the solver impulse by inv_dt.
                    # Test in impulse units, relative above unit impulse.
                    d6_worst[group] = max(d6_worst[group], diff)
                    diff /= max(inv_dt, abs(float(x)))
                    impulse_error = max(impulse_error, diff)
                else:
                    if reports-6 <= k < reports or (reports == 13 and k >= 22):
                        group = 1
                    d6_worst[group] = max(d6_worst[group], diff)
                if not math.isfinite(diff) or diff > 8 * 2**-23:
                    raise ValueError(f"D6 column {k}: {a} vs {b}")
                continue
            if not math.isfinite(diff) or diff > 2e-6:
                raise ValueError(f"Joint column {k}: {a} vs {b}")
            worst = max(worst, diff)

    for kind in range(9):
        for frame in range(12):
            sample(("j", kind, frame), 8, 33)
    for kind in range(9, 13):
        for frame in range(12):
            sample(("j", kind, frame), 8, 33, 13, 128 if frame % 3 == 1 else 64)
    for count in (942, 943):
        for frame in range(12):
            for body in range(count):
                sample(("k", count, frame, body), 7, 19)
    print(f"{index-48} non-D6 scene joint samples match, max abs {worst:.9g}")
    for frame in range(12):
        for body in range(150):
            sample(("d", frame, body), 5, 24, 12, 64)
    if index != len(expected) or index != len(actual):
        raise ValueError("Unexpected joint samples")
    print(f"1848 D6 scene samples, max abs pose/velocity/force/torque {d6_worst}, "
          f"max scaled impulse difference {impulse_error:.9g}")


def compare_pgs(expected, actual):
    index = 0
    worst = [0.0] * 3
    for mode in range(10):
        for frame in range(24):
            for actor in range(5 if mode in (4, 8) else 1):
                if index >= min(len(expected), len(actual)):
                    raise ValueError(f"Missing PGS sample {mode}/{frame}/{actor}")
                a, b = expected[index].split(), actual[index].split()
                index += 1
                key = ["p", str(mode), str(frame), str(actor)]
                if len(a) != 26 or len(b) != 26 or a[:4] != key or a[:10] != b[:10]:
                    raise ValueError(f"PGS event or identity mismatch {a} vs {b}")
                for k, (x, y) in enumerate(zip(a[10:], b[10:])):
                    diff = abs(float(x) - float(y))
                    group = 2 if k >= 13 else int(6 <= k < 12)
                    worst[group] = max(worst[group], diff)
                    if not math.isfinite(diff) or diff > 2e-6:
                        raise ValueError(f"PGS column {k}: {a} vs {b}")
    if index != len(expected) or index != len(actual):
        raise ValueError("Unexpected PGS samples")
    print(f"{index} PGS samples match, max abs pose/velocity/impulse {worst}")


def compare_integrated_shapes(expected, actual):
    if len(expected) != 240 or len(actual) != 240:
        raise ValueError("Missing integrated shape queries")
    worst = 0.0
    for row, (left, right) in enumerate(zip(expected, actual)):
        solver, within = divmod(row, 120)
        frame, shape = divmod(within, 6)
        visible = not (shape == 2 and 15 <= frame < 17)
        key = ["q", str(1 - solver), str(frame), str(shape), str(int(visible))]
        a, b = left.split(), right.split()
        if len(a) != 6 or len(b) != 6 or a[:5] != key or b[:5] != key:
            raise ValueError(f"Shape query identity or visibility mismatch {a} vs {b}")
        x, y = float(a[5]), float(b[5])
        if not all(0 < v <= 4 if visible else v == 0 for v in (x, y)) or abs(x-y) > 1e-5:
            raise ValueError(f"Shape query distance mismatch {a} vs {b}")
        worst = max(worst, abs(x-y))
    print(f"240 integrated shape queries match, max distance difference {worst:.9g}")


def compare_direct(expected, actual, tag, modes, frames, count):
    if len(expected) != len(modes)*frames*count or len(expected) != len(actual):
        raise ValueError(f"Incomplete public rigid {tag} trace")
    maxima = [0.0]*5
    for index, (a, b) in enumerate(zip(expected, actual)):
        batch, element = divmod(index, count)
        mode, frame = divmod(batch, frames)
        header = [tag, str(modes[mode]), str(frame), str(element)]
        left, right = a.split(), b.split()
        if len(left) != 23 or len(right) != 23 or left[:4] != header or right[:4] != header:
            raise ValueError(f"Invalid rigid read record: {a} / {b}")
        for col, (x, y) in enumerate(zip(left[4:], right[4:])):
            field = 0 if col < 7 else 1+(col-7)//3
            diff = abs(float(x)-float(y))
            # Same limits on velocity and acceleration as the frame tests.
            bound = 2**-20 if not field else (64 if field >= 3 else 1)*2**-23
            if not math.isfinite(diff) or diff > bound:
                raise ValueError(f"Public rigid read column {col} differs: {a} / {b}")
            maxima[field] = max(maxima[field], diff)
    label = 'reads' if tag == 'dr' else 'post-write samples'
    print(f"{len(actual)} public direct {label}, max abs pose/velocity/acceleration: {maxima}")


def compare_d6_reads(expected, actual):
    if len(expected) != 2*6*513 or len(actual) != len(expected):
        raise ValueError("Incomplete direct D6 trace")
    worst = [0., 0.]
    scaled = 0.
    for i, (a, b) in enumerate(zip(expected, actual)):
        batch, element = divmod(i, 513)
        mode, frame = divmod(batch, 6)
        joint = (101*element+13*frame) % 257
        left, right = a.split(), b.split()
        key = ["dj", str(1-mode), str(frame), str(element), str(joint)]
        if left[:5] != key or right[:5] != key or len(left) != 11 or len(right) != 11:
            raise ValueError(f"D6 Direct GPU identity mismatch: {a} / {b}")
        inv_dt = 128 if frame % 2 else 64
        for k, (x, y) in enumerate(zip(map(float, left[5:]), map(float, right[5:]))):
            diff = abs(x-y)
            impulse = diff / max(inv_dt, abs(x))
            if not math.isfinite(impulse) or impulse > 8 * 2**-23:
                raise ValueError(f"D6 Direct GPU column {k}: {a} / {b}")
            worst[k//3] = max(worst[k//3], diff)
            scaled = max(scaled, impulse)
    print(f"{len(actual)} public D6 reads, max abs force/torque {worst}, max scaled impulse difference {scaled:.9g}")


def compare_contact_reads(expected, actual):
    keys = [(s, mixed, f, i) for s in (1, 0) for mixed in (0, 1)
            for f in (1, 2, 3) for i in range(320) if not mixed or i // 64 not in (2, 4)]
    if len(expected) != len(keys) or len(actual) != len(keys):
        raise ValueError("Incomplete direct contact trace")
    maxima = [0.0]*4
    points = anchors = 0
    for key, a, b in zip(keys, expected, actual):
        left, right = a.split(), b.split()
        if left[:5] != ["dc", *map(str, key)] or left[:14] != right[:14]:
            raise ValueError(f"Direct contact identity or patch mismatch: {a} / {b}")
        n, m = map(int, left[8:10])
        if not 1 <= n <= 6 or not 0 <= m <= 2 or len(left) != 21+10*n+6*m or len(left) != len(right):
            raise ValueError(f"Contact payload length mismatch: {a} / {b}")
        points += n
        anchors += m
        for k in range(14, len(left)):
            if k < 21:
                field = 0
            elif k < 21+10*n:
                component = (k-21) % 10
                if component == 0:
                    if left[k] != right[k]:
                        raise ValueError(f"Contact face mismatch: {a} / {b}")
                    continue
                field = 2 if component == 5 else 1
            else:
                field = 3
            diff = abs(float(left[k])-float(right[k]))
            if not math.isfinite(diff) or diff > 2**-20:
                raise ValueError(f"Direct contact column {k}: {a} / {b}")
            maxima[field] = max(maxima[field], diff)
    print(f"{len(keys)} direct contact pairs, {points} points and {anchors} anchors, "
          f"max abs patch/point/impulse/friction {maxima}")


SDF_LENGTHS = (1027, 1026, 1025, 1024, 129, 0)


def compare_sdf(expected, actual):
    keys = [(str(mesh), str(row), str(j)) for mesh in range(2)
            for row, length in enumerate(SDF_LENGTHS) for j in range(length)]
    if len(expected) != len(keys) or len(actual) != len(keys):
        raise ValueError("Incomplete SDF query trace")
    gradient = distance = 0.0
    for key, a, b in zip(keys, expected, actual):
        left, right = a.split(), b.split()
        if len(left) != 8 or len(right) != 8 or left[:4] != ["sd", *key] or left[:4] != right[:4]:
            raise ValueError(f"SDF query identity differs: {a} / {b}")
        ref, got = (list(map(float, row[4:])) for row in (left, right))
        for v in (ref, got):
            length = math.sqrt(sum(x*x for x in v[:3]))
            if not all(map(math.isfinite, v)) or (length and abs(length-1.0) > 2**-20):
                raise ValueError(f"Invalid SDF result: {a} / {b}")
            if key[0] == "0" and key[2] in ("0", "1"):
                center = -0.46875 if key[1] in ("0", "4") else -0.375
                if v != ([0, 0, 0, center] if key[2] == "0" else [1, 0, 0, 0]):
                    raise ValueError(f"Incorrect SDF center or face: {a} / {b}")
        g = max(abs(x-y) for x, y in zip(ref[:3], got[:3]))
        d = abs(ref[3]-got[3])
        # Outside the grid the central difference subtracts two extrapolated distances.
        scale = max(1.0, abs(ref[3]))
        if g > 2**-19*scale or d > 2**-23*scale:
            raise ValueError(f"SDF query differs: {a} / {b}")
        gradient, distance = max(gradient, g), max(distance, d)
    print(f"{len(keys)} SDF query samples match, max abs gradient {gradient:.9g}, distance {distance:.9g}")


def compare_sdf_mirrors(reference, candidate):
    order = [(solver, dual, mask) for dual in (0, 1) for solver in (1, 0) for mask in range(8)]
    if len(reference) != len(order) or len(candidate) != len(order):
        raise ValueError("Missing mirrored SDF cases")
    ballistic = [0, 0, -1, 0, 0, 0, 0, 0, 1.613*0.875-1/128, 0, 0, 0, 0, 1]
    missed = 0
    maximum = 0.0
    for key, a, b in zip(order, reference, candidate):
        left, right = a.split(), b.split()
        if (len(left) != 20 or len(right) != 20 or left[0] != "SDF_MIRROR" or
                left[:4] != right[:4] or tuple(map(int, left[1:4])) != key):
            raise ValueError(f"SDF reflection identity mismatch: {a} / {b}")
        ref, actual = list(map(float, left[6:])), list(map(float, right[6:]))
        if not all(map(math.isfinite, ref+actual)):
            raise ValueError(f"Nonfinite SDF reflection: {a} / {b}")
        if key[2] == 0:
            counts, baseline = left[4:6], ref
            if min(map(int, counts)) <= 0 or baseline[0] <= 0 or baseline[2] <= -1:
                raise ValueError(f"Missing positive-scale SDF control: {a}")
        # The pinned CUDA cull uses the signed minimum scale. For negative
        # scales verify the entire free-flight state if CUDA missed a pair.
        # Vulkan must always match the positive control in reflected axes.
        if key[2] and left[4:6] == ["0", "0"]:
            missed += 1
            if any(abs(x-y) > 2e-6 for x, y in zip(ref, ballistic)):
                raise ValueError(f"Unexpected CUDA free-flight state: {a}")
        elif left[4:6] != counts or any(abs(x-y) > 2e-6 for x, y in zip(ref, baseline)):
            raise ValueError(f"Unexpected CUDA SDF contact response: {a}")
        delta = max(abs(x-y) for x, y in zip(actual, baseline))
        if right[4:6] != counts or delta > 2e-6:
            raise ValueError(f"SDF reflection differs from positive control: {a} / {b}")
        maximum = max(maximum, delta)
    print(f"SDF reflection: {len(order)} pairs, {missed} CUDA misses, max abs vs positive control {maximum:.9g}")


def compare_sdf_collisions(reference, candidate):
    order = [(solver, edit, mode, step) for solver in (1, 0) for mode in range(3)
             for edit in range(2) for step in range(6)]
    if len(reference) != len(order) or len(candidate) != len(order):
        raise ValueError("Missing SDF mesh frames")
    worst = [[0.0]*15 for _ in range(3)]
    counts = [0]*3
    differences = [0]*3
    numeric = [0]*3
    initial = {}
    singular = False
    samples, sample_error = 0, 0.0
    moving, moved, max_delta = 0, 0, [0.0]*7
    for key, a, b in zip(order, reference, candidate):
        left, right = a.split(), b.split()
        if (len(left) < 27 or len(right) != len(left) or left[0] != "SDF_COLLIDE" or
                left[:8] != right[:8] or tuple(map(int, left[1:5])) != key):
            raise ValueError(f"SDF scene identity or event mismatch: {a} / {b}")
        solver, edit, mode, step = key
        reset = step in (0, 4)
        size = int(left[10]) if edit else 0
        if len(left) != 27 + 7*size:
            raise ValueError(f"Invalid SDF callback sample count: {key}")
        for j in range(size):
            offset = 27 + 7*j
            delta = [abs(float(x)-float(y)) for x, y in
                     zip(left[offset:offset+7], right[offset:offset+7])]
            if not all(map(math.isfinite, delta)) or ((reset or mode == 2) and max(delta) > 2e-6):
                raise ValueError(f"SDF callback {key}, point {j}: {delta}")
            if reset:
                samples += 1
                sample_error = max(sample_error, max(delta))
            else:
                moving += 1
                moved += int(max(delta) > 2e-6)
                max_delta = list(map(max, max_delta, delta))
        for source, row in (("CUDA", left), ("Vulkan", right)):
            patches, points, edited, zero = map(int, row[8:12])
            impulse = float(row[13])
            if (not 0 <= zero <= points or not 0 <= patches <= 128 or
                    (step == 3 and (patches or points or impulse != 0)) or
                    (step != 3 and not (0 < patches <= points <= 6*patches)) or
                    edited != edit*points or impulse < 0 or (edit and impulse > 0.125001*points) or
                    abs(sum(float(q)**2 for q in row[18:22])-1) > 2e-6):
                raise ValueError(f"Invalid {source} SDF report: {row}")
            # The same pose and velocities are restored after complete
            # separation. A recycled manager must not retain solver state.
            if step < 2:
                initial[source, step] = row[5:]
            if step >= 4 and initial[source, step-4] != row[5:]:
                raise ValueError(f"{source} SDF replay after separation changed: {row}")
        if step in (0, 4):
            singular = False
        if int(right[11]):
            raise ValueError(f"Vulkan produced a zero SDF normal: {b}")
        if int(left[11]):
            if int(left[8]) != 128 or edit:
                raise ValueError(f"Unexpected reference degeneracy: {a}")
            singular = True
        # CUDA sends modified pairs to host contact generation. A CUDA
        # zero-normal patch also changes the state of subsequent TGS steps.
        # Keep both deviations distinct from comparable GPU-only frames.
        category = 2 if edit else 1 if singular else 0
        counts[category] += 1
        if left[8:11] != right[8:11]:
            differences[category] += 1
            if category != 1:
                raise ValueError(f"SDF manifold count mismatch: {a} / {b}")
        outside = False
        strict = category == 0 or (solver == 0 and not edit) or (edit and (reset or mode != 1))
        for j, (x, y) in enumerate(zip(left[12:27], right[12:27])):
            diff = abs(float(x)-float(y))
            outside |= diff > 2e-6
            if not math.isfinite(diff) or (strict and diff > 2e-6):
                raise ValueError(f"SDF scene field {j} differs: {a} / {b}")
            worst[category][j] = max(worst[category][j], diff)
        numeric[category] += int(outside)
    print(f"SDF callback: {samples} ordered points, max abs {sample_error:.9g}")
    print(f"SDF callback in motion: {moved}/{moving} ordered points above 2e-6, "
          f"max position {max(max_delta[:3]):.9g} normal {max(max_delta[3:6]):.9g} "
          f"separation {max_delta[6]:.9g}")
    for i, name in enumerate(("regular GPU", "after CUDA zero normal", "modified")):
        w = worst[i]
        print(f"SDF scene {name}: {counts[i]} frames, {differences[i]} manifold count differences, "
              f"{numeric[i]} frames above 2e-6, "
              f"max depth {w[0]:.9g} impulse {w[1]:.9g} position {max(w[2], w[4], w[5]):.9g} "
              f"rotation {max(w[6:10]):.9g} velocity {max(w[3], *w[10:]):.9g}")


def compare_link_joints(expected, actual):
    layout = [("extjoint", tgs, mode, frame) for tgs in range(2) for mode in range(48)
              if mode < 16 or mode & 2 or mode >= 32 for frame in range(12)]
    n = len(layout)
    if min(len(expected), len(actual)) < n:
        raise ValueError("Missing external articulation joint records")
    state = force = 0.0
    for key, a, b in zip(layout, expected[-n:], actual[-n:]):
        left, right = a.split(), b.split()
        if (len(left) != 41 or len(right) != 41 or left[:9] != right[:9]
                or left[:4] != list(map(str, key))):
            raise ValueError(f"External joint state or callbacks differ at {key}: {a} / {b}")
        for field, (x, y) in enumerate(zip(left[9:], right[9:])):
            diff = abs(float(x)-float(y))
            # The public API scales impulse by 1/dt. Compare in solver
            # units and retain the full force/torque delta for diagnostics.
            report = 9 <= field < 15
            if not math.isfinite(diff) or (diff/64 if report else diff) > 2e-6:
                raise ValueError(f"External joint field {field} differs at {key}: {a} / {b}")
            if report:
                force = max(force, diff)
            else:
                state = max(state, diff)
    print(f"Public link joints {n} frames, max state {state:.9g} impulse {force/64:.9g} force/torque {force:.9g}")
    del expected[-n:]
    del actual[-n:]


def compare_joint_fans(expected, actual):
    keys = [("jointfan", tgs, count, frame) for tgs in range(2)
            for count in (3, 16, 17, 19, 24) for frame in range(6)]
    n = len(keys)
    if min(len(expected), len(actual)) < n:
        raise ValueError("Missing external joint fan records")
    worst = 0.0
    for key, a, b in zip(keys, expected[-n:], actual[-n:]):
        left, right = a.split(), b.split()
        if (len(left) != 13+6*key[2] or len(left) != len(right) or left[:4] != right[:4]
                or left[:4] != list(map(str, key))):
            raise ValueError(f"External joint fan layout differs at {key}")
        for field, (x, y) in enumerate(zip(left[4:], right[4:])):
            diff = abs(float(x)-float(y))
            if not math.isfinite(diff) or diff > 2e-6:
                raise ValueError(f"External joint fan field {field} differs at {key}: {a} / {b}")
            worst = max(worst, diff)
    print(f"Public joint fans {n} frames, max abs {worst:.9g}")
    del expected[-n:]
    del actual[-n:]


def compare_link_contacts(expected, actual):
    modes = (0, 1, 2, 3, 5, 7)
    layout = [(("coupled", mode, kind, frame), 10, 8)
              for mode in modes for kind in range(7) for frame in range(16)]
    layout += [(("hub", mode, width, ordinary, frame, 123456), 6, 40)
               for mode in modes for width in (1, 2, 8) for ordinary in (0, 1) for frame in range(3)]
    n = len(layout)
    if min(len(expected), len(actual)) < n:
        raise ValueError("Missing public articulation contact records")
    worst = 0.0
    for (key, start, fields), a, b in zip(layout, expected[-n:], actual[-n:]):
        left, right = a.split(), b.split()
        if (len(left) != start+fields or len(right) != start+fields or left[:start] != right[:start]
                or left[:len(key)] != list(map(str, key))):
            raise ValueError(f"Link contact counts or events differ at {key}: {a} / {b}")
        for x, y in zip(left[start:], right[start:]):
            delta = abs(float(x)-float(y))
            if not math.isfinite(delta) or delta > 2e-6:
                raise ValueError(f"Link contact state or impulses differ at {key}: {a} / {b}")
            worst = max(worst, delta)
    print(f"Public link contacts {n} frames, max abs {worst:.9g}")
    del expected[-n:]
    del actual[-n:]


def compare_articulation_reads(expected, actual):
    sizes = (1, 1, 1, 1, 1, 1, 7, 3, 3, 7, 3, 3, 3, 3, 6, 7, 3, 4, 7)
    layout = []
    for mode in range(12):
        for frame in range(3):
            if frame or mode < 2 or 6 <= mode < 10:
                layout.extend(("artjac", mode, frame, tree, (4 if mode >= 8 else 2) if tree else 7)
                              for tree in ((frame+1) % 2, frame % 2))
                layout.extend(("artgrav", mode, frame, tree, (4 if mode >= 8 else 2) if tree else 7)
                              for tree in ((frame+1) % 2, frame % 2))
                layout.extend(("artdyn", mode, frame, tree, part, (4 if mode >= 8 else 2) if tree else 7)
                              for tree in ((frame+1) % 2, frame % 2) for part in range(4))
                layout.extend(("artcom", mode, frame, space, tree)
                              for space in range(2) for tree in ((frame+1) % 2, frame % 2))
            for field in range(19):
                for tree in ((frame+1) % 2, frame % 2):
                    dofs = 1+tree*(3 if mode >= 8 else 1)
                    records = (dofs if field < 6 else 1 if field < 9 else 2+tree if field < 15
                               else tree*(2 if field in (16, 18) else 1))
                    for item in range(records):
                        layout.append(("artread", mode, frame, field, tree, item))
    n = len(layout)
    if min(len(expected), len(actual)) < n:
        raise ValueError("Missing device articulation reads")
    worst = center = 0.0
    dynamics = ("mass", "Coriolis", "momentum", "bias")
    operations = {name: [0, 0.0] for name in ("artjac", "artgrav") + dynamics}
    count = 0
    for key, a, b in zip(layout, expected[-n:], actual[-n:]):
        left, right = a.split(), b.split()
        if key[0] in operations or key[0] == "artdyn":
            if key[0] == "artdyn":
                _, _, _, tree, part, cols = key
                stats = operations[dynamics[part]]
                length = (cols*cols, cols, 0 if tree else 6*cols, 0 if tree else 6)[part]
            else:
                stats = operations[key[0]]
                length = (12 if key[0] == "artjac" else 1)*key[4]
            start = len(key)
            if (len(left) != start+length or len(right) != len(left) or left[:start] != right[:start]
                    or left[:start] != list(map(str, key))):
                raise ValueError(f"Articulation compute layout differs at {key}: {a} / {b}")
            for x, y in zip(left[start:], right[start:]):
                delta = abs(float(x)-float(y))
                if not math.isfinite(delta) or delta > 2e-6:
                    raise ValueError(f"Articulation compute differs at {key}: {a} / {b}")
                stats[1] = max(stats[1], delta)
            stats[0] += 1
            continue
        if key[0] == "artcom":
            if len(left) != 8 or len(right) != 8 or left[:5] != right[:5] or left[:5] != list(map(str, key)):
                raise ValueError(f"Articulation COM layout differs at {key}: {a} / {b}")
            for x, y in zip(left[5:], right[5:]):
                delta = abs(float(x)-float(y))
                if not math.isfinite(delta) or delta > 2e-6:
                    raise ValueError(f"Articulation COM differs at {key}: {a} / {b}")
                center = max(center, delta)
            count += 1
            continue
        field = key[3]
        if (len(left) != 6+sizes[field] or len(right) != len(left) or left[:6] != right[:6]
                or left[:6] != list(map(str, key))):
            raise ValueError(f"Device articulation read layout differs at {key}: {a} / {b}")
        for x, y in zip(left[6:], right[6:]):
            delta = abs(float(x)-float(y))
            if not math.isfinite(delta) or delta > (0 if field in (3, 4, 5) or field >= 15 else 2e-6):
                raise ValueError(f"Device articulation state differs at {key}: {a} / {b}")
            worst = max(worst, delta)
    reads = n-count-sum(v[0] for v in operations.values())
    print(f"Direct articulation 19 read and 14 write fields, {reads} records, max abs {worst:.9g}")
    for op, (entries, delta) in operations.items():
        print(f"Direct articulation {op}, {entries} records, max abs {delta:.9g}")
    print(f"Direct articulation COM world/root, {count} records, max abs {center:.9g}")
    del expected[-n:]
    del actual[-n:]


def compare_articulations(expected, actual):
    # Each active tree reports sleep, three scalars per DOF and 25 per link.
    layout = [("art", mode, frame, tree, 108 if tree < 2 else 114)
              for mode in (0, 1, 2, 3, 5, 7) for frame in range(12) for tree in range(3)]
    layout += [("art", mode, frame, tree, 111 if tree < 2 else 117)
               for mode in (8, 9, 10, 11, 13, 15) for frame in range(12) for tree in range(3)]
    layout += [("art", mode, frame, tree, 108 + 6*(tree == 2) + 3*bool(mode & 8))
               for mode in (16, 17, 18, 19, 21, 23, 24, 25, 26, 27, 29, 31)
               for frame in range(12) for tree in range(3)]
    layout += [("art", mode, frame, tree, 108 + 6*(tree == 2) + 3*bool(mode & 8))
               for features in (32, 40, 48, 56) for solver in (0, 1, 2, 3, 5, 7)
               for mode in (features | solver,) for frame in range(12) for tree in range(3)]
    for mode in (120, 121, 122, 123, 125, 127):
        for frame in range(12):
            layout += [("art", mode, frame, tree, 111 if tree < 2 else 117) for tree in range(3)]
            layout.append(("support", mode, frame, 0, 13))
    layout += [("idle", tgs, frame, 0, 6) for tgs in range(2) for frame in range(10)]
    if min(len(expected), len(actual)) < len(layout):
        raise ValueError("Missing articulation trace")
    total = differences = coupled = spatial = spatial_diff = 0
    isolated = {}
    unchanged = sphere = sphere_diff = 0
    sphere_max = 0.0
    fixed = fixed_diff = 0
    fixed_max = spatial_max = 0.0
    worst = 0.0
    for (tag, mode, frame, tree, fields), a, b in zip(layout, expected[-len(layout):], actual[-len(layout):]):
        key = [tag, str(mode), str(frame), str(tree)]
        left, right = a.split(), b.split()
        if (left[:4] != key or right[:4] != key or len(left) != 4+fields or len(right) != 4+fields):
            raise ValueError(f"Malformed articulation record at {key}")
        if tag == "support":
            for x, y in zip(left[4:], right[4:]):
                delta = abs(float(x)-float(y))
                if not math.isfinite(delta) or delta > 2e-9:
                    raise ValueError(f"Mixed scene support {key} differs: {x} vs {y}")
                sphere += 1
                sphere_diff += int(delta != 0)
                sphere_max = max(sphere_max, delta)
            continue
        if mode & 64:
            # Both backends must reproduce their corresponding isolated
            # tree exactly with an independent contact island present.
            if (left[4:], right[4:]) != isolated[mode-64, frame, tree]:
                raise ValueError(f"Independent rigid contacts changed articulation {key}")
            unchanged += fields
            continue
        if 56 <= mode < 64:
            isolated[mode, frame, tree] = (left[4:], right[4:])
        for index, (x, y) in enumerate(zip(left[4:], right[4:])):
            delta = abs(float(x)-float(y))
            # Keep mimic joint comparisons exact, including the spherical
            # tree. The original uncoupled spherical fixture has a small
            # rotation-vector discrepancy on the reference device.
            if 8 <= mode < 16:
                coupled += 1
            tolerance = 1e-8 if mode < 8 and tree == 2 and index >= 2 else 0
            if mode & 32:
                fixed += 1
                fixed_diff += int(delta != 0)
                fixed_max = max(fixed_max, delta)
                # Non-mimic trees with fixed bases agree exactly. Keep
                # the sleep state exact for every topology, and separate
                # the derivative tolerances from those for positions.
                if index >= 2 and (tree == 0 or mode & 8):
                    link_start = fields - 4*25
                    if index < link_start:
                        tolerance = (1e-8, 2e-7, 8e-6)[(index-2) % 3]
                    else:
                        component = (index-link_start) % 25
                        tolerance = 2e-6 if component < 7 else 1e-6 if component < 13 else 8e-6
            elif mode & 16:
                spatial += 1
                spatial_diff += int(delta != 0)
                spatial_max = max(spatial_max, delta)
                # Sleep, the directly attached slider tree and the
                # uncoupled floating tree must agree exactly. Distinguish
                # coordinate drift from differentiated values and forces.
                if index >= 2 and tree == 0 and mode & 8:
                    if index < 11:
                        tolerance = (5e-9, 8e-8, 4e-6)[(index-2) % 3]
                    else:
                        component = (index-11) % 25
                        tolerance = 2e-7 if component < 7 else 8e-7 if component < 13 else 4e-6
                elif index >= 2 and tree == 2 and mode & 1:
                    tolerance = 2e-7
            if not math.isfinite(delta) or delta > tolerance:
                raise ValueError(f"Articulation {key} field {index} differs: {x} vs {y}")
            total += 1
            differences += int(delta != 0)
            worst = max(worst, delta)
    print(f"Mixed islands {unchanged} articulation fields unchanged, {sphere} rigid fields, "
          f"{sphere_diff} differences, max abs {sphere_max:.9g}")
    print(f"Public fixed tendons {fixed} fields, {fixed_diff} differences, max abs {fixed_max:.9g}")
    print(f"Public spatial tendons {spatial} fields, {spatial_diff} differences, max abs {spatial_max:.9g}")
    print(f"Public mimic joints {coupled} fields match exactly")
    print(f"Public articulations {total} fields, {differences} differences, max abs {worst:.9g}")
    del expected[-len(layout):]
    del actual[-len(layout):]


def compare_access(expected, actual):
    end = 0
    writes = 2*4*513
    d6 = writes+3*9*257
    contacts = d6+2*6*513
    sdf = contacts+2*3*(320+192)
    collision = sdf+2*sum(SDF_LENGTHS)
    if len(expected) != collision or len(actual) != collision:
        raise ValueError("Incomplete Direct GPU trace")
    compare_direct(expected[end:writes], actual[end:writes], 'dr', (1, 0), 4, 513)
    compare_direct(expected[writes:d6], actual[writes:d6], 'dw', (0, 1, 2), 9, 257)
    compare_d6_reads(expected[d6:contacts], actual[d6:contacts])
    compare_contact_reads(expected[contacts:sdf], actual[contacts:sdf])
    compare_sdf(expected[sdf:collision], actual[sdf:collision])
    print(f"All {collision} Direct GPU rows checked")


def compare_scenes(reference: Path, candidate: Path, resident=None):
    # Event timing and multiplicity are exact. The remaining columns are
    # unrounded FP32 output printed with nine significant digits.
    names = ("height", "velocity", "wake", "height B", "velocity B", "impulse", "friction",
             "x", "vx", "spin", "signed friction x", "rotation z", "rotation w",
             "z", "vz", "spin x", "spin y", "rotation x", "rotation y",
             "face 0 impulse", "face 1 impulse", "face 2 impulse", "face 3 impulse")
    expected = reference.read_text(encoding="ascii").splitlines()
    actual = candidate.read_text(encoding="ascii").splitlines()
    compare_link_joints(expected, actual)
    compare_joint_fans(expected, actual)
    compare_link_contacts(expected, actual)
    compare_articulation_reads(expected, actual)
    compare_articulations(expected, actual)
    frames = 31*160
    if len(expected) <= frames or len(expected) != len(actual):
        raise ValueError("Incomplete scene trace")
    maxima = [0.0] * len(names)
    for index, (a, b) in enumerate(zip(expected[:frames], actual[:frames])):
        left, right = a.split(), b.split()
        # The padded corner and pocket CUDA callbacks have conflicting
        # face offsets. Use the unpadded CUDA run for the ID column only.
        order = left[-1]
        if index//160 in (21, 23):
            base = expected[index-7*160].split()
            if order != "0" or left[1:8] != base[1:8]:
                raise ValueError(f"Padded mesh counts differ at {index}: {a}")
            order = base[-1]
        if len(left) != 9+len(names) or len(right) != 9+len(names) or left[:8] != right[:8] or order != right[-1] or (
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
    fields = next((i for i in range(frames, len(expected)) if expected[i].startswith("g ")), len(expected))
    for a, b in zip(expected[frames:fields], actual[frames:fields]):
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
    print(f"{fields-frames} ordered convex contacts match, max abs {worst:.9g}")
    split = fields + 2*6*169 + 30
    compare_fields(expected[fields:split], actual[fields:split])
    start = split
    for solver, threshold, accel, modify, following in (("TGS", "t", "a", "m", "T"), ("PGS", "T", "A", "M", "j")):
        print(f"Scene reports {solver}")
        for compare_group, tag, next_tag in ((compare_thresholds, threshold, accel),
                                             (compare_accelerations, accel, modify),
                                             (compare_modifications, modify, following)):
            stop = next((i for i in range(start, len(expected)) if expected[i].startswith(next_tag + " ")), len(expected))
            compare_group(expected[start:stop], actual[start:stop], tag)
            start = stop
    joints = start
    for solver in ("TGS", "PGS"):
        stop = joints + 12 * (13 + 942 + 943 + 150)
        print(f"Scene joints {solver}")
        compare_joints(expected[joints:stop], actual[joints:stop])
        joints = stop
    mirrors = len(expected)-32
    collision = mirrors-72
    sdf = collision-2*sum(SDF_LENGTHS)
    contacts = sdf-2*3*(320+192)
    d6 = contacts-2*6*513
    writes = d6-3*9*257
    end = writes-2*4*513
    compare_pgs(expected[joints:end-240], actual[joints:end-240])
    compare_integrated_shapes(expected[end-240:end], actual[end-240:end])
    compare_access(expected[end:collision], actual[end:collision])
    if resident is not None:
        print("Checking device-owned Direct scene")
        compare_access(expected[end:collision], resident.read_text(encoding="ascii").splitlines())
    compare_sdf_collisions(expected[collision:mirrors], actual[collision:mirrors])
    compare_sdf_mirrors(expected[mirrors:], actual[mirrors:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cuda", type=Path)
    parser.add_argument("vulkan", type=Path)
    parser.add_argument("--scenes", nargs=2, type=Path)
    parser.add_argument("--resident", type=Path)
    args = parser.parse_args()
    if args.resident and not args.scenes:
        parser.error("--resident requires --scenes")
    compare(args.cuda, args.vulkan)
    if args.scenes:
        compare_scenes(*args.scenes, resident=args.resident)
