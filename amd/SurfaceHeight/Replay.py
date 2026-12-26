# SPDX-License-Identifier: Apache-2.0
"""Read single-triangle heightfield archives (capture 34). No Vulkan API, CUDA API, GPU, or build."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import math
import struct

HERE = Path(__file__).resolve().parent
DATA = HERE / 'evidence'
NAME = 'surface-height-v1.ref'
N = 128 * 16 * 44
BASE = 'bf7a308cc929f25dd2347359cb6c164c67b2b1529d8881b38ded08fb19833465'


def require(ok, why):
    if not ok:
        raise ValueError(str(why))


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def load(path):
    raw = path.read_bytes()
    require(len(raw) == 4*N, f'wrong length {path}')
    data = struct.unpack(f'<{N}f', raw)
    require(all(map(math.isfinite, data)), f'nonfinite values {path}')
    return raw, data


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def address(i):
    field = i % 44
    if field < 36:
        name = ('position', 'velocity', 'rest')[field//12]
        name += f'[{field%12//4}].' + 'xyzw'[field%4]
    else:
        name = ('min.x', 'min.y', 'min.z', 'max.x', 'max.y', 'max.z', 'wake', 'sleep')[field-36]
    return {'mode': i//704, 'frame': i//44%16, 'field': field, 'name': name}


def compare(x, y):
    """x is the Vulkan sample. y is stock or the specified control."""
    xraw, vk = x
    yraw, ref = y
    diffs = [f32(abs(a-b)) for a, b in zip(vk, ref)]
    limit = f32(1.e-5)
    bad = [i for i, val in enumerate(diffs) if val > limit]
    exact = [i for i, d in enumerate(diffs) if d and
             ((i%44 < 36 and (i%4 == 3 or i%44 >= 24)) or i%44 == 43)]
    changed = next((i//4 for i, (a,b) in enumerate(zip(xraw,yraw)) if a != b), None)

    def detail(i):
        if i is None:
            return None
        return dict(address(i), vk=vk[i], reference=ref[i], diff=diffs[i])

    imax = diffs.index(max(diffs))
    return {'bitwise_equal': changed is None, 'first_bits': detail(changed),
            'over': len(bad), 'checked': N, 'modes_over': len({i//704 for i in bad}),
            'first_over': detail(bad[0] if bad else None),
            'peak': detail(imax), 'exact_violations': len(exact),
            'mode16_frame0_bitwise_equal': xraw[16*2816:16*2816+176] == yraw[16*2816:16*2816+176],
            'mode16_first_over': detail(next((i for i in bad if i//704 == 16), None)),
            'passed': not bad and not exact}


def magnitude(sample):
    raw, values = sample
    i = max(range(N), key=lambda k: abs(values[k]))
    return {'sha256': sha(raw), 'largest_abs_field': dict(address(i), value=values[i]),
            'modes_above_10000': sorted({k//704 for k,v in enumerate(values) if abs(v)>1.e4}),
            'vertex1_z_frame1_mode16': values[16*704+44+6],
            'vertex1_vz_frame1_mode16': values[16*704+44+18]}


def contacts(path):
    # Published text has four location, four normal and three common barycentric
    # components. Exclude line ID and the non-equivalent last scalar.
    group = path.read_text().splitlines()
    count = int(group[0])
    rows = Counter()
    for row in group[1:1+count]:
        values = list(map(float, row.replace('|', ' ').split()))
        require(len(values) == 13 and all(map(math.isfinite, values)), path)
        rows[tuple(values[1:12])] += 1
    require(sum(rows.values()) == count, path)
    return rows


def traces(stock):
    data = {}
    for mode, frame in ((4,0), (16,1)):
        stem = f'{mode}-{frame}.txt'
        trace = (DATA/f'cuda-{mode}.fp32').read_bytes()
        require(trace == stock[0][mode*2816:(mode+1)*2816], 'trace differs from stock')
        cu = contacts(DATA/('cuda-'+stem))
        vk = contacts(DATA/('vulkan-'+stem))
        data[mode] = {'frame': frame, 'cuda_trace_matches_stock_704': True,
                      'cu_rows': sum(cu.values()), 'vk_rows': sum(vk.values()),
                      'cu_only': list((cu-vk).elements()), 'vk_only': list((vk-cu).elements())}
    return data


def check_files():
    manifest = json.loads((HERE/'Hashes.json').read_text(encoding='utf-8'))
    for filename, expected in manifest.items():
        path = HERE/filename
        data = path.read_bytes()
        if path.suffix != '.fp32':
            data = data.replace(b'\r\n', b'\n')
        require(sha(data) == expected, 'archive hash mismatch: '+filename)


def reference(source):
    path = Path(source) if source else DATA/'stock.fp32'
    if path.is_dir():
        path = path/NAME
    sample = load(path)
    require(sha(sample[0]) == BASE, 'expected unmodified CUDA reference from M210')
    return sample


def analyze(source=None, supplied=None):
    check_files()
    stock = reference(source)
    samples = {'stock': stock}
    for kind in ('history', 'vertex', 'height', 'both', 'preview'):
        samples[kind] = load(DATA/(kind+'.fp32'))
    result = {key: compare(samples['history'], sample) for key, sample in samples.items() if key != 'history'}
    report = {'samples': {k: magnitude(v) for k,v in samples.items()},
              'history_vs_references': result, 'archived_contact_rows': traces(stock),
              'preview_vs_stock': compare(samples['preview'], stock)}
    require(result['both']['bitwise_equal'], 'combined control mismatch')
    require(result['stock']['over'] == 13917 and not result['stock']['passed'], 'stock mismatch verdict changed')
    if supplied:
        other = load(supplied)
        report['separate_capture'] = {'summary': magnitude(other),
                                      'vs_stock': compare(other, stock),
                                      'vs_preview': compare(other, samples['preview']),
                                      'vs_history': compare(other, samples['history'])}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', type=Path, help='Unmodified surface-height-v1.ref or containing directory')
    parser.add_argument('--vulkan', type=Path, help='Separate raw 128 x 16 x 44 little-endian FP32 capture')
    args = parser.parse_args()
    report = analyze(args.ref, args.vulkan)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.vulkan and not report['separate_capture']['vs_stock']['passed']:
        return 7
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
