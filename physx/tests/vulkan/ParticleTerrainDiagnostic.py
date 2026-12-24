# SPDX-License-Identifier: Apache-2.0
"""Isolate particle heightfield count overwrite in a private CUDA build.
Keep the stock, traced, count-only and spill-corrected outputs separate.
Compare each family with --mixed-field or --mixed-overflow as appropriate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from SurfaceSdfDiagnostic import build_gpu_probe


def record(folder, exe, mode, name):
    path = folder / name
    with path.with_suffix('.log').open('xb') as log:
        subprocess.run([exe, mode, path], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    if path.stat().st_size != 2 * 12 * 129 * 8 * 4:
        raise ValueError('Incomplete trace: ' + name)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Unexpected heightfield kernel at ' + old)
    return source.replace(old, new)


def trace_counts(source, store):
    # Only one heightfield instance participates. Read the preceding count
    # on the same thread and never inspect an unwritten contact slot.
    start = 'PxU32 contactWritten = 0;'
    source = replace_once(source, start, start + r"""
    PxU32 debugBefore = 0;
    if (particleIndex == 0 && sScratch->rigidId.isStaticBody())
        debugBefore = sScratch->oneWayContactCounts[particleIndex];
""")
    return replace_once(source, store, store + r"""
        if (particleIndex == 0)
        {
            const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 first = debugBefore ? sScratch->oneWayContactInfos[0].mNormal_PenW : zero;
            const float4 hit = contactCounts ? sPerParticleTempContacts[0] : zero;
            printf("HF p=0 start=(%.8g,%.8g,%.8g) before=%u hits=%u sum=%u final=%u "
                   "first=(%.9g,%.9g,%.9g,%.9g) terrain=(%.9g,%.9g,%.9g,%.9g)\n",
                   currentPos.x, currentPos.y, currentPos.z, debugBefore, contactCounts,
                   debugBefore + contactCounts, sScratch->oneWayContactCounts[particleIndex],
                   first.x, first.y, first.z, first.w, hit.x, hit.y, hit.z, hit.w);
        }
""")


def preserve_spill(source):
    # Apply only to the count-only control. Count actual static writes
    # and send the remaining suffix (possibly all hits) to the ordinary rows.
    assigned = 'contactWritten = PxMin(contactCounts, PxgParticleContactInfo::MaxStaticContactsPerParticle);'
    written = 'sScratch->oneWayContactNodeIndices[outputIndex] = sScratch->rigidId;'
    source = replace_once(source, assigned, '')
    source = replace_once(source, written, written + ' ++contactWritten;')
    return replace_once(source, 'contactIndex = contactStartIndex, src = 0;',
                        'contactIndex = contactStartIndex, src = contactWritten;')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path, help='Pinned CUDA Ninja release build')
    parser.add_argument('reference', type=Path, help='CUDA ParticleTerrainClient executable')
    parser.add_argument('output', type=Path, help='New diagnostic directory')
    parser.add_argument('--arch', type=int)
    parser.add_argument('--trace-count', action='store_true', help='Record particle zero counts in a separate build')
    parser.add_argument('--overflow', action='store_true', help='Exercise contacts beyond the static budget')
    args = parser.parse_args()
    build = args.build.resolve(strict=True)
    exe = args.reference.resolve(strict=True)
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for mode in ('field', 'quad'):
        name = 'stock-' + mode + '.ref'
        hashes[name] = record(folder, exe, '--mixed-' + mode, name)

    if args.overflow:
        for name in ('stock-overflow.ref', 'stock-overflow-repeat.ref'):
            hashes[name] = record(folder, exe, '--mixed-overflow', name)

    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == 'particleSystemHFMidPhaseCG.cu')
    source = Path(unit['file']).read_text(encoding='utf8')

    def probe(directory, code):
        dest = folder / directory
        dest.mkdir()
        build_gpu_probe(build, dest, unit, code, args.arch)
        for name in (exe.name, 'PhysX_64.dll', 'PhysXFoundation_64.dll', 'PhysXCommon_64.dll', 'PhysXCooking_64.dll'):
            shutil.copy2(exe.parent / name, dest)
        return dest / exe.name

    store = 'sScratch->oneWayContactCounts[particleIndex] = contactWritten;'
    counted = replace_once(source, store, '')
    control = probe('probe', counted)
    hashes['diagnostic-field.ref'] = record(folder, control, '--mixed-field', 'diagnostic-field.ref')
    if args.overflow:
        name = 'count-only-overflow.ref'
        hashes[name] = record(folder, control, '--mixed-overflow', name)
        corrected = probe('spill', preserve_spill(counted))
        name = 'diagnostic-overflow.ref'
        hashes[name] = record(folder, corrected, '--mixed-overflow', name)
    if args.trace_count:
        traced = probe('trace', trace_counts(source, store))
        for mode in (('field', 'overflow') if args.overflow else ('field',)):
            name = 'trace-' + mode + '.ref'
            hashes[name] = record(folder, traced, '--mixed-' + mode, name)
    (folder / 'manifest.json').write_text(json.dumps({'arch': args.arch, 'sha256': hashes}, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
