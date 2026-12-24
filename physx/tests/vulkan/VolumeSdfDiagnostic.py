# SPDX-License-Identifier: Apache-2.0
"""Capture an isolated CUDA diagnostic with explicit SDF material indices.

Run only in the reference build. Use the exact compilation options and GPU
objects from CMake, changing a single translation unit in a private folder.
No candidate physics code is linked into either reference.
"""
import ctypes
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def split(command):
    count = ctypes.c_int()
    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.restype = ctypes.POINTER(ctypes.c_wchar_p)
    vec = parse(command, ctypes.byref(count))
    try:
        return vec[:count.value]
    finally:
        ctypes.windll.kernel32.LocalFree(vec)


def build_diagnostic(build, directory):
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == 'softbodySoftbodyMidPhase.cu')
    source = Path(unit['file']).read_text(encoding='utf8')
    old = 'writer.writeContactNoBarycentric(contactIndex,'
    tail = 'sep), pairId0, pairId1, rigidId.getInd());'
    if source.count(old) != 1 or source.count(tail) != 1:
        raise ValueError('Unexpected SDF contact writer')
    # Use the upstream rigid writer, including the initial collision flag,
    # as for the other rigid primitives. Do not change the SDF search.
    new = 'writer.writeRigidVsDeformableContactNoBarycentric(contactIndex,'
    source = source.replace(tail, 'sep), pairId0, pairId1, rigidId.getInd(), trimeshShape.materialIndex);')
    local = directory / 'softbodySoftbodyMidPhase.cu'
    local.write_text(source.replace(old, new), encoding='utf8')
    args = split(unit['command'])
    args = args[:args.index('-c')] + ['-c', local, '-o', 'probe.obj', '-Xcompiler=-Fdprobe.pdb,-FS']
    subprocess.run(args, cwd=directory, check=True)

    graph = (build / 'build.ninja').read_text(encoding='utf8')
    block, = (s for s in graph.split('\n\n') if ': CXX_SHARED_LIBRARY_LINKER__PhysXGpu_release ' in s)
    inputs = block.split(': CXX_SHARED_LIBRARY_LINKER__PhysXGpu_release ', 1)[1].splitlines()[0].split(' |')[0].split()
    original, = (s for s in inputs if Path(s).name == 'softbodySoftbodyMidPhase.cu.obj')
    objects = [directory / 'probe.obj' if s == original else build / s for s in inputs]
    if any(not p.is_file() or p.suffix not in ('.obj', '.res') for p in objects):
        raise ValueError('GPU build inputs unavailable')
    libs = re.search(r'(?m)^  LINK_LIBRARIES = (.+)', block).group(1)
    listing = directory / 'objects.rsp'
    listing.write_text(''.join(f'"{p}"\n' for p in objects) + libs + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/dll', '/incremental:no', '/delayload:nvcuda.dll',
                    '/out:' + str(directory / 'PhysXGpu.dll'), '/implib:' + str(directory / 'probe.lib'),
                    '@' + str(listing)], cwd=build, check=True)


def main(build, binary):
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        folder = Path(tmp)
        build_diagnostic(build, folder)
        for name in ('volumepair.exe', 'PhysX_64.dll', 'PhysXCommon_64.dll',
                     'PhysXFoundation_64.dll', 'PhysXCooking_64.dll'):
            shutil.copy2(binary / name, folder)
        trace = folder / 'volume-sdf-material-v1.ref'
        run = subprocess.run([folder / 'volumepair.exe', trace, '--sdfpair'],
                             cwd=folder, check=True, capture_output=True)
        if run.stdout or run.stderr or trace.stat().st_size != 16 * 32 * 72 * 4:
            raise ValueError(f'Unexpected SDF material capture output {run.stdout!r} {run.stderr!r}')
        trace.replace(build / trace.name)


if __name__ == '__main__':
    main(*(Path(p).resolve(strict=True) for p in sys.argv[1:]))
