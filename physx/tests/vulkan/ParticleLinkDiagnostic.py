# SPDX-License-Identifier: Apache-2.0
"""Capture the stock CUDA trace and an isolated child propagation diagnostic.

Run only in the reference build. Use the exact compilation options and GPU
objects from CMake, changing a single translation unit in a private folder.
No candidate physics code is linked into either reference.
"""
import ctypes
import json
from pathlib import Path
import re
import shutil
import struct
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
    unit, = (u for u in units if Path(u['file']).name == 'rigidDeltaAccum.cu')
    source = Path(unit['file']).read_text(encoding='utf8')
    old = 'addSpatialVector(artiLinks[linkID].mSolverSpatialImpulse, -impulse, artiIndexInBlock);'
    if source.count(old) != 1:
        raise ValueError("Unexpected particle impulse writer")
    # averageLinkImpulsesAndPropagate visits children up to this index
    # and adds Z to their solver accounting. Do not count it twice.
    new = ('atomicMax(&articulation.mLinkWithDeferredImpulse[artiIndexInBlock], linkID);\n'
           '\t\t\t\t\t\tif(linkID==0) ' + old)
    local = directory / 'rigidDeltaAccum.cu'
    local.write_text(source.replace(old, new), encoding='utf8')
    args = split(unit['command'])
    args = args[:args.index('-c')] + ['-c', local, '-o', 'probe.obj', '-Xcompiler=-Fdprobe.pdb,-FS']
    subprocess.run(args, cwd=directory, check=True)

    graph = (build / 'build.ninja').read_text(encoding='utf8')
    block, = (s for s in graph.split('\n\n') if ': CXX_SHARED_LIBRARY_LINKER__PhysXGpu_release ' in s)
    inputs = block.split(': CXX_SHARED_LIBRARY_LINKER__PhysXGpu_release ', 1)[1].splitlines()[0].split(' |')[0].split()
    original, = (s for s in inputs if Path(s).name == 'rigidDeltaAccum.cu.obj')
    objects = [directory / 'probe.obj' if s == original else build / s for s in inputs]
    if any(not p.is_file() or p.suffix not in ('.obj', '.res') for p in objects):
        raise ValueError('GPU build inputs unavailable')
    libs = re.search(r'(?m)^  LINK_LIBRARIES = (.+)', block).group(1)
    listing = directory / 'objects.rsp'
    listing.write_text(''.join(f'"{p}"\n' for p in objects) + libs + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/dll', '/incremental:no', '/delayload:nvcuda.dll',
                    '/out:' + str(directory / 'PhysXGpu.dll'), '/implib:' + str(directory / 'probe.lib'),
                    '@' + str(listing)], cwd=build, check=True)


def capture(folder, path):
    subprocess.run([folder / 'particle-box.exe', '--links', path], cwd=folder, check=True)
    if path.stat().st_size != 64 * 8 * 46 * 4:
        raise ValueError("Incomplete link trace")
    return list(struct.iter_unpack('<46f', path.read_bytes()))


def main(build, binary):
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        folder = Path(tmp)
        stock = folder / 'particle-links-stock-v1.ref'
        probe = folder / 'particle-links-propagated-v1.ref'
        ref = capture(binary, stock)
        build_diagnostic(build, folder)
        for name in ('particle-box.exe', 'PhysX_64.dll', 'PhysXCommon_64.dll',
                     'PhysXFoundation_64.dll', 'PhysXCooking_64.dll'):
            shutil.copy2(binary / name, folder)
        trace = capture(folder, probe)
        for case in range(64):
            delta = max(abs(a-b) for i in range(case*8, case*8+8) for a,b in zip(ref[i], trace[i]))
            if (delta > 1.e-5) != (not (case & 4) and case not in (2, 3)):
                raise ValueError(f'Unexpected propagation diagnostic at case {case}')
        for path in stock, probe:
            path.replace(build / path.name)


if __name__ == '__main__':
    main(*(Path(p).resolve(strict=True) for p in sys.argv[1:]))
