# SPDX-License-Identifier: Apache-2.0
"""Run a private CUDA world-triangle attachment lifecycle control.

Supply the Release Ninja build, SurfacePinReference executable, stock reference
directory and a fresh output folder. The diagnostic never replaces stock files.
"""
import argparse
from array import array
import json
from pathlib import Path
import re
import shutil
import subprocess

from SurfaceSdfDiagnostic import split


def prepare(build, output):
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == 'NpDeformableAttachment.cpp')
    src = Path(unit['file'])
    text = src.read_text(encoding='utf8')
    tri = 'NpInternalAttachmentType::eSURFACE_TRI_RIGID_BODY'
    world = 'NpInternalAttachmentType::eSURFACE_TRI_GLOBAL_POSE'
    vertex = 'NpInternalAttachmentType::eSURFACE_VTX_GLOBAL_POSE'
    # The initial bind handles both variants. Make the remove/update
    # switches and the three triangular branches mirror its behavior.
    case = f'case {tri}:\n\t\tcase {vertex}:'
    test = f'if (mInternalAttachmentType == {tri})'
    if text.count(case) != 2 or text.count(test) != 3:
        raise RuntimeError('Unexpected attachment dispatch, check the reference revision')
    text = text.replace(case, f'case {world}:\n\t\t' + case)
    text = text.replace(test, test[:-1] + ' || mInternalAttachmentType == ' + world + ')')
    source = output / src.name
    source.write_text(text, encoding='utf8')
    obj = output / 'attachment.obj'
    args = split(unit['command'])
    args = args[:next(i for i, v in enumerate(args) if v.startswith('/Fo'))]
    args += ['/I' + str(src.parent), '/Fo' + str(obj), '/Fd' + str(output / 'local.pdb'), '/c', str(source)]
    subprocess.run(args, cwd=output, check=True)

    graph = (build / 'build.ninja').read_text(encoding='utf8')
    target = ': CXX_SHARED_LIBRARY_LINKER__PhysX_release '
    block, = (s for s in graph.split('\n\n') if target in s)
    objects = block.split(target, 1)[1].splitlines()[0].split(' |')[0].split()
    original, = (s for s in objects if Path(s).name == src.name + '.obj')
    objects[objects.index(original)] = str(obj)
    libs = re.search(r'(?m)^  LINK_LIBRARIES = (.+)', block).group(1)
    listing = output / 'objects.rsp'
    listing.write_text(''.join(f'"{p}"\n' for p in objects) + libs + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/dll', '/incremental:no', '/out:' + str(output / 'PhysX_64.dll'),
                    '/implib:' + str(output / 'local.lib'), '@' + str(listing)], cwd=build, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'reference_exe', 'stock', 'output'):
        parser.add_argument(name, type=Path)
    opt = parser.parse_args()
    build = opt.build.resolve(strict=True)
    exe = opt.reference_exe.resolve(strict=True)
    output = opt.output.resolve()
    world = (opt.stock / 'surface-world-v1.ref').read_bytes()
    identity = (opt.stock / 'surface-static-v1.ref').read_bytes()
    if len(identity) != 90112 * 4 or len(world) != len(identity):
        parser.error('Missing or partial stock traces')
    output.mkdir(parents=True)
    prepare(build, output)
    for name in ('PhysXGpu.dll', 'PhysXFoundation_64.dll', 'PhysXCommon_64.dll', 'PhysXCooking_64.dll'):
        path, = (build / 'lib/bin').glob('*/release/' + name)
        shutil.copy2(path, output)
    shutil.copy2(exe, output)
    result = output / 'diagnostic.ref'
    subprocess.run([str(output / exe.name), str(result), '0'], cwd=output, check=True)
    probe = result.read_bytes()
    if probe != identity:
        raise SystemExit('Diagnostic does not match identity-static control bitwise')
    delta = [abs(x-y) for x, y in zip(array('f', world), array('f', probe))]
    print('Diagnostic and identity-static match all 90112 values bitwise.')
    print('Stock world outliers', sum(v > 1e-5 for v in delta), 'peak', max(delta))


if __name__ == '__main__':
    main()
