# SPDX-License-Identifier: Apache-2.0
"""Build an isolated registration control for eDISABLE_RIGID_COLLISION.

Use a CUDA Release Ninja build and a new folder. Copy the desired reference
client into this folder and write its outputs under new diagnostic names.
The optional stream wait is an independent second control for volume pairs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from SurfaceSdfDiagnostic import split
from VolumeParticleEventDiagnostic import build_probe


def prepare(build, output):
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == 'ScParticleSystemSim.cpp')
    src = Path(unit['file'])
    text = src.read_text(encoding='utf8')
    key = 'addToAABBMgr(Bp::FilterType::PARTICLESYSTEM);'
    if text.count(key) != 1:
        raise RuntimeError('Unexpected particle registration')
    # Preserve bounds reservation and transform-cache initialization, then
    # perform the same deregistration as ParticleSystemCore::setFlags.
    text = text.replace(key, key + '''
    if (getCore().getFlags() & PxParticleFlag::eDISABLE_RIGID_COLLISION)
        destroyLowLevelVolume();''')
    source = output / src.name
    source.write_text(text, encoding='utf8')
    obj = output / 'registration.obj'
    args = split(unit['command'])
    args = args[:next(i for i, v in enumerate(args) if v.startswith('/Fo'))]
    args += ['/I' + str(src.parent), '/Fo' + str(obj), '/Fd' + str(output / 'local.pdb'), '/c', str(source)]
    subprocess.run(args, cwd=output, check=True)

    graph = (build / 'build.ninja').read_text(encoding='utf8')

    def target(rule):
        key = ': CXX_' + rule + '_release '
        block, = (s for s in graph.split('\n\n') if key in s)
        objects = block.split(key, 1)[1].splitlines()[0].split(' |')[0].split()
        return objects, block

    archive, _ = target('STATIC_LIBRARY_LINKER__SimulationController')
    old, = (s for s in archive if Path(s).name == src.name + '.obj')
    archive[archive.index(old)] = '"' + str(obj) + '"'
    listing = output / 'archive.rsp'
    listing.write_text('\n'.join(archive) + '\n', encoding='mbcs')
    lib = output / 'controller.lib'
    subprocess.run(['lib', '/nologo', '/out:' + str(lib), '@' + str(listing)], cwd=build, check=True)

    objects, block = target('SHARED_LIBRARY_LINKER__PhysX')
    libs = re.search(r'(?m)^  LINK_LIBRARIES = (.+)', block).group(1).split()
    prior, = (s for s in libs if Path(s).name == 'SimulationController_static_64.lib')
    libs[libs.index(prior)] = '"' + str(lib) + '"'
    listing = output / 'objects.rsp'
    listing.write_text('\n'.join(objects + libs) + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/dll', '/incremental:no', '/out:' + str(output / 'PhysX_64.dll'),
                    '/implib:' + str(output / 'local.lib'), '@' + str(listing)], cwd=build, check=True)


def rigid_client(build, output, include):
    # Diagnostic only. Require pairFound/pairLost to be absent in both
    # disabled orders. Use the exact public particle filters suite.
    tests = Path(__file__).resolve().parent
    text = (tests / 'ParticleBoxReference.cpp').read_text(encoding='utf8')
    key = '#ifndef TEST_CUDA\n        absent |= mode==Filter::disableBeforeAdd;\n#endif'
    if text.count(key) != 1:
        raise RuntimeError('Unexpected filter callback check')
    text = text.replace(key, '        absent |= mode==Filter::disableBeforeAdd;')
    start = text.index('bool compareScenes(')
    end = text.index('int main(', start)
    # Place the suite in its own executable so diagnostic output cannot
    # replace any of the official SDK traces.
    main = text[end:text.index('    auto* cpu=links?', end)]
    main = main[:main.index('    const bool links')] + '''    if(argc!=2) return 1;
''' + main[main.index('    PxDefaultAllocator'):]
    text = text[:start] + '}\n' + main + r'''
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    Trace trace={};
    bool ok=physics && context && cpu && !fopen_s(&trace.file,argv[1],"wbx") &&
        suite(*physics,*context,*cpu,trace,Series::filters);
    if(trace.file && std::fclose(trace.file)) ok=false;
    if(cpu) cpu->release();
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
'''
    source = output / 'rigid.cpp'
    source.write_text(text, encoding='utf8')
    dll, = (build / 'lib/bin').glob('*/release/PhysX_64.dll')
    cmd = ['cl', '/nologo', '/EHsc', '/MD', '/O2', '/std:c++17', '/DNDEBUG', '/DTEST_CUDA',
           '/I' + str(include), '/I' + str(tests), 'rigid.cpp', '/Ferigid.exe',
           '/link', '/LIBPATH:' + str(dll.parent), 'PhysXCooking_64.lib', 'PhysX_64.lib',
           'PhysXFoundation_64.lib', 'PhysXCommon_64.lib', 'PhysXExtensions_static_64.lib']
    subprocess.run(cmd, cwd=output, check=True)
    subprocess.run([output / 'rigid.exe', 'control-pairs.ref'], cwd=output, check=True)


def check_control(label, stock, actual, header, total, row, before, after, count):
    original = stock.read_bytes()
    result = actual.read_bytes()
    if len(original) != total or len(result) != total or not original.startswith(header):
        raise ValueError(f'{label}: wrong reference revision or length')
    start = len(header) + row * before
    end = start + row * count
    other = len(header) + row * after
    if original[start:end] == original[other:other+row*count]:
        raise ValueError(f'{label}: original has no contrast between insertion orders')
    if result[:start] != original[:start] or result[end:] != original[end:]:
        raise ValueError(f'{label}: changes outside pre-insertion disable cases')
    if result[start:end] != result[other:other+row*count]:
        raise ValueError(f'{label}: pre/post-insertion disable cases still differ')
    print(f'{label}: only pre-insertion cases changed, {count*row//4} values match post-insertion exactly')


def check_rigid(stock, actual):
    check_control('rigid', stock, actual, b'PhysX-4f5f4773/PairFlags/4\0', 17051, 512, 7, 9, 1)


def check_surface(stock, actual):
    check_control('surface', stock, actual, b'', 3162624, 131776, 16, 18, 2)


def check_volume(actual):
    # Independent of the two enabled controls. In PGS those can vary
    # unless the reverse dependency was also applied.
    data = actual.read_bytes()
    if len(data) != 36864 or data[12288:24576] != data[24576:]:
        raise ValueError('volume: pre/post-insertion disable cases differ')
    print('volume: 3072 disabled values match post-insertion exactly')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--rigid-include', type=Path, help='Run a registration control using the stock SDK headers')
    parser.add_argument('--stock', type=Path, help='Unmodified CUDA reference directory')
    parser.add_argument('--surface', type=Path, help='Stock surface_particle_many.exe')
    parser.add_argument('--volume', type=Path, help='Stock volume_particle_disable.exe')
    opt = parser.parse_args()
    if (opt.surface or opt.rigid_include) and not opt.stock:
        parser.error('provide --stock for surface and rigid controls')
    build = opt.build.resolve(strict=True)
    output = opt.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    prepare(build, output)
    if opt.wait:
        probe = output / 'wait'
        probe.mkdir()
        build_probe(build, probe)
    hashes = {}
    for name in ('PhysXGpu.dll', 'PhysXFoundation_64.dll', 'PhysXCommon_64.dll', 'PhysXCooking_64.dll', 'PhysX_64.dll'):
        path, = (build / 'lib/bin').glob('*/release/' + name)
        dest = output / name
        if name != 'PhysX_64.dll':
            shutil.copy2(output / 'wait' / name if opt.wait and name == 'PhysXGpu.dll' else path, dest)
        hashes[name] = dict(original=hashlib.sha256(path.read_bytes()).hexdigest(),
                            diagnostic=hashlib.sha256(dest.read_bytes()).hexdigest())
    (output / 'control.json').write_text(json.dumps(dict(wait=opt.wait, files=hashes), indent=2), encoding='utf8')
    if opt.rigid_include:
        rigid_client(build, output, opt.rigid_include.resolve(strict=True))
        check_rigid(opt.stock / 'particle-pair-modes-v4.ref', output / 'control-pairs.ref')
    for name, exe in (('surface', opt.surface), ('volume', opt.volume)):
        if not exe:
            continue
        dest = output / (name + '.exe')
        shutil.copy2(exe, dest)
        trace = output / ('control-' + name + '.ref')
        subprocess.run([dest, trace], cwd=output, check=True)
        if name == 'surface':
            check_surface(opt.stock / 'surface-particle-many-v1.ref', trace)
        else:
            check_volume(trace)


if __name__ == '__main__':
    main()
