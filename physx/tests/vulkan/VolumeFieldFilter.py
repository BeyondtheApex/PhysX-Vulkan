# SPDX-License-Identifier: Apache-2.0
"""Compare stock and independently filter-aware CUDA soft-body heightfield contacts."""
from array import array
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from SurfaceNetTiming import once
from SurfaceSdfDiagnostic import compile_gpu_probe, link_gpu_probes, split
from VolumeTerrainOrder import build_client, copy_runtime, digest, run, unit


def patch_kernel(text):
    start = text.index('void sbHeightfieldCollision(')
    end = text.index('atomicMax(stackSizeNeededOnDevice', start)
    code = text[start:end]
    # Pass the same sorted actor/tetrahedron table used by triangle meshes
    # through both the entry point and the per-warp contact function.
    token = 'shapeToRigidRemapTable,'
    if code.count(token) != 3:
        raise ValueError('Unexpected heightfield kernel signatures')
    code = code.replace(token, token + '\n    PxgRigidFilterPair* filterPairs, const PxU32 nbFilters,', 2)
    code = once(code, '\n\t\t\tshapeToRigidRemapTable,', '\n\t\t\tshapeToRigidRemapTable, filterPairs, nbFilters,')
    key = 'const PxgSoftBody& softbody = softbodies[softbodyId];'
    code = once(code, key, key + """
    const PxU32 tet = PxEncodeSoftBodyIndex(softbodyId, tetrahedronInd);
    if (find(filterPairs, nbFilters, shapeToRigidRemapTable[heightfieldCacheRef].getInd(), tet))
        return;
""")
    return text[:start] + code + text[end:]


def patch_host(text):
    start = text.index('CUfunction sbHFContactGenkernelFunction')
    end = text.index('mCudaContext->launchKernel(sbHFContactGenkernelFunction', start)
    key = 'PX_CUDA_KERNEL_PARAM(shapeToRigidRemapTabled),'
    code = once(text[start:end], key, key + """
            PX_CUDA_KERNEL_PARAM(filters),
            PX_CUDA_KERNEL_PARAM(nbFilters),""")
    return text[:start] + """CUdeviceptr filters = simulationCore->getRigidSoftBodyFilters();
        const PxU32 nbFilters = simulationCore->getNbRigidSoftBodyFilters();
        """ + code + text[end:]


def build_control(build, folder, arch):
    entry = unit(build, 'PxgNarrowphaseCore.cpp')
    src = Path(entry['file'])
    local = folder / src.name
    local.write_text(patch_host(src.read_text(encoding='utf8')), encoding='utf8')
    host = folder / (src.name + '.obj')
    flags = split(entry['command'])
    flags = flags[:next(i for i, x in enumerate(flags) if x.startswith('/Fo'))]
    subprocess.run([*flags, '/I'+str(src.parent), '/c', '/Fo'+str(host), local], cwd=folder, check=True)
    cu = unit(build, 'softbodyPrimitives.cu')
    device = folder / 'softbodyPrimitives.cu.obj'
    compile_gpu_probe(folder, cu, patch_kernel(Path(cu['file']).read_text(encoding='utf8')), arch, device)
    link_gpu_probes(build, folder, {p.name: p for p in (host, device)})


HERE = Path(__file__).resolve().parent
MODE = 32 * 72


def cuda_client(build, folder, reinsert):
    sdk = Path(unit(build, 'PxgNarrowphaseCore.cpp')['file']).parents[3]
    binary, = build.glob('lib/bin/*/release/PhysX_64.dll')
    src = HERE / 'VolumePairReference.cpp'
    if reinsert:
        # Match the extra dynamic-endpoint checks in VolumePartnerRegression.
        code = once(src.read_text(encoding='utf8'), 'PxDeformableElementFilter* filter=nullptr;',
                    'PxDeformableElementFilter *filter=nullptr,*duplicate=nullptr;')
        code = once(code, 'filter=filterRigid(sdk,*actors[0].body,*target,mode);', """
        filter=filterRigid(sdk,*actors[0].body,*target,mode);
        duplicate=filterRigid(sdk,*actors[0].body,*target,mode^4);
        if(!duplicate) return false;""")
        code = once(code, 'if(f==4) PX_RELEASE(filter);', """
        if(f==1 && driverFilter)
        {
            PX_RELEASE(duplicate);
            if(!(mode&4))
            {
                scene->removeActor(*driver);
                if(!scene->addActor(*driver)) return false;
            }
        }
        if(f==4) PX_RELEASE(filter);""")
        src = folder / 'reinsert.cpp'
        src.write_text(code, encoding='utf8')
    exe = folder / ('reinsert.exe' if reinsert else 'original.exe')
    subprocess.run(['cl', '/nologo', '/EHsc', '/MD', '/O2', '/std:c++17', '/W4', '/WX', '/DNDEBUG',
                    '/I'+str(sdk / 'include'), '/I'+str(HERE), src, '/Fe'+str(exe), '/link',
                    '/LIBPATH:'+str(binary.parent), 'PhysXCooking_64.lib', 'PhysX_64.lib',
                    'PhysXFoundation_64.lib', 'PhysXCommon_64.lib', 'PhysXExtensions_static_64.lib'],
                   cwd=folder, check=True)
    return exe


def read(path, modes=64):
    data = array('f', path.read_bytes())
    if len(data) != modes * MODE or not all(map(math.isfinite, data)):
        raise ValueError(f'Invalid trajectory {path}')
    return data


def compare(a, b):
    if len(a) != len(b):
        raise ValueError('Mismatched trajectories')
    errors = [abs(x-y) for x,y in zip(a,b)]
    bad = [i for i, error in enumerate(errors) if error > 1e-5]
    return dict(bitwise=a.tobytes() == b.tobytes(), over=len(bad), peak=max(errors),
                modes=sorted({i//MODE for i in bad}),
                first=[bad[0]//MODE, bad[0]//72%32, bad[0]%72] if bad else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('cuda', 'vulkan', 'refs', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--arch', type=int)
    args = cli.parse_args()
    refs = args.refs.resolve(strict=True)
    baseline = refs / 'volume-driver-filter-v1.ref'
    mask_path = refs / 'volume-driver-field-mask-v1.ref'
    raw = read(baseline)
    mask = read(mask_path, 4)
    build = args.cuda.resolve(strict=True)
    public = args.vulkan.resolve(strict=True)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cuda = root / 'control'
    vk = root / 'vulkan'
    stock = root / 'stock'
    for folder, src in ((vk, public), (stock, build), (cuda, build)):
        folder.mkdir()
        dll, = src.glob('lib/bin/*/release/PhysX_64.dll')
        copy_runtime(dll.parent, folder)
        shutil.copy2(dll, folder)
    stock_cuda, = build.glob('lib/bin/*/release/PhysXGpu.dll')
    shutil.copy2(stock_cuda, stock)
    # Never load the control DLL in the stock process. Both executables
    # run with only their own local copy of the GPU module.
    for variant in (False, True):
        exe = cuda_client(build, stock, variant)
        shutil.copy2(exe, cuda)
    build_client(public, vk, ('DriverFilter',))
    build_control(build, cuda, args.arch)
    os.environ['VK_LAYER_VALIDATE_SYNC'] = '1'
    report = dict(raw=digest(baseline), mask=digest(mask_path), stock_gpu=digest(stock_cuda),
                  control_gpu=digest(cuda / 'PhysXGpu.dll'), trials=[])
    ok = True
    for trial in (1, 2):
        code = run(vk, str(trial), [vk / 'client.exe', refs / 'particles.ref'])
        if code not in (0, 7):
            raise RuntimeError(f'Vulkan capture failed with code {code}')
        target = vk / f'{trial}.bin'
        (vk / 'driverfilter.bin').rename(target)
        values = read(target)
        row = dict(trial=trial, vulkan=digest(target), raw_exit=code, vs_raw=compare(values, raw),
                   vs_mask=compare(values[48*MODE:52*MODE], mask), captures={})
        for folder in (stock, cuda):
            for variant in ('original', 'reinsert'):
                name = f'{trial}-{variant}'
                path = folder / (name + '.bin')
                if run(folder, name, [folder / (variant + '.exe'), path, '--driverfilter']):
                    raise RuntimeError(f'CUDA capture failed for {path}')
                data = read(path)
                metrics = dict(sha256=digest(path), vs_raw=compare(data, raw), vs_vulkan=compare(data, values),
                               vs_mask=compare(data[48*MODE:52*MODE], mask))
                row['captures'][f'{folder.name}-{variant}'] = metrics
                if folder == cuda:
                    ok &= metrics['vs_vulkan']['over'] == 0 and metrics['vs_mask']['over'] == 0
        report['trials'].append(row)
        (root / f'trial-{trial}.json').write_text(json.dumps(row, indent=2), encoding='utf8')
        print(json.dumps(row), flush=True)
    (root / 'controls.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    if not ok:
        raise SystemExit('Independent filter controls differ. Inspect controls.json.')


if __name__ == '__main__':
    main()
