# SPDX-License-Identifier: Apache-2.0
"""Read completed CUDA collision tensors in an isolated host diagnostic.

All kernels and all remaining SDK objects come from the stock build.
Require unchanged actor data and scene reports before accepting the trace.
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
    unit, = (u for u in units if Path(u['file']).name == 'PxgSoftBodyCore.cpp')
    source = Path(unit['file']).read_text(encoding='utf8')
    old = 'PX_UNUSED(result);'
    start = source.index('mCudaContext->launchKernel(calculateTetraStressKernelFunction')
    index = source.index(old, start) + len(old)
    probe = r"""
            // Read back a completed result. No changes to CUDA kernel sources.
            PxgSoftBody observed;
            if(nbActiveSoftbodies!=1 || mCudaContext->streamSynchronize(mStream)!=CUDA_SUCCESS ||
                mCudaContext->memcpyDtoH(&observed,core->getSoftBodyBuffer().getDevicePtr(),sizeof(observed))!=CUDA_SUCCESS ||
                !observed.mNumTets || !(observed.mVolumeFlags & PxDeformableVolumeFlag::eCOMPUTE_STRESS_TENSOR))
                std::abort();
            const size_t size=sizeof(PxMat33)*observed.mNumTets;
            void* output=std::malloc(size);
            FILE* capture=nullptr;
            if(!output || mCudaContext->memcpyDtoH(output,reinterpret_cast<CUdeviceptr>(observed.mTetraStresses),size)!=CUDA_SUCCESS ||
               fopen_s(&capture,"volume-scene-stress-v1.ref","ab") || std::fwrite(output,1,size,capture)!=size ||
               std::fclose(capture)) std::abort();
            std::free(output);
"""
    local = directory / 'PxgSoftBodyCore.cpp'
    local.write_text('#include <cstdio>\n#include <cstdlib>\n'+source[:index]+probe+source[index:],encoding='utf8')
    args = split(unit['command'])
    args = [a for a in args[:args.index('-c')] if not a.startswith(('/Fo','/Fd'))]
    args += ['/I'+str(Path(unit['file']).parent), '/Foprobe.obj', '/Fdprobe.pdb', '-c', local]
    subprocess.run(args, cwd=directory, check=True)
    graph = (build / 'build.ninja').read_text(encoding='utf8')
    block, = (s for s in graph.split('\n\n') if ': CXX_SHARED_LIBRARY_LINKER__PhysXGpu_release ' in s)
    inputs = block.split(': CXX_SHARED_LIBRARY_LINKER__PhysXGpu_release ', 1)[1].splitlines()[0].split(' |')[0].split()
    original, = (s for s in inputs if Path(s).name == 'PxgSoftBodyCore.cpp.obj')
    objects = [directory / 'probe.obj' if s == original else build / s for s in inputs]
    if any(not p.is_file() or p.suffix not in ('.obj', '.res') for p in objects):
        raise ValueError('GPU build inputs unavailable')
    libs = re.search(r'(?m)^  LINK_LIBRARIES = (.+)', block).group(1)
    listing = directory / 'objects.rsp'
    listing.write_text(''.join(f'"{p}"\n' for p in objects) + libs + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/dll', '/incremental:no', '/delayload:nvcuda.dll',
                    '/out:' + str(directory / 'PhysXGpu.dll'), '/implib:' + str(directory / 'probe.lib'),
                    '@' + str(listing)], cwd=build, check=True)


def main(build, binary, grid=False):
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        folder = Path(tmp)
        build_diagnostic(build, folder)
        for name in ('volume.exe', 'PhysX_64.dll','PhysXCommon_64.dll','PhysXFoundation_64.dll','PhysXCooking_64.dll'):
            shutil.copy2(binary / name, folder)
        trace = folder / 'volume-scene-stress-v1.ref'
        target = 'volume-grid-stress-v1.ref' if grid else trace.name
        for iteration in range(2):
            state = folder / ('volume-grid-v1.ref' if grid else 'volume-v2.ref')
            reports = folder / ('volume-grid-reports-v1.ref' if grid else 'volume-reports-v1.ref')
            subprocess.run([folder / 'volume.exe', state, '--grid-stress' if grid else '--stress', reports], cwd=folder, check=True)
            for output in (state,reports):
                if output.read_bytes() != (build/output.name).read_bytes():
                    raise ValueError('Stress capture changed the stock CUDA trajectory')
            data = trace.read_bytes()
            if not data or (iteration and data != previous):
                raise ValueError('Non-reproducible CUDA stress trace')
            if not iteration:
                previous = data
                trace.unlink()
        trace.replace(build/target)


if __name__ == '__main__':
    main(*(Path(p).resolve(strict=True) for p in sys.argv[1:3]), grid='--grid' in sys.argv[3:])
