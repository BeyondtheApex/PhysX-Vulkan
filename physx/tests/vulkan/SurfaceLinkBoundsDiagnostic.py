# SPDX-License-Identifier: Apache-2.0
"""Probe TGS cloth bounds in a private copy of a Release Ninja CUDA build.
Use the TEST_SURFACE_LINK_MULTI + TEST_SURFACE_LINK_UPLOAD CUDA client and
an unmodified TEST_SURFACE_LINK_MULTI reference. The probe is not stock.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from SurfaceSdfDiagnostic import split


def prepare(build, folder):
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == 'PxgFEMClothCore.cpp')
    source = Path(unit['file'])
    text=source.read_text(encoding='utf8')
    key="mSpeculativeCCDContactOffset.allocate("
    if text.count(key) != 1:
        raise RuntimeError('Unexpected cloth buffer allocation')
    text=text.replace(key,"const bool initial = !mSpeculativeCCDContactOffset.getDevicePtr();\n            "+key)
    pos=text.index('PX_UNUSED(result);',text.index('launchKernel(preIntegrateKernelFunction'))+len('PX_UNUSED(result);')
    text=text[:pos]+'''
                if(initial && mIsTGS)
                    mCudaContext->memsetD8Async(updateClothContactPairsd.mPtr,1,1,bpStream);
    ''' + text[pos:]
    local=folder/source.name
    local.write_text(text,encoding="utf8")
    obj=folder/'probe.obj'
    args=split(unit['command'])
    args=args[:next(i for i,v in enumerate(args) if v.startswith('/Fo'))]
    args.extend(['/I'+str(source.parent),'/Fo'+str(obj),'/Fd'+str(folder/'probe.pdb'),'/c',str(local)])
    subprocess.run(args,cwd=folder,check=True)
    graph=(build/'build.ninja').read_text(encoding='utf8')
    target=': CXX_SHARED_LIBRARY_LINKER__PhysXGpu_release '
    block,=(s for s in graph.split('\n\n') if target in s)
    objects=block.split(target,1)[1].splitlines()[0].split(' |')[0].split()
    libs=re.search(r'(?m)^  LINK_LIBRARIES = (.+)',block).group(1)
    original, = (s for s in objects if Path(s).name == source.name + ".obj")
    objects[objects.index(original)]=str(obj)
    listing=folder/'objects.rsp'
    listing.write_text('\n'.join(f'"{p}"' for p in objects)+'\n'+libs+'\n',encoding='mbcs')
    subprocess.run(['link','/nologo','/dll','/incremental:no','/delayload:nvcuda.dll','/out:'+str(folder/'PhysXGpu.dll'),'/implib:'+str(folder/'probe.lib'),'@'+str(listing)],cwd=build,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('upload_client', type=Path)
    parser.add_argument('stock_translated', type=Path)
    parser.add_argument('output', type=Path)
    opt = parser.parse_args()
    build = opt.build.resolve(strict=True)
    client = opt.upload_client.resolve(strict=True)
    stock = opt.stock_translated.read_bytes()
    if len(stock) != 30592 * 4:
        parser.error('Expected the 20-mode SurfaceLinkMulti trace')
    output = opt.output.resolve()
    output.mkdir(parents=True)
    prepare(build, output)
    for name in ('PhysX_64.dll', 'PhysXFoundation_64.dll', 'PhysXCommon_64.dll', 'PhysXCooking_64.dll'):
        path = client.parent / name
        if not path.is_file():
            path, = (build / 'lib/bin').glob('*/release/' + name)
        shutil.copy2(path, output)
    shutil.copy2(client, output)
    result = output / 'diagnostic.ref'
    subprocess.run([str(output / client.name), str(result)], cwd=output, check=True)
    data = result.read_bytes()
    print('Diagnostic SHA256', hashlib.sha256(data).hexdigest())
    if data != stock:
        raise SystemExit('Diagnostic differs from the stock pretranslated geometry trace')
    print('First-refit diagnostic matched all 30592 translated geometry components bitwise.')


if __name__ == '__main__':
    main()
