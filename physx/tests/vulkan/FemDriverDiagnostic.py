# SPDX-License-Identifier: Apache-2.0
"""Read back per-body sleep transitions in a private host DLL of the CUDA build."""
from pathlib import Path
import argparse
import re
import shutil
import subprocess
from SurfaceSdfDiagnostic import split
from VolumeTerrainOrder import copy_runtime, unit


def build_control(build, folder):
    folder.mkdir(parents=True, exist_ok=False)
    name = 'ScScene.cpp'
    cmd = unit(build, name)
    path = Path(cmd['file'])
    text = path.read_text(encoding='utf8')
    old = 'rigidLL->clearAllFrameFlags();'
    steps = {
        old: 'const PxU16 solverFlags = rigidLL->mInternalFlags;\n\t\t\t\t'+old,
        'if(mActivatedBodies[nodeIndex])': 'if(solverFlags & PxsRigidBody::eACTIVATE_THIS_FRAME)',
        'else if(mDeactivatedBodies[nodeIndex])': 'else if(solverFlags & PxsRigidBody::eDEACTIVATE_THIS_FRAME)',
    }
    for before, after in steps.items():
        if text.count(before)!=1:
            raise ValueError('Unexpected simulation callback: '+before)
        text = text.replace(before, after)
    (folder/name).write_text(text,encoding='utf8')
    flags = split(cmd['command'])
    flags = flags[:next(i for i,x in enumerate(flags) if x.startswith('/Fo'))]
    obj = folder/'probe.obj'
    subprocess.run([*flags,'/c','/I'+str(path.parent),'/Fo'+str(obj),name],cwd=folder,check=True)
    binary, = build.glob('lib/bin/*/release/PhysX_64.dll')
    copy_runtime(binary.parent,folder)
    shutil.copy2(binary.parent/'PhysXGpu.dll',folder)
    graph=(build/'build.ninja').read_text(encoding='utf8')
    key=': CXX_SHARED_LIBRARY_LINKER__PhysX_release '
    block,=(b for b in graph.split('\n\n') if key in b)
    deps=block.split(key)[1].splitlines()[0].split(' |')[0].split()
    libs=re.search(r'(?m)^  LINK_LIBRARIES = (.+)', block).group(1)
    if 'ScScene.cpp.obj' in block or 'SimulationController_static_64.lib' not in libs:
        raise ValueError('Expected stock simulation controller archive')
    # Supply the private unit before the static archive. No upstream .lib,
    # CUDA object, reference or executable is modified.
    rsp=folder/'objects.rsp'
    rsp.write_text(''.join(f'"{p}"\n' for p in [obj,*deps])+libs+'\n', encoding='mbcs')
    subprocess.run(['link','/nologo','/DLL','/incremental:no','/OPT:REF',
                    '/OUT:'+str(folder/binary.name),'/IMPLIB:'+str(folder/'probe.lib'),
                    '@'+str(rsp)],cwd=build,check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--client', type=Path, help='TEST_FEM_DRIVER_SLEEP reference executable')
    args=parser.parse_args()
    build_control(args.build.resolve(strict=True),args.output.resolve())
    # A new directory prevents the probe from overwriting the official stream.
    if args.client:
        client=args.client.resolve(strict=True)
        folder=args.output.resolve()
        local=folder/client.name
        shutil.copy2(client,local)
        capture=folder/'diagnostic.ref'
        subprocess.run([str(local), str(capture)],cwd=folder,check=True)
        if capture.stat().st_size!=129024:
            raise ValueError('Expected the dynamic driver sleep client')
