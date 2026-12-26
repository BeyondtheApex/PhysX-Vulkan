# SPDX-License-Identifier: Apache-2.0
"""Package the paired Vulkan binaries, historical measurements and test automation."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import zipfile
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from Run import CLIENTS,ANIMATION_VK,sha
from Campaign import PLAN,RENDER
from Audit import FROZEN,TAG
import Validate as val

ENGINE=HERE.parents[3]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--validation',required=True,type=Path)
    parser.add_argument('--build',type=Path,required=True,help='contains perf/, audit.json and results/')
    parser.add_argument('--baseline',type=Path,required=True,help='M210 validation directory')
    args=parser.parse_args()
    def git(*parts):
        return subprocess.check_output(['git','-C',ENGINE,*parts],text=True).strip()
    head=git('rev-parse','HEAD')
    if git('status','--porcelain') or git('rev-parse',TAG+'^{}')!=FROZEN:
        raise SystemExit('Use clean source with M210 tag')
    with zipfile.ZipFile(args.validation) as archive:
        packed=archive.read('manifest.json')
    identity=json.loads(packed)
    if identity['base']!=val.BASE or identity['candidate']!=head:
        raise SystemExit('Unexpected validation revision')
    b=args.build
    audit=json.loads((b/'audit.json').read_text('utf8'))
    if audit['issues'] or set(audit['logs'])!=set(val.REQUIRED_OUTPUT):
        raise SystemExit('Review validation results first')
    files={name:HERE/name for name in ('Run.py','Campaign.py','Report.py','Coverage.py','FemCompare.py','Assess.py','README.zh-CN.md')}
    files.update({'LICENSE.md':ENGINE/'physx/LICENSE.md','LICENSE-repo.md':ENGINE/'LICENSE.md',
                  'volume-field-v1.ref':args.baseline/'ref/volume-field-v1.ref',
                  'history.json':b/'results/history.json','access-history.json':b/'results/access.json'})
    base=json.loads((args.baseline/'manifest.json').read_text('utf8'))
    if base['candidate']!=FROZEN or sha(files['volume-field-v1.ref'])!=identity['sha256']['ref/volume-field-v1.ref']:
        raise SystemExit('Unexpected baseline or original heightfield trace')
    for name in ('candidate','m210'):
        clients=set(CLIENTS.values())-ANIMATION_VK
        if all((b/'perf'/name/file).is_file() for file in ANIMATION_VK):
            clients.update(ANIMATION_VK)
        for binary in sorted(clients|{'bp.exe'}|{p for p in val.PROGRAMS if p.endswith('.dll')}):
            path=b/'perf'/name/binary
            if binary.endswith('.dll') or binary=='bp.exe':
                key='bin/'+binary
                expected=(identity if name=='candidate' else base)['sha256'][key]
                if sha(path)!=expected:
                    raise SystemExit(f'Library mismatch {path}')
            files[name+'/'+binary]=path
    manifests={}
    if (b/'perf/candidate/DirectErrors.exe').is_file():
        exe=b/'perf/candidate/DirectErrors.exe'
        records=json.loads((b/'results/transactions.json').read_text('utf8'))
        for solver in ('pgs','tgs'):
            r=records[solver]
            if not r['passed'] or r['exe']!=sha(exe) or r['sha256']!=sha(b/f'results/transactions-{solver}.log'):
                raise SystemExit('Unverified transaction tests')
        files['candidate/DirectErrors.exe']=exe
        manifests['transactions']=records
    render=all('candidate/'+p in files for p in ANIMATION_VK)
    if render and not all('m210/'+p in files for p in ANIMATION_VK):
        raise SystemExit('Missing paired animation client')
    for group,*_ in PLAN+(RENDER if render else []):
        result=json.loads((b/'results'/group/'result.json').read_text('utf8'))
        if not result['runs'] or 'passed' not in result:
            raise SystemExit('Incomplete '+group)
        for file,digest in result['sha256'].items():
            key=file.replace('\\','/')
            if key in files and sha(files[key])!=digest:
                raise SystemExit('Rebuilt after measurement: '+key)
        for row in result['runs']:
            if sha(b/'results'/group/row['log'])!=row['sha256']:
                raise SystemExit('Changed capture '+row['log'])
            if group=='field' and row['backend']=='cuda' and row['passed']:
                files['cuda-field/'+row['log']]=b/'results'/group/row['log']
        manifests[group]=dict(devices=sorted({r['device'] for r in result['runs'] if 'device' in r}),
                              passed=result['passed'],settings=result['settings'],sha256=result['sha256'])
    if sum(k.startswith('cuda-field/') for k in files)!=4:
        raise SystemExit('Incomplete field comparison set')
    wall=json.loads((b/'wall/result.json').read_text('utf8'))
    for backend in ('candidate','m210'):
        probe=b/'traces'/backend/'FluidBench.exe'
        if sha(probe)!=wall['sha256'][str(Path(backend)/probe.name)]:
            raise SystemExit('Wall trace executable changed')
        for path in probe.parent.glob('*.dll'):
            if sha(path)!=sha(files[backend+'/'+path.name]):
                raise SystemExit('Wall trace uses different runtime')
        files[backend+'/TraceFluid.exe']=probe
    wall_history={}
    for r in wall['runs']:
        path=b/'wall'/r['log']
        if sha(path)!=r['sha256'] or not r['passed']:
            raise SystemExit('Incomplete wall diagnostic')
        points=[s.split() for s in path.read_bytes().splitlines() if s.startswith(b'WALL ')]
        if [int(w[1]) for w in points]!=list(range(1000)):
            raise SystemExit('Incomplete wall trace')
        wall_history[r['backend']]=dict(first=next((j for j,w in enumerate(points) if int(w[2])),None),
            affected_frames=sum(int(w[2])>0 for w in points),outer=sum(int(w[3]) for w in points),
            peak=max(float(w[4]) for w in points),sha256=r['sha256'])
    if set(wall_history)!={'cuda','m210','candidate'}:
        raise SystemExit('Missing a wall trace backend')
    counts={k:v['stock'] for k,v in audit['logs'].items() if 'stock' in v}
    strict=dict(steps=sorted(audit['logs']),counts=counts,
                failed=sorted(set(audit['client_mismatches'])|set(counts)),fem=audit['fem'])
    generated={'wall-history.json':json.dumps(wall_history,indent=2).encode(),
               'strict-history.json':json.dumps(strict,indent=2).encode(),
               'measurement-sources.json':json.dumps(manifests,indent=2).encode()}
    hashes={k:sha(v) for k,v in files.items()}
    hashes.update({k:hashlib.sha256(v).hexdigest() for k,v in generated.items()})
    meta=dict(format=1,candidate=head,base=val.BASE,m210=FROZEN,sha256=hashes,
              validation_manifest=hashlib.sha256(packed).hexdigest())
    with zipfile.ZipFile(args.archive,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
        for name,f in files.items():
            archive.write(f,name)
        for name,data in generated.items():
            archive.writestr(name,data)
        archive.writestr('performance.json',json.dumps(meta,indent=2))
    print(sha(args.archive),args.archive)


if __name__=='__main__':
    main()
