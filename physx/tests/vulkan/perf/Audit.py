# SPDX-License-Identifier: Apache-2.0
"""Verify the frozen workspace, disassemble all compiled shaders and compare test results to M210."""
import argparse
from collections import Counter
import csv
import difflib
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import Validate as v

FROZEN='f776ebeb0183a3f36ca3ec36cd8d4d9a29a772b3'
TAG='physx-5.9.1-vulkan-baseline-m210'


def tsv(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream,delimiter='\t'))


def inspect_workspace(w):
    base=w/'out/m210'
    def git(folder,*args):
        return subprocess.check_output(['git','-C',w/folder,*args],text=True).strip()
    if (git('engine','rev-parse',TAG+'^{}')!=FROZEN or
            git('upstream/PhysX','rev-parse','HEAD')!=v.BASE or git('upstream/PhysX','status','--porcelain')):
        raise ValueError('unexpected checkout')
    records={}
    for checks in ('SHA256SUMS.txt','reports.sha256'):
        for l in (base/checks).read_text('utf-8-sig').splitlines():
            digest,name=l.split(None,1)
            if v.digest(base/name)!=digest:
                raise ValueError('archive mismatch '+name)
            records[name]=digest
    files=[r for r in tsv(w/'handoff/sources.tsv') if r['tree']=='upstream']
    source=w/'upstream/PhysX/physx/source'
    found={p.relative_to(w).as_posix() for d in source.iterdir() if ('gpu' in d.name or 'cuda' in d.name)
           for p in d.rglob('*') if p.is_file()}
    if found!={r['file'] for r in files}:
        raise ValueError('CUDA inventory mismatch')
    for r in files:
        if v.digest(w/r['file'])!=r['sha256']:
            raise ValueError(r['file'])
    refs=tsv(base/'refs/sources.tsv')
    if set(v.REFERENCES)!={r['reference'] for r in refs}:
        raise ValueError('unexpected reference inventory')
    for r in refs:
        p=base/'refs'/r['reference']
        if v.digest(p)!=r['sha256'] or p.stat().st_size!=int(r['bytes']):
            raise ValueError(str(p))
    return dict(baseline=FROZEN,official=v.BASE,verified=records,
                cuda_directories=Counter(r['file'].split('/')[4] for r in files),
                entry_hints=len(tsv(w/'handoff/cuda-entries.tsv')),references=len(refs),
                bytes=sum(int(r['bytes']) for r in refs))


def shaders(w,b):
    vk=b/'vulkan'
    base=w/'out/m210/run/vk/vulkan'
    names={p.name for p in vk.glob('*.spv')}
    baseline={p.name for p in base.glob('*.spv')}
    # Keep all frozen modules and explicitly list each additional program.
    # Reject missing and unexpected outputs, including stale build products.
    expected=baseline|{'SceneMotion.spv','SDFTeamTriangles.spv','ParticleSolveVector.spv',
                       'ParticleNeighborsTile.spv','ParticleDensityLocal.spv',
                       'ParticleProjectionLocal.spv','SurfaceShellLocal.spv'}
    if not baseline or names!=expected:
        raise ValueError(f'shader inventory changed: missing={sorted(expected-names)}, '
                         f'unexpected={sorted(names-expected)}')
    rows={}
    for name in sorted(names):
        path=vk/name
        subprocess.run(['spirv-val','--target-env','vulkan1.2',path],check=True)
        code=subprocess.check_output(['spirv-dis',path],encoding='utf8')
        sha=v.digest(path)
        rows[name]=dict(sha256=sha,changed=name not in baseline or sha!=v.digest(base/name),
            capabilities=re.findall(r'OpCapability (\w+)',code),
            version=re.search(r'; Version: (\S+)',code)[1],
            local=re.findall(r'LocalSize (\d+ \d+ \d+)',code),
            operations={s:code.count(s) for s in ('OpControlBarrier','OpMemoryBarrier','OpAtomic',
            'OpGroupNonUniform','OpTypeFloat 16','OpTypeInt 64','OpLoopMerge','OpBranchConditional','NoContraction')})
    return rows


def regression(w,b):
    baseline=w/'out/m210/run'
    previous=json.loads((baseline/'stock-summary.json').read_text('utf8'))
    run=b.parent.parent
    log=(run/'run.log').read_text('utf8',errors='replace')
    clients=re.findall(r'CUDA comparison failed for (\w+)\.',log)
    # Rebuild.ps1 names this file run.exit.txt. Never infer success from
    # a missing status or accept an ambiguous combination of build records.
    status, = [path for path in (run/'exit.txt',run/'run.exit.txt') if path.is_file()]
    exitcode=int(status.read_text(encoding='utf-8-sig'))
    changes={}
    issues=[]
    devices=set()
    logs={}
    warnings=Counter()
    counts={}
    for label in v.REQUIRED_OUTPUT:
        path=b/(label+'.log')
        if not path.is_file():
            issues.append([label,'absent'])
            continue
        original=(baseline/'vk'/path.name).read_text('utf8',errors='replace')
        current=path.read_text('utf8',errors='replace')
        markers=v.missing_output(label,current)
        validation=len(re.findall('VUID-|SYNC-HAZARD|Validation Error',current,re.I))
        if validation or markers:
            issues.append([label,validation,markers])
        gpu=re.findall('^Regression GPU .+$',current,re.M)
        if label!='compare' and len(gpu)!=1:
            issues.append([label,'GPU identification',gpu])
        devices.update(gpu)
        warnings.update(re.findall('^Validation Warning: (.+)$',current,re.M))
        info=logs[label]=dict(sha256=v.digest(path),size=path.stat().st_size,validation=validation)
        if label in ('compare','particles','tgs') and not markers:
            info['stock']=v.stock_results(label,current)
            if info['stock']!=previous['logs'][label]['stock']:
                issues.append([label,'strict counts changed'])
        if label=='particles':
            counts=v.volume_results(current)
        # Keep original logs intact. Remove only device/settings banners from the diagnostic diff.
        def lines(text):
            return [s for s in text.splitlines() if s.strip() and not s.startswith((
                'Regression GPU ','Validation Warning: [ VALIDATION-SETTINGS ]',
                'vkCreateInstance(): Application is using deprecated "enables"',
                'Deprecated settings and new settings cannot be mixed,','  Deprecated: VK_VALIDATION_FEATURE_ENABLE_'))]
        delta=list(difflib.unified_diff(lines(original),lines(current),n=0,lineterm=''))
        if delta:
            changes[label]=delta
    if len(devices)!=1 or len(logs)!=len(previous['logs']):
        issues.append('incomplete or different devices')
    if exitcode!=1 or 'CUDA trajectory mismatch in' not in log:
        issues.append('unexpected final status')
    if Counter(clients)!=Counter(previous['client_mismatches']):
        issues.append('client set changed')
    return dict(exit=exitcode,client_mismatches=clients,devices=sorted(devices),validation_warnings=warnings,
                logs=logs,fem=counts,log_changes=changes,issues=issues)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['inventory','spirv','regression'])
    parser.add_argument('--workspace',type=Path,default=Path.cwd())
    parser.add_argument('--build',type=Path,default=Path('out/m215b/run/vk'))
    args=parser.parse_args()
    w=args.workspace.resolve()
    if args.action=='inventory':
        result=inspect_workspace(w)
    elif args.action=='spirv':
        result=shaders(w,args.build)
    else:
        result=regression(w,args.build)
    print(json.dumps(result,indent=2))
    return int(bool(result.get('issues')))


if __name__=='__main__':
    raise SystemExit(main())
