# SPDX-License-Identifier: Apache-2.0
"""Serial campaign and offline handoff. No dependencies outside the Python standard library."""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess as sp
import sys
import zipfile

HERE=Path(__file__).resolve().parent
# Each tuple fixes warmup, frame count and repetitions for historical comparison.
# Avoid counting lazy initialization of the first mixed contacts as steady-state time.
PLAN = [
    ('quick',12,96,3,'time','stack:1000 broad:10000:tgs trees:8 direct:64 cloth:10000 solid:1 fluid:10000'),
    ('core',12,96,3,'time','stack:10000 broad:1000 broad:10000 broad:50000 stack:1000:tgs trees:64 trees:256 direct:1000 direct:10000 smooth:10000'),
    ('large',6,32,3,'time','stack:50000 cloth:50176 cloth:100489 self:1024 self:10000 self:50176 self:101124 solid:4 solid:8'),
    ('particles',12,96,3,'time','fluid:100000 fluid:500000 granular:100000 fluid:100000:tgs'),
    ('post',6,32,4,'time','fine:1024 fine:10000 fine:30000'),
    ('geometry',12,48,3,'time','mesh:64 terrain:64 sdf:8 dual:8 ccd:64 mesh:256:tgs terrain:256:tgs sdf:32:tgs dual:32:tgs ccd:256:tgs'),
    ('mixed',36,40,3,'time','mixed:1024 mixed:1024:tgs'),
    ('diagnostic',10,24,1,'diag','stack:1000 stack:10000 broad:10000 trees:64 direct:1000 fluid:100000 granular:100000 cloth:10000 self:10000 solid:4 terrain:64 mesh:64 ccd:64 sdf:8 dual:8'),
    ('check',3,16,1,'check','stack:1000 stack:1000:tgs broad:10000 trees:64 direct:1000 fluid:10000 granular:10000 mesh:64 terrain:64 sdf:8 dual:8 ccd:64 self:1024 cloth:100489 solid:4 mixed:1024 fine:30000'),
    ('edges',0,3,1,'check','edges:131072'),
    ('endurance',12,1000,1,'diag','stack:1000 direct:1000 cloth:10000 fluid:10000'),
    ('field',0,1000,1,'diag','field:22 field:38 field:45:tgs field:31:tgs')
]

# Optional clients use the same public API across all comparison builds.
RENDER = [
    ('render',48,128,3,'time','animation:1000 animation:10000 animation:50000 animstack:1000 animstack:10000 animstack:10000:tgs'),
    ('render-large',12,48,3,'time','animstack:50000 stack:10000:tgs stack:50000:tgs direct:50000 directcached:10000 directcached:50000'),
    ('render-check',4,16,1,'check','animation:10000 animstack:1000 animstack:1000:tgs'),
    ('render-diag',12,32,1,'diag','animation:50000 animstack:10000 stack:50000 direct:50000'),
]


def read(p):
    return json.loads(p.read_text('utf8'))


def write(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def run(out,label,cmd):
    with (out/(label+'.log')).open('xb') as f:
        status=sp.run([sys.executable,'-IB',*cmd],stdout=f,stderr=sp.STDOUT).returncode
    print(label,status,flush=True)
    return status


def compare_validation(out,root,device):
    # The stock validator is authoritative for strict pass/fail. A known
    # deviation is kept as a failure, even if the frozen kit also reports it.
    if digest(root/'manifest.json')!=read(HERE/'performance.json')['validation_manifest']:
        raise ValueError('Validation archive does not match this SDK')
    if run(out,'verify-validation',[root/'Validate.py','--verify-only']):
        raise ValueError('Invalid validation kit')
    prior=set(root.glob('results-*'))
    code=run(out,'validation',[root/'Validate.py',*device])
    new=set(root.glob('results-*'))-prior
    if len(new)!=1:
        raise ValueError('No unique validation result')
    result,=new
    meta=read(result/'result.json')
    old=read(HERE/'strict-history.json')
    failed={k for k,v in meta['steps'].items() if not v['passed']}
    diff={'strict_exit':code,'same_device':meta['same_device'],'result_path':str(result),
          'new_failed':sorted(failed-set(old['failed'])),'no_longer_failed':sorted(set(old['failed'])-failed),
          'step_delta':sorted(set(old['steps'])^set(meta['steps'])),
          'changed_counts':meta.get('stock_differences')!=old['counts'],
          'field_and_mesh':meta.get('volume_terrain'),
          'incomplete_or_validation':[k for k,v in meta['steps'].items()
                              if v['validation_markers'] or v['missing_output'] or
                              v['exit'] not in ((0,7) if k=='particles' else (0,2))]}
    write(out/'strict-delta.json',diff)
    return code,result,meta


def access(root,out,device,local,devices):
    # This pre-existing SDK microbenchmark records 101 calls per operation.
    # Keep it separate: its trace has two quantiles but no per-call samples.
    backends=['cuda','m210','candidate'] if local else ['m210','candidate']
    failed=False
    records=[]
    for trial in range(3):
        for backend in (backends if trial%2==0 else backends[::-1]):
            exe=root/backend/'bp.exe'
            name=f'access-{trial}-{backend}'
            path=out/(name+'.tsv')
            log=out/(name+'.log')
            row=dict(backend=backend,trial=trial,exe=digest(exe))
            try:
                cmd=[exe,path.name,'--bench-articulation',*([] if backend=='cuda' else device)]
                p=sp.run(cmd,cwd=out,timeout=300,stdout=sp.PIPE,stderr=sp.STDOUT)
                log.write_bytes(p.stdout)
                row['exit']=p.returncode
                gpu=re.findall(r'^Regression GPU .+$',p.stdout.decode('utf8','replace'),re.M)
                devices.update(x.strip() for x in gpu)
                if p.returncode or (backend!='cuda' and len(gpu)!=1):
                    raise ValueError('access client failure')
                rows=[tuple(map(float,line.split())) for line in path.read_text().splitlines()]
                if (len(rows)!=15 or {(n,op) for n,op,_,_ in rows}!={(n,op) for n in (1,64,1024) for op in range(5)}
                        or any(not (0<a<=b and math.isfinite(b)) for _,_,a,b in rows)):
                    raise ValueError('access trace incomplete')
                row['samples']=rows
            except (OSError,ValueError,sp.TimeoutExpired) as e:
                failed=True
                row['error']=str(e)
            records.append(row)
            write(out/'access.json',records)
            print(name,row.get('error','OK'),flush=True)
    return int(failed)


def transactions(root,out,device,devices):
    exe=root/'candidate/DirectErrors.exe'
    env={k:v for k,v in os.environ.items() if not k.upper().startswith('CUDA')}
    env['VK_LAYER_VALIDATE_SYNC']='1'
    if (root/'performance.json').is_file():
        # os.environ normalizes Windows variable names. The filtered dict
        # above is case-sensitive and typically contains SYSTEMROOT.
        win=Path(os.environ['SystemRoot'])
        env['PATH']=os.pathsep.join(map(str,[win/'System32',win]))
    results={}
    for solver in ('pgs','tgs'):
        path=out/f'transactions-{solver}.log'
        record=results[solver]=dict(passed=False,exe=digest(exe))
        with path.open('xb') as f:
            try:
                record['exit']=sp.run([exe,solver,'check',*device],env=env,cwd=exe.parent,
                                      stdout=f,stderr=sp.STDOUT,timeout=180).returncode
            except (sp.TimeoutExpired,OSError) as exc:
                record['error']=str(exc)
        log=path.read_text('utf8',errors='replace')
        gpu=re.findall('^Regression GPU .+$',log,re.M)
        devices.update(gpu)
        record.update(sha256=digest(path),passed=record.get('exit')==0 and len(gpu)==1 and
                      'Direct transaction validation passed' in log and
                      log.count('async_match=1 invalid_intact=1')==3 and
                      not re.search('VUID-|SYNC-HAZARD|Validation Error',log,re.I))
    write(out/'transactions.json',results)
    return int(not all(r['passed'] for r in results.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',type=int)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--validation',type=Path,help='Directory containing the unpacked Validate.py')
    parser.add_argument('--local',type=Path,help='Source workspace only: directory with CUDA and both Vulkan builds')
    parser.add_argument('--groups',nargs='+',choices=[p[0] for p in PLAN+RENDER]+['access','wall','transactions'])
    parser.add_argument('--with-m216',action='store_true',help='also time the local m216/ reference')
    parser.add_argument('--monitor',action='store_true')
    args=parser.parse_args()
    if args.with_m216 and not args.local:
        parser.error('--with-m216 requires --local')
    if args.device is not None and not 0<=args.device<0xffffffff:
        parser.error('invalid device')
    if args.local and args.validation:
        parser.error('use --validation from the offline kit')
    if args.local and args.groups and 'wall' in args.groups:
        parser.error('use Run.py with isolated TraceFluid binaries when reproducing wall locally')
    root=args.local.resolve() if args.local else HERE
    if args.local and (HERE/'performance.json').exists():
        parser.error('local mode unavailable in the kit')
    out=(args.out or Path(datetime.datetime.now().strftime('campaign-%Y%m%d-%H%M%S-%f'))).resolve()
    out.mkdir(parents=True,exist_ok=False)
    device=[] if args.device is None else ['--device',str(args.device)]
    summary={}
    history={}
    devices=set()
    result=None
    if not args.local and run(out,'verify-performance',[HERE/'Run.py','--verify-only']):
        raise SystemExit('Invalid performance kit')
    if args.validation:
        code,result,meta=compare_validation(out,args.validation.resolve(),device)
        summary['validation']=code
        devices.update(d.strip() for step in meta['steps'].values() for d in step['devices'])
    if not args.local:
        # Keep the historical data with the result even when the reviewer
        # does not have access to the machine that ran the tests.
        for name in ('performance.json','history.json','strict-history.json','measurement-sources.json','access-history.json'):
            (out/('archive-'+name)).write_bytes((root/name).read_bytes())
    render=(root/'candidate/AnimationBench.exe').is_file()
    if not render and args.groups and set(args.groups).intersection(p[0] for p in RENDER):
        parser.error('render groups require clients built with -Animation')
    for name,warm,frames,rounds,mode,cases in PLAN+(RENDER if render else []):
        if args.groups and name not in args.groups:
            continue
        backends=['candidate'] if mode=='check' else ['m210','candidate']
        if args.with_m216 and mode=='time':
            backends.insert(1,'m216')
        if args.local and mode!='check' and name!='post':
            backends.insert(0,'cuda')
        folder=out/name
        print(datetime.datetime.now().isoformat(),name,backends,flush=True)
        cmd=[HERE/'Run.py','--root',root,'--out',folder,'--cases',*cases.split(),
             '--rounds',str(rounds),'--warmup',str(warm),'--frames',str(frames),'--mode',mode,
             '--backends',*backends,*device]
        if args.monitor:
            cmd.append('--monitor')
        summary[name]=run(out,name,cmd)
        if (folder/'summary.json').is_file():
            history.update(read(folder/'summary.json'))
            devices.update('Regression GPU '+r['device'] for r in read(folder/'result.json')['runs']
                           if 'device' in r and r['backend']!='cuda')
        else:
            summary[name]=-1
        write(out/'history.json',history)
        write(out/'status.json',summary)
    if not args.groups or 'access' in args.groups:
        summary['access']=access(root,out,device,args.local,devices)
    if (not args.groups and (root/'candidate/DirectErrors.exe').is_file()) or (args.groups and 'transactions' in args.groups):
        summary['transactions']=transactions(root,out,device,devices)
    if not args.local and (not args.groups or 'wall' in args.groups):
        folder=out/'wall'
        summary['wall']=run(out,'wall',[HERE/'Run.py','--root',root,'--out',folder,
            '--cases','fluid:100000','--mode','wall','--warmup','0','--frames','1000',
            '--rounds','1','--backends','m210','candidate',*device])
        if (folder/'result.json').is_file():
            wall=read(folder/'result.json')
            devices.update('Regression GPU '+r['device'] for r in wall['runs'] if 'device' in r)
            write(out/'wall-comparison.json',dict(archive=read(HERE/'wall-history.json'),
                actual={r['backend']:r.get('wall') for r in wall['runs']}))
    if 'field' in summary and (root/'cuda-field').is_dir():
        for mode in (22,38,45,31):
            name=f'field-{mode}-{"tgs" if mode%2 else "pgs"}-0-'
            logs=[root/'cuda-field'/(name+'cuda.log'),out/'field'/(name+'m210.log'),out/'field'/(name+'candidate.log')]
            summary['strict-field-'+str(mode)]=run(out,'strict-field-'+str(mode),
                [HERE/'FemCompare.py',*logs,'--reference',root/'volume-field-v1.ref'])
    summary['same_device']=0 if len(devices)==1 else 1
    write(out/'devices.json',sorted(devices))
    write(out/'status.json',summary)
    if history:
        summary['report']=run(out,'report',[HERE/'Report.py',out])
        if result:
            summary['coverage']=run(out,'coverage',[HERE/'Coverage.py',out,result,out])
        write(out/'status.json',summary)
    with zipfile.ZipFile(str(out)+'.zip','x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in out.rglob('*'):
            if p.is_file() and p.suffix!='.zip':
                z.write(p,'performance/'+p.relative_to(out).as_posix())
        if result:
            for p in result.rglob('*'):
                if p.is_file():
                    z.write(p,'validation/'+p.relative_to(result).as_posix())
    return int(any(summary.values()))


if __name__=='__main__':
    raise SystemExit(main())
