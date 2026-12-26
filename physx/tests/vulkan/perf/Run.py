# SPDX-License-Identifier: Apache-2.0
"""Serial PhysX measurements, with separate uninstrumented, diagnostic and checked trials."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics as stats
import subprocess as sp
import time
import zipfile

HERE = Path(__file__).resolve().parent
CLIENTS = {name: client+'Bench.exe' for client, names in {
    'Rigid': 'broad stack trees mesh terrain sdf dual ccd',
    'Fem': 'solid cloth self field edges', 'Direct': 'direct directcached',
    'Fluid': 'fluid granular', 'Post': 'smooth fine', 'Mixed': 'mixed',
    'Animation': 'animation animstack'
}.items() for name in names.split()}
ANIMATION_VK = {CLIENTS['animation'], 'Animation.spv'}
SUITES = {
    'quick': 'stack:1000 broad:10000:tgs fluid:10000 cloth:10000 solid:1 trees:8 direct:64',
    'scale': 'stack:1000 stack:10000 stack:50000 broad:1000 broad:10000 broad:50000 '
             'fluid:10000 fluid:100000 fluid:500000 granular:100000 '
             'cloth:10000 cloth:50176 cloth:100489 self:1024 self:10000 self:50176 self:101124 '
             'solid:1 solid:4 solid:8 trees:8 trees:64 trees:256 direct:64 direct:1000 direct:10000',
    'geometry': 'mesh:64 terrain:64 sdf:8 dual:8 ccd:64 mesh:256:tgs terrain:256:tgs sdf:32:tgs dual:32:tgs ccd:256:tgs',
    'field': 'field:22 field:38 field:45:tgs field:31:tgs',
    'post': 'smooth:10000 fine:1024 fine:10000 fine:30000',
    'render': 'animation:1000 animation:10000 animation:10000:tgs',
    'render-stack': 'animstack:1000 animstack:10000 animstack:10000:tgs',
    'animation': 'stack:1000:tgs trees:64:tgs fluid:100000:tgs self:10000:tgs solid:4:tgs mixed:1024 mixed:1024:tgs'
}


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda: f.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


def save(path, data):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
    # A Windows reader can temporarily deny delete sharing. Retry only the
    # atomic checkpoint publication, never the measurement. Leave .partial
    # and propagate the original OS error on persistent failure.
    for attempt in range(7):
        try:
            temp.replace(path)
            return
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in (5, 32) or attempt == 6:
                raise
            time.sleep(0.025 * 2 ** attempt)


def parse(raw, frames, cuda, mode):
    text = raw.decode('utf8', 'replace')
    def line(prefix):
        rows = [s[len(prefix):] for s in text.splitlines() if s.startswith(prefix)]
        if len(rows) != 1:
            raise ValueError('missing or duplicate '+prefix)
        return rows[0]
    gpu = line('CUDA ' if cuda else 'Regression GPU ')
    if not cuda and not re.search(r'uuid=[a-f0-9]{32} name=.', gpu):
        raise ValueError('missing device identity')
    if re.search('VUID-|SYNC-HAZARD|Validation Error', text, re.I):
        raise ValueError('validation error')
    fields = dict(item.split('=',1) for item in line('METRIC ').split())
    metrics = {k:float(v) for k,v in fields.items()}
    if not {'cpu_us','first_us'} <= metrics.keys():
        raise ValueError('incomplete timing output')
    states = dict(s.split('=',1) for s in line('STATE ').split())
    samples = list(map(float, line('FRAMES ').split()))
    if not states or len(samples) != frames or min(samples) <= 0 or not all(map(math.isfinite,
            samples + list(metrics.values()) + [float(v) for v in states.values()])):
        raise ValueError('invalid state or samples')
    if not cuda and mode != 'time':
        if not {'submissions','timed','gpu_us','wait_us','device_B','mapped_B'} <= metrics.keys():
            raise ValueError('missing diagnostic counters')
        if line('Released ') != 'device_B=0 mapped_B=0':
            raise ValueError('live profiled resources')
        metrics['submits_per_frame'] = metrics['submissions']/frames
        if not metrics['timed'] or metrics['timed'] != metrics['submissions']:
            metrics['gpu_us'] = None
        if not metrics['submissions']:
            metrics['wait_us'] = metrics['submits_per_frame'] = None
    samples.sort()
    mean = stats.fmean(samples)
    metrics.update(mean_us=mean, sd_us=stats.pstdev(samples), fps=1e6/mean,
                   **{'p%d_us'%p:samples[math.ceil(frames*p/100)-1] for p in (50,95,99)})
    return dict(device=gpu, metrics=metrics, state=states)


def monitor():
    if shutil.which('nvidia-smi'):
        try:
            return sp.check_output(['nvidia-smi',
                '--query-gpu=name,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used',
                '--format=csv,noheader'], text=True, timeout=5, stderr=sp.DEVNULL).strip()
        except (OSError, sp.SubprocessError):
            pass
    return None


def summarize(data, history):
    """Do not pool frames across processes or mix diagnostic and timing runs."""
    groups={}
    options=data['settings']
    for r in data['runs']:
        key='/'.join(map(str,(r['scene'],r['count'],r['solver'],options['mode'],
                              options['warmup'],options['frames'])))
        groups.setdefault(key,{}).setdefault(r['backend'],[]).append(r)
    results={}
    for key,runs in groups.items():
        row=results[key]={}
        for backend,rows in runs.items():
            good=[r for r in rows if r['passed']]
            dst=row[backend]=dict(attempted=len(rows),completed=len(good))
            if not good or len(good)!=len(rows):
                continue
            means=[r['metrics']['mean_us'] for r in good]
            dst['range_us']=[min(means),max(means)]
            for metric in good[0]['metrics']:
                values=[r['metrics'][metric] for r in good]
                dst[metric]=stats.median(values) if None not in values else None
            if backend=='candidate' and key in history:
                dst['relative_to_archive']={name:dst['mean_us']/info['mean_us']
                    for name, info in history[key].items() if info.get('mean_us')}
        base=row.get('m210',{})
        test=row.get('candidate',{})
        if base.get('mean_us') and test.get('mean_us'):
            test['relative_to_local_m210']=test['mean_us']/base['mean_us']
            test['range_overlap']=not (test['range_us'][1]<base['range_us'][0] or
                                       base['range_us'][1]<test['range_us'][0])
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--device',type=int)
    parser.add_argument('--backends',nargs='+',default=['candidate'])
    parser.add_argument('--rounds',type=int,default=3)
    parser.add_argument('--mode',choices=['time','diag','check','wall'],default='time')
    parser.add_argument('--suite',choices=SUITES,default='quick')
    parser.add_argument('--cases',nargs='+',help='scene:count[:pgs|tgs]')
    parser.add_argument('--warmup',type=int,default=12)
    parser.add_argument('--frames',type=int,default=120)
    parser.add_argument('--timeout',type=int,default=600)
    parser.add_argument('--monitor',action='store_true')
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve()
    manifest=root/'performance.json'
    if manifest.exists():
        meta=json.loads(manifest.read_text('utf8'))
        for file,digest in meta['sha256'].items():
            if sha(root/file)!=digest:
                raise SystemExit('Damaged '+file)
        for backend in ['candidate','m210']:
            names={p.name for p in (root/backend).iterdir()}
            if names & ANIMATION_VK and not ANIMATION_VK <= names:
                raise SystemExit('Incomplete animation client in '+backend)
            if names != {
                    Path(k).name for k in meta['sha256'] if k.startswith(backend+'/')}:
                raise SystemExit('Unexpected binaries in '+backend)
        if set(args.backends)-{'m210','candidate'}:
            parser.error('offline kit only contains Vulkan binaries')
    elif args.verify_only or root==HERE:
        raise SystemExit('Missing performance.json')
    if args.verify_only:
        print('Performance kit verified')
        return 0
    if min(args.frames,args.rounds,args.timeout)<1 or args.warmup<0 or len(set(args.backends))!=len(args.backends):
        parser.error('invalid run size or duplicate backend')
    if args.device is not None and not 0<=args.device<0xffffffff:
        parser.error('invalid Vulkan device')
    if any(not re.fullmatch('[a-z0-9_-]+',s) for s in args.backends):
        parser.error('invalid backend name')
    if 'cuda' in args.backends and args.mode=='check':
        parser.error('check requires Vulkan')
    cases=args.cases or SUITES[args.suite].split()
    jobs=[]
    for case in cases:
        if ':' not in case:
            parser.error('use scene:count[:solver]')
        scene,n,*solver=case.split(':')
        if (scene not in CLIENTS or not n.isdecimal() or not int(n) or solver not in ([],['tgs'],['pgs'])
                or (args.mode=='wall' and scene not in ('fluid','granular'))
                or (scene in ('animation','animstack') and int(n)>50000)
                or (scene in ('smooth','fine') and solver==['tgs'])
                or (scene=='fine' and 'cuda' in args.backends)):
            parser.error('invalid case '+case)
        if scene in ('animation','animstack'):
            for backend in args.backends:
                shader='Animation.ptx' if backend=='cuda' else 'Animation.spv'
                if not all((root/backend/file).is_file() for file in (CLIENTS[scene],shader)):
                    parser.error(f'{scene} requires {CLIENTS[scene]} and {shader} in {backend}')
        jobs.append((scene,n,solver[0] if solver else 'pgs'))
    if len(set(jobs))!=len(jobs):
        parser.error('duplicate case')
    out=(args.out or Path(datetime.datetime.now().strftime('bench-%Y%m%d-%H%M%S-%f'))).resolve()
    out.mkdir(parents=True,exist_ok=False)
    data=dict(platform=platform.platform(), start=datetime.datetime.now().astimezone().isoformat(),
              settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              sha256={str(p.relative_to(root)):sha(p) for b in args.backends for p in (root/b).iterdir()
                      if p.suffix.lower() in ('.exe','.dll') or p.name in ('Animation.spv','Animation.ptx')}, runs=[])
    if manifest.exists():
        data.update(candidate=meta['candidate'],package=sha(manifest))
    env={k:v for k,v in os.environ.items() if not k.upper().startswith('CUDA')}
    if manifest.exists():
        win=Path(os.environ['SystemRoot'])
        env['PATH']=os.pathsep.join(map(str,[win/'System32',win]))
    if args.mode=='check':
        env['VK_LAYER_VALIDATE_SYNC']='1'
    elif env.get('VK_INSTANCE_LAYERS'):
        parser.error('disable forced layers before sampling')
    devices={}
    for scene,n,solver in jobs:
        for rnd in range(args.rounds):
            for b in (args.backends if rnd%2==0 else args.backends[::-1]):
                name=f'{scene}-{n}-{solver}-{rnd}-{b}'
                log=out/(name+'.log')
                client='TraceFluid.exe' if args.mode=='wall' else CLIENTS[scene]
                cmd=[str(root/b/client),scene,n,str(args.warmup),str(args.frames),solver,
                     'diag' if args.mode=='wall' else args.mode]
                if args.device is not None and b!='cuda':
                    cmd+=['--device',str(args.device)]
                row=dict(backend=b,scene=scene,count=int(n),solver=solver,round=rnd,
                         log=log.name,cmd=cmd,passed=False)
                if args.monitor:
                    row['before']=monitor()
                start=time.monotonic()
                try:
                    proc=sp.run(cmd,cwd=root/b,stdout=sp.PIPE,stderr=sp.STDOUT,env=env,timeout=args.timeout)
                    raw=proc.stdout
                    row['exit']=proc.returncode
                except (OSError,sp.TimeoutExpired) as e:
                    raw=(getattr(e,'stdout',None) or b'')+str(e).encode()
                    row.update(exit=-1,error=str(e))
                row['process_s']=time.monotonic()-start
                log.write_bytes(raw)
                row['sha256']=sha(log)
                if args.monitor:
                    row['after']=monitor()
                try:
                    row.update(parse(raw,args.frames,b=='cuda',args.mode))
                    if scene in ('animation','animstack'):
                        count=args.warmup+args.frames
                        state=row['state']
                        if (int(state.get('checked_requests',-1))!=count or
                                int(state.get('checked_matrices',-1))!=count*int(n)):
                            raise ValueError('incomplete animation validation')
                        if scene=='animstack' and (
                                int(state.get('steps',-1))!=count+1 or float(state.get('lowestY',0))<=0 or
                                float(state.get('max_orth_error',1))>0.0002 or
                                float(state.get('max_det_error',1))>0.0002 or
                                float(state.get('min_support_m',0))<0.001):
                            raise ValueError('invalid stack motion or contact evidence')
                    if args.mode=='wall':
                        walls=[s.split() for s in raw.splitlines() if s.startswith(b'WALL ')]
                        if len(walls)!=args.frames+args.warmup or any(
                                len(w)!=5 or int(w[1])!=j or not math.isfinite(float(w[4]))
                                for j,w in enumerate(walls)):
                            raise ValueError('incomplete wall trace')
                        row['wall']=dict(first=next((j for j,w in enumerate(walls) if int(w[2])),None),
                                         affected_frames=sum(int(w[2])>0 for w in walls),
                                         outer=sum(int(w[3]) for w in walls),
                                         peak=max(float(w[4]) for w in walls))
                        if row['wall']['outer'] or row['wall']['affected_frames']:
                            raise ValueError('particle center outside inner wall during trace')
                    if row['device']!=devices.setdefault(b=='cuda',row['device']):
                        raise ValueError('device changed')
                    row['passed']=row['exit']==0
                except ValueError as e:
                    row.setdefault('error',str(e))
                data['runs'].append(row)
                save(out/'result.json',data)
                print(name,round(row['metrics']['mean_us'],2) if row['passed'] else 'FAILED',flush=True)
    data['passed']=all(r['passed'] for r in data['runs'])
    save(out/'result.json',data)
    history=json.loads((root/'history.json').read_text('utf8')) if manifest.exists() else {}
    save(out/'summary.json',summarize(data,history))
    with zipfile.ZipFile(str(out)+'.zip','x',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            z.write(p,p.name)
    return 0 if data['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
