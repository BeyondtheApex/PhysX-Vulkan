# SPDX-License-Identifier: Apache-2.0
"""Diagnostic-only captures. Run on a quiet machine, separately from Campaign.py."""
from pathlib import Path
import argparse
import os
import json
import re
import statistics
import sys
import subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
from Run import CLIENTS,parse,sha,save
from Trace import api_dump,trace_sqlite,process_output

CASES='stack:1000 broad:10000 trees:64 fluid:10000 granular:10000 cloth:10000 self:10000 solid:4 mesh:64 terrain:64 sdf:8 dual:8 ccd:64 mixed:1024 direct:1000 fine:10000'


def batches(raw):
    rows=re.findall(rb'^BATCH (\d+) (\d+) (\d+) (\d+) ([0-9.e+-]+)\r?$',raw,re.M)
    events=[]
    prev=None
    for start,end,count,bits,period in rows:
        a,b,mask=int(start),int(end),(1<<int(bits))-1
        ns=float(period)
        events.append(dict(invocations=int(count),elapsed_us=((b-a)&mask)*ns/1000,
                           gap_us=None if prev is None else ((a-prev)&mask)*ns/1000))
        prev=b
    return events


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,help='candidate, m210, cuda and probe subdirectories')
    parser.add_argument('output',type=Path)
    parser.add_argument('--nsys',type=Path,help='optional Nsight Systems CLI')
    parser.add_argument('--nsys-frames',type=int,help='extend short captures when workload tracing starts late')
    parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--cases',nargs='+',default=CASES.split())
    parser.add_argument('--tools',nargs='+',choices=['nsys','dump','query'],default=['nsys','dump','query'])
    args=parser.parse_args()
    if args.nsys_frames is not None and not 1<=args.nsys_frames<=1000000:
        parser.error('invalid capture length')
    root=args.root.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True)
    result={}
    ok=True
    for spec in args.cases:
        scene,size=spec.split(':')
        for tool in args.tools:
            if tool=='nsys' and not args.nsys:
                continue
            if tool=='query' and scene in ('direct','smooth','fine'):
                continue # no synchronous ComputePass in the measured operation
            for backend in (['probe'] if tool=='query' else ['m210','candidate']):
                label=f'{tool}-{scene}-{size}-{backend}'
                exe=root/backend/CLIENTS[scene]
                log=out/(label+'.log')
                env=os.environ.copy()
                env.pop('VK_INSTANCE_LAYERS',None)
                prefix=[]
                if tool=='nsys':
                    prefix=[str(args.nsys.resolve()),'profile','--sample=none','--cpuctxsw=none',
                            '--trace=vulkan','--vulkan-gpu-workload=batch','--export=sqlite','-o',str(out/label)]
                if tool=='dump':
                    dump=out/(label+'.json')
                    env.update(VK_INSTANCE_LAYERS='VK_LAYER_LUNARG_api_dump',
                               VK_APIDUMP_LOG_FILENAME=str(dump),VK_APIDUMP_OUTPUT_FORMAT='json')
                count=4 if tool=='dump' else (48 if scene=='mixed' else 16)
                if tool=='nsys' and args.nsys_frames:
                    count=args.nsys_frames
                mode='diag' if tool=='query' else 'time'
                cmd=prefix+[str(exe),scene,size,'0',str(count),'pgs',mode,'--device',str(args.device)]
                record=result[label]=dict(cmd=cmd,exe=sha(exe),dll=sha(exe.parent/'PhysX_64.dll'),frames=count)
                try:
                    proc=subprocess.run(cmd,cwd=exe.parent,env=env,stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT,timeout=240)
                    log.write_bytes(proc.stdout)
                    record.update(exit=proc.returncode,sha256=sha(log))
                    if proc.returncode:
                        raise ValueError('capture failed')
                    raw=process_output(out/(label+'.sqlite')) if tool=='nsys' else proc.stdout
                    record.update(parse(raw,count,False,mode))
                    if tool=='dump':
                        record['trace']=api_dump(dump)
                        if record['trace']['unfreed_B']:
                            raise ValueError('live memory at exit')
                    if tool=='nsys':
                        record['trace']=trace_sqlite(out/(label+'.sqlite'))
                    if tool=='query':
                        events=batches(proc.stdout)
                        n=int(record['metrics']['submissions'])
                        if not n or len(events)<n:
                            raise ValueError('incomplete query records')
                        record['batches']=events
                        # The report may be followed by application downloads. Do not
                        # include them in the timed sample's last N submissions.
                        active=batches(proc.stdout.split(b'METRIC ')[0])[-n:]
                        if len(active)!=n:
                            raise ValueError('missing timed submissions')
                        record['invocations_per_frame']=sum(e['invocations'] for e in active)/count
                        record['batch_gap_median_us']=statistics.median(e['gap_us'] for e in active[1:])
                except (OSError,ValueError,KeyError,subprocess.SubprocessError) as e:
                    if isinstance(e,subprocess.TimeoutExpired):
                        log.write_bytes(e.stdout or b'')
                    record['error']=str(e)
                    ok=False
                print(label,record.get('error','OK'),flush=True)
                save(out/'summary.json',result)
    return int(not ok)


if __name__=='__main__':
    raise SystemExit(main())
