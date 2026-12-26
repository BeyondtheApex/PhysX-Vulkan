# SPDX-License-Identifier: Apache-2.0
"""Paired process-level confidence intervals. Input is one or more uninstrumented Run.py directories."""
from collections import defaultdict
from pathlib import Path
import argparse,json,math,statistics,hashlib

# Conservative upper rounding of two-sided 95% Student t critical values.
T=(None,12.707,4.303,3.183,2.777,2.571,2.447,2.365,2.307,2.263,2.229,2.202,2.179,
   2.161,2.145,2.132,2.120,2.110,2.101,2.094,2.087,2.080,2.074,2.069,2.064,
   2.060,2.056,2.052,2.049,2.046,2.043)

def interval(pairs):
    if not pairs:
        raise ValueError("no samples")
    x=[math.log(b/a) for a,b in pairs]
    mean=statistics.mean(x)
    estimates=dict(ratio=math.exp(mean))
    if len(x)>1:
        # df=30 remains conservative with larger samples.
        span=T[min(len(x)-1,30)]*statistics.stdev(x)/math.sqrt(len(x))
        estimates.update(lo=math.exp(mean-span),hi=math.exp(mean+span))
    return estimates

def analyze(folder,base,test):
    data=json.loads((folder/'result.json').read_text('utf8'))
    cfg=data['settings']
    if cfg['mode']!='time' or not data.get('passed'): raise ValueError(folder)
    if base==test or not {base,test}.issubset(cfg['backends']):
        raise ValueError('select two distinct measured backends')
    cases=defaultdict(dict)
    devices=set()
    for row in data['runs']:
        if row['backend'] not in (base,test):continue
        devices.add(row['device'].partition('name=')[2])
        if not row['passed'] or row['exit'] or hashlib.sha256((folder/row['log']).read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError(row['log'])
        label='/'.join(map(str,[row['scene'],row['count'],row['solver'],cfg['warmup'],cfg['frames']]))
        key=(row['round'],row['backend'])
        if key in cases[label]:raise ValueError(key)
        cases[label][key]=row
    if not cases: raise ValueError('no matching cases')
    if len(devices)!=1 or not all(devices):raise ValueError('GPU names do not match')
    out={}
    for label,rows in cases.items():
        n=cfg['rounds']
        if set(rows)!={(j,k) for j in range(n) for k in (base,test)}:
            raise ValueError('incomplete pairing for '+label)
        out[label]=item=dict(reference=base,candidate=test,rounds=n)
        for name in ('mean_us','p50_us','p95_us','p99_us'):
            pairs=[tuple(rows[j,k]['metrics'][name] for k in (base,test)) for j in range(n)]
            item[name]=dict(interval(pairs),reference=statistics.median(a for a,b in pairs),
                            candidate=statistics.median(b for a,b in pairs),pairs=pairs)
        m=item['mean_us']
        item['decision']='insufficient'
        if n>=6:
            if m['hi']<.95:item['decision']='faster'
            elif m['lo']>=.95 and m['hi']<=1.05:item['decision']='equivalent'
            elif m['hi']<=1.10:item['decision']='within_target'
            elif m['lo']>1.10:item['decision']='slower'
            else:item['decision']='inconclusive'
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directories',nargs='+',type=Path)
    p.add_argument('--base',default='cuda')
    p.add_argument('--test',default='candidate')
    args=p.parse_args()
    print(json.dumps({str(d):analyze(d,args.base,args.test) for d in args.directories},indent=2,allow_nan=False))
