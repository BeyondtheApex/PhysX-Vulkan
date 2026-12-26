# SPDX-License-Identifier: Apache-2.0
"""Compare original regression transcripts without a GPU, a CUDA runtime or network access."""
import argparse
from pathlib import Path
import hashlib
import json
import re
import sys

HERE=Path(__file__).resolve().parent
GPU='Regression GPU '
SOURCE=re.compile(r'(^|[ \t])(?:[A-Za-z]:[\\/]|\\\\)[^:\r\n]*?[\\/]physx[\\/]source[\\/]',re.I)
CLOCK=re.compile(r'^Vulkan case \d+ .+? (\d+(?:\.\d+)?) ms$')
ART=re.compile(r'^Articulation (?:device local|timeline (?:PGS|TGS)): \d+ trees, \d+ links, \d+ axes, \d+ repeats, mean \d+(?:\.\d+)? us$')
DENSE=re.compile(r'^(Dense particle contacts: \d+ rows, median )(\d+(?:\.\d+)?)( us per GPU solve, range )(\d+(?:\.\d+)?)\.\.(\d+(?:\.\d+)?) us$')

def without_clock(s):
    if CLOCK.fullmatch(s):return s.rsplit(' ',2)[0]+' <time> ms'
    if ART.fullmatch(s):return s.rsplit(' ',2)[0]+' <time> us'
    return DENSE.sub(r'\1<time>\3<time>..<time> us',s)

def normalize(lines):
    return [SOURCE.sub(lambda m:m[1]+'physx\\source\\',l) for l in lines if not l.startswith(GPU)]

def compare(a,b):
    first=None
    substantive=None
    clock=0
    for i in range(max(len(a),len(b))):
        x=a[i] if i<len(a) else None
        y=b[i] if i<len(b) else None
        if x==y:continue
        detail=dict(line=i+1,preview=x,actual=y)
        if first is None:first=detail
        if x is not None and y is not None and without_clock(x)==without_clock(y):
            clock+=1
        elif substantive is None:substantive=detail
    return dict(first=first,first_non_timing=substantive,timing_differences=clock)

def resolve(root,labels):
    def contains_logs(folder):
        return folder.is_dir() and any((folder/(k+'.log')).is_file() for k in labels)
    choices=[]
    for path in (root,root/'run/vk',root/'runtime/validation',root/'local'):
        if contains_logs(path):choices.append(path)
        if path.is_dir():
            choices.extend(p for p in path.glob('results-*') if contains_logs(p))
    choices=list(dict.fromkeys(choices))
    if len(choices)!=1:raise ValueError('give one exact regression log directory or one unambiguous run root')
    return choices[0]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--logs',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    if a.out.exists():p.error('use a new output file')
    ref=json.loads((HERE.parent/'data/RTX3070.logs.json').read_bytes())
    preview=json.loads((HERE/'RTX3070.json').read_bytes())
    if (ref['source']!=preview['candidate'] or ref['base']!=preview['base'] or
        set(ref['logs'])!=set(preview['steps']) or len(ref['logs'])!=179):
        raise ValueError('reference revisions or coverage do not match')
    folder=resolve(a.logs.resolve(),ref['logs'])
    info=dict(source=ref['source'],preview_device=ref['device'],preview_strict_exit=ref['raw_exit'],
              logs=str(folder),missing=[],invalid=[],changed=[],timing_only=[],steps={})
    devices=set()
    for name,row in ref['logs'].items():
        if not re.fullmatch(r'\w+',name):raise ValueError('unexpected log name')
        path=folder/(name+'.log')
        if not path.is_file():
            info['missing'].append(name)
            continue
        raw=path.read_bytes()
        lines=raw.decode('utf-8-sig',errors='replace').splitlines()
        found=[s[len(GPU):] for s in lines if s.startswith(GPU)]
        if len(found)!=int(name!='compare') or not lines or any('\ufffd' in s for s in lines):
            info['invalid'].append(name)
        if any(not re.fullmatch(r'vendor=[0-9a-f]{4,8} device=[0-9a-f]{4,8} driver=[0-9a-f]{8} '
                                r'api=[0-9a-f]{8} uuid=[0-9a-f]{32} name=.+',s) for s in found):
            if name not in info['invalid']:info['invalid'].append(name)
        devices.update(found)
        record=compare(normalize(row['lines']),normalize(lines))
        record.update(sha256=hashlib.sha256(raw).hexdigest(),original_sha256=row['original_sha256'])
        info['steps'][name]=record
        if record['first_non_timing']:info['changed'].append(name)
        elif record['first']:info['timing_only'].append(name)
    info['devices']=sorted(devices)
    info['complete']=not info['missing'] and not info['invalid'] and len(devices)==1
    code=2 if not info['complete'] else int(bool(info['changed']))
    info['comparison_exit']=code
    with a.out.open('x',encoding='utf8') as out:json.dump(info,out,ensure_ascii=False,indent=2)
    print('Logs',len(info['steps']),'devices',len(devices),'missing',len(info['missing']),
          'invalid',len(info['invalid']),'changed',len(info['changed']),'timing only',len(info['timing_only']))
    print('Transcript comparison only. Preserve the original regression status and all logs.')
    return code

if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,KeyError,ValueError) as e:
        print(e,file=sys.stderr)
        sys.exit(2)
