# SPDX-License-Identifier: Apache-2.0
"""Decode the first differing published particle word. No GPU or SDK process is launched."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

TRACE='particle-scene-v4.trace'
EXPECTED=7324400
FROZEN='b4895738ee508c86a399194b1d2030f62324bddfc4da72f876b6641507454c84'
DECODER='c7a3c2e3821441856ed103eaf940a8db7007c9ba98fd708186ffdf0b203a02e0'

def sha(raw):return hashlib.sha256(raw).hexdigest()

class Snapshot:
    """Read once. The validator expects a read-only subset of pathlib.Path."""
    def __init__(self,data):self.data=data
    def read_bytes(self):return self.data
    def is_file(self):return True
    def stat(self):return SimpleNamespace(st_size=len(self.data))
    def __str__(self):return TRACE

def compare(decoder,reference,candidate):
    first=decoder(Snapshot(reference),Snapshot(candidate))
    report=dict(first_particle_difference=first,equal=first is None,
                reference_sha256=sha(reference),trace_sha256=sha(candidate),trace_bytes=len(candidate))
    if first and 'invalid_size' not in first:
        i=next(i for i,(x,y) in enumerate(zip(reference,candidate)) if x!=y)
        offset=i&~3
        report.update(first_byte=i,word_index=offset//4,word_byte_offset=offset)
        for name,data in (('cuda',reference),('vulkan',candidate)):
            if int(first[name],16)!=int.from_bytes(data[offset:offset+4],'little'):
                raise ValueError('decoder raw word mismatch')
    return report

def self_test(decoder,data):
    if not compare(decoder,data,data)['equal']:raise ValueError('identity')
    if 'invalid_size' not in compare(decoder,data,data[:-4])['first_particle_difference']:
        raise ValueError('truncated trace')
    checks=[
        (2,dict(scene='free',solver='PGS',frame=1,particle=0,field='x')),
        (131*36864+16384+16*37+4,dict(scene='dense fluid',solver='TGS',frame=4,particle=37,field='vy')),
        (5898240+8,dict(callback_word=2,solver='PGS',stage='begin',frame=1,field='live')),
        (7009440,dict(diffuse_word=0,solver='PGS',scene='spray',frame=1,field='live'))]
    for i,expected in checks:
        changed=bytearray(data)
        changed[i]^=1
        result=compare(decoder,data,changed)
        first=result['first_particle_difference']
        if result['first_byte']!=i or any(first.get(k)!=v for k,v in expected.items()):
            raise ValueError(str((i,expected,result)))
    return dict(self_test='passed',checks=len(checks)+2,reference_sha256=sha(data))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--reference',type=Path,required=True,help='RunAMD output root, ref folder or frozen trace')
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--trace',type=Path,help='exact file from the failed run')
    group.add_argument('--self-test',action='store_true')
    p.add_argument('--out',type=Path,help='optional new JSON file')
    args=p.parse_args()
    path=args.reference.resolve()
    if path.is_dir():
        if (path/'runtime/validation/ref').is_dir():path=path/'runtime/validation/ref'
        path=path/TRACE
    meta=json.loads((args.repo/'data/references.json').read_bytes())
    if path.stat().st_size!=EXPECTED or meta['sha256']['ref/'+TRACE]!=FROZEN:
        raise ValueError('unexpected reference size or manifest')
    raw=path.read_bytes()
    if sha(raw)!=FROZEN:raise ValueError('wrong CUDA reference SHA-256')
    script=args.repo/'physx/tests/vulkan/Validate.py'
    if sha(script.read_text('utf8').encode('utf8'))!=DECODER:
        raise ValueError('use an unmodified validator from the preview source tree')
    decoder=runpy.run_path(str(script))['particle_difference']
    if args.self_test:
        result=self_test(decoder,raw)
        code=0
    else:
        sample=args.trace.resolve()
        if sample.samefile(path):raise ValueError('the trace is the reference file itself')
        if sample.stat().st_size!=EXPECTED:
            result=dict(equal=False,first_particle_difference={'invalid_size':str(sample),'expected_bytes':EXPECTED},
                        trace_bytes=sample.stat().st_size)
            code=2
        else:
            result=compare(decoder,raw,sample.read_bytes())
            code=0 if result['equal'] else 1
        result.update(trace=str(sample),reference=str(path))
    text=json.dumps(result,indent=2,ensure_ascii=False)
    print(text)
    if args.out:
        with args.out.open('x',encoding='utf8') as f:f.write(text+'\n')
    return code

if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as e:
        print('Trace verification error:',e,file=sys.stderr)
        sys.exit(2)
