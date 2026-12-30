# SPDX-License-Identifier: Apache-2.0
"""Run only in a free GPU slot. Dry-run verifies inputs without opening Vulkan."""
from pathlib import Path
import argparse,hashlib,csv,os,re,subprocess,struct,math,json,shutil,itertools,sys
from datetime import datetime,timezone
DLL=['PhysX_64.dll','PhysXCommon_64.dll','PhysXFoundation_64.dll','PhysXCooking_64.dll']
CLIENTS=['Phase','PhaseLocal','Callback','Diffuse']
MODE_COUNT={'Phase':14,'PhaseLocal':14,'Callback':8,'Diffuse':4}
FORMAT=re.compile(r'RECORD mode=(\d+) zero=(\d+) begin=(\d+) end=(\d+) ok=(\d+)')
ERRORS=re.compile(r'VUID-|SYNC-HAZARD|Validation Error|Validation Warning|UNASSIGNED-|Physical device not found|PxErrorCode|invalid operation|invalid parameter|internal error|out of memory',re.I)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ensure(ok,message):
    if not ok:raise ValueError(message)
def chunks(raw,client,mode):
    if client.startswith('Phase'):
        fsize=(2*(4 if client=='Phase' else 10)+1)*16*3*(2 if mode&16 else 1)
        ensure(len(raw)==8*fsize,'phase length')
        return [(i*fsize,(i+1)*fsize) for i in range(8)]
    if client=='Callback':
        fsize=16*(3+2*2*6+4*12)
        ensure(len(raw)==7*fsize,'callback length')
        return [(i*fsize,(i+1)*fsize) for i in range(7)]
    frames=[]; at=0
    for frame in range(1,15):
        n=struct.unpack_from('<I',raw,at)[0]
        ensure(n==min(96,32*frame),'diffuse emission count')
        end=at+4+n*32+32*32
        frames.append((at,end))
        at=end
    ensure(at==len(raw),'diffuse length')
    return frames
def inspect(raw,client,log):
    records={};at=0
    for item in FORMAT.finditer(log):
        mode,zero,start,end,valid=map(int,item.groups())
        ensure(valid==1 and start==at and start<end<=len(raw) and end%4==0 and (mode,zero) not in records,'record boundaries')
        segment=raw[start:end]
        frames=chunks(segment,client,mode)
        ensure(all(math.isfinite(v) for v, in struct.iter_unpack('<f',segment)),'nonfinite trace')
        records[(mode,zero)]=(segment,frames,start)
        at=end
    ensure(at==len(raw) and len(records)==MODE_COUNT[client]*2,'incomplete trace')
    signals={}
    for (mode,zero),(seg,frames,_) in records.items():
        if zero:continue
        other=records[(mode,1)][0]
        signals[mode]=[j+(client=='Diffuse') for j,(a,b) in enumerate(frames) if seg[a:b]!=other[a:b]]
    ensure(len(signals)==MODE_COUNT[client],'zero control pairing')
    return records,signals
def diff(left,right):
    ensure(left.keys()==right.keys(),'different diagnostic modes')
    first=None;peak=0.0;changed=0;total=0;diffModes=0
    for key,(x,ranges,at) in left.items():
        y=right[key][0]
        ensure(len(x)==len(y),'different lengths')
        total+=len(x)//4
        if x==y:continue
        diffModes+=1
        for off in range(0,len(x),4):
            a=x[off:off+4];b=y[off:off+4]
            if a==b:continue
            av=struct.unpack('<f',a)[0];bv=struct.unpack('<f',b)[0]
            changed+=1;peak=max(peak,abs(av-bv))
            if first is None:
                index,start=next((i,start) for i,(start,end) in enumerate(ranges) if start<=off<end)
                first=dict(mode=key[0],zero=key[1],byteOffset=at+off,frameIndex=index,
                           frameWord=(off-start)//4,left=av,right=bv,leftLE=a.hex(),rightLE=b.hex())
    return dict(words=total,changedWords=changed,changedModes=diffModes,peakAbsolute=peak,first=first)
def execute():
    cli=argparse.ArgumentParser()
    cli.add_argument('--build',required=True)
    cli.add_argument('--control',required=True)
    cli.add_argument('--candidate',required=True)
    cli.add_argument('--out',required=True)
    cli.add_argument('--clients',nargs='+',choices=CLIENTS,default=CLIENTS)
    cli.add_argument('--device',type=int,required=True)
    cli.add_argument('--dry-run',action='store_true')
    args=cli.parse_args()
    args.variants=['control','candidate']
    ensure(0<=args.device<0xffffffff and len(set(args.clients))==len(args.clients),'invalid device or clients')
    build=Path(args.build).resolve()
    with (build/'identity.csv').open(encoding='utf-8-sig') as f: identities=list(csv.DictReader(f))
    hashes={x['Name']:x['SHA256'].lower() for x in identities}
    ensure(all(c+'.exe' in hashes for c in args.clients),'missing client')
    for name,digest in hashes.items():ensure(sha(build/name)==digest,name+' hash')
    sdk=Path(os.environ['VULKAN_SDK'])/'Bin'
    ensure((sdk/'VkLayer_khronos_validation.json').is_file(),'Vulkan validation missing')
    dirs={key:Path(getattr(args,key)).resolve()/'lib/bin/win.x86_64.vc143.md/release' for key in args.variants}
    dllHashes={k:{name:sha(d/name) for name in DLL} for k,d in dirs.items()}
    for k,value in dllHashes.items():print(k,value['PhysX_64.dll'],flush=True)
    ensure(len({v['PhysX_64.dll'] for v in dllHashes.values()})==len(dllHashes),'unexpected identical runtime')
    if args.dry_run:
        print('Input and DLL hashes checked. No process launched.')
        return
    out=Path(args.out).resolve()
    out.mkdir()
    runs=[];comparisons=[];passed=True;devices=set();results={}
    summary=dict(options=vars(args),startUTC=datetime.now(timezone.utc).isoformat(),dll=dllHashes,clients=hashes,
                 runner=sha(Path(__file__)),runs=runs,comparisons=comparisons)
    def save():
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    save()
    for key,lib in dirs.items():
        d=out/key; d.mkdir()
        for name in DLL+[c+'.exe' for c in args.clients]:
            shutil.copyfile((lib if name in DLL else build)/name,d/name)
            ensure(sha(d/name)==(dllHashes[key][name] if name in DLL else hashes[name]),'copy changed')
        env=dict(os.environ,TMP=str(d),TEMP=str(d),VK_ADD_LAYER_PATH=str(sdk),VK_LAYER_VALIDATE_SYNC='1')
        env.pop('VK_LAYER_ENABLES',None)
        for client in args.clients:
            run=dict(variant=key,client=client)
            runs.append(run)
            raw=d/(client+'.bin');log=d/(client+'.log')
            with log.open('xb') as stream:
                status=subprocess.run([str(d/(client+'.exe')),str(raw),'--device',str(args.device)],
                    cwd=d,env=env,stdout=stream,stderr=subprocess.STDOUT,check=False).returncode
            text=log.read_text(encoding='utf-8',errors='replace')
            gpu=[t for t in text.splitlines() if t.startswith('Regression GPU ')]
            issues=[t for t in text.splitlines() if ERRORS.search(t)]
            devices.update(gpu)
            run.update(exit=status,device=gpu,validation=issues,valid=False)
            try:
                run.update(sha256=sha(raw),bytes=raw.stat().st_size)
                records,signals=inspect(raw.read_bytes(),client,text)
                run.update(changedFramesWithCurl=signals,signalModes=sum(bool(x) for x in signals.values()))
                results[(key,client)]=records
                ensure(status==0 and not issues and len(gpu)==1,'client or validation error')
                ensure(run['signalModes']>0,'no vorticity-sensitive mode')
                run['valid']=True
            except (ValueError,OSError,KeyError,struct.error) as e:
                passed=False;run['issue']=str(e)
            print(key,client,'exit',status,'signal',run.get('signalModes'), '/',MODE_COUNT[client],'valid',run['valid'],flush=True)
            save()
    for x,y in itertools.combinations(args.variants,2):
        for client in args.clients:
            if (x,client) not in results or (y,client) not in results:continue
            item=dict(left=x,right=y,client=client,**diff(results[x,client],results[y,client]))
            comparisons.append(item)
            if item['changedWords']:print('Difference',item,flush=True);passed=False
    ok=passed and len(devices)==1
    summary.update(strictPass=ok,deviceCount=len(devices),finishUTC=datetime.now(timezone.utc).isoformat())
    save();print('Strict comparison',ok,'results',out)
    if not ok:sys.exit(2)
if __name__=='__main__':execute()
