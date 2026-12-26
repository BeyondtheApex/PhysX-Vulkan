# SPDX-License-Identifier: Apache-2.0
"""Pair one local Vulkan build with a preview or M210 control, using the same release clients."""
from pathlib import Path, PureWindowsPath
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import zipfile

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('offline',HERE/'RunAMD.py')
amd=importlib.util.module_from_spec(spec)
spec.loader.exec_module(amd)
read,write,digest,require=amd.read,amd.write,amd.digest,amd.require
MANIFEST='acb8e55582174e5da7012a197038260c67f82fed3610d55e9ba5296f699d4451'
PROGRAMS=('RigidBench.exe','FluidBench.exe','FemBench.exe','DirectBench.exe','MixedBench.exe',
          'AnimationBench.exe','Animation.spv')

def fingerprint(values):
    return hashlib.sha256(json.dumps(values,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def source_kit(args,out,ref,info):
    name=amd.PREFIX+'performance.zip'
    trusted=amd.checksums(amd.TRUSTED)
    expected=trusted[name.casefold()]
    if args.assets:
        listing=args.assets/'SHA256SUMS.txt'
        require(not amd.TRUSTED.samefile(listing) and amd.checksums(listing)==trusted,'asset checksum list')
        archive=args.assets/name
        require(digest(archive)==expected,'untrusted performance archive')
        perf=amd.unpack(archive,out/'runtime/release','Run.py')
        info['input']='archive'
    else:
        report=read(args.verified/'summary.json')
        require(report['steps']['verify-performance']['exit']==0 and report['archives'][name]==expected,
                'no verified performance kit')
        perf=args.verified.resolve()/'runtime/performance'
        info['input']='previously extracted; manifest and files rechecked'
    # The pinned manifest authenticates a previously extracted kit even if
    # its summary or other files have since been replaced.
    require(digest(perf/'performance.json')==MANIFEST,'unexpected preview manifest')
    manifest=read(perf/'performance.json')
    require(all(manifest[k]==ref[k] for k in ('base','candidate','m210')),'preview revision')
    require({p.relative_to(perf).as_posix() for p in perf.rglob('*') if p.is_file()}==
            set(manifest['sha256'])|{'performance.json'},'unexpected performance files')
    for key,value in manifest['sha256'].items():
        require(amd.valid_name(key) and digest(perf/key)==value,key)
    info.update(release_manifest=MANIFEST,release_archive=expected,reference_gpu=ref['device'])
    for f in ('history.json','performance.json','suites.json'):
        shutil.copyfile(perf/f,out/('archive-'+f))
    return perf,manifest

def rebuild(root,out,ref,info):
    doc=read(root/'rebuild.json')
    shutil.copyfile(root/'rebuild.json',out/'rebuild.json')
    require(doc['complete'] and doc['log_count']==179 and not doc['native_incomplete'] and not doc['errors'],
            'incomplete local rebuild')
    require(len(doc['native_devices'])==1 and set(doc['native_logs'])==set(ref['steps']),'native coverage')
    require(doc['references_verified']==264 and doc['reference_manifest']==
            fingerprint(read(HERE.parent/'data/references.json')),'rebuild used different references')
    def preserve(folder,section,rows,hashes,claimed):
        copy=out/'strict'/section
        copy.mkdir(parents=True)
        seen=set()
        require(set(rows)==set(ref['steps']) and (hashes is None or set(hashes)==set(rows)),'incomplete '+section+' logs')
        for label,row in rows.items():
            require(re.fullmatch(r'\w+',label),'invalid step')
            src=folder/(label+'.log')
            dst=copy/src.name
            shutil.copyfile(src,dst)
            if hashes is not None:require(digest(dst)==hashes[label],'changed '+section+' log '+label)
            if section=='replay':
                require(row['exit'] in ((0,7) if label=='particles' else (0,2)) and
                        (not row['passed'] or row['exit']==0),'unexpected replay exit '+label)
            seen.update(amd.regression_devices(dst,label,row))
        require(len(seen)==1 and sorted(seen)==claimed,'mixed or changed '+section+' GPU')
        return sorted(seen)
    native_hashes={key:row['sha256'] for key,row in doc['native_logs'].items()}
    preserve(root/'run/vk','native',doc['native_logs'],native_hashes,doc['native_devices'])
    strict=info['strict']=dict(exit=doc['exit'],native_devices=doc['native_devices'],
                              native_mismatch_warnings=doc['native_mismatch_warnings'],exits={})
    replay=doc.get('requested_replay_device') is not None
    required={'run','device','verify-local'} if replay else {'run'}
    require(set(doc['steps'])==required,'rebuild commands incomplete')
    for key in required:
        record=doc['steps'][key]
        rc=int((root/(key+'.exit.txt')).read_text('ascii'))
        require(record['exit']==rc and digest(root/(key+'.log'))==record['sha256'],'rebuild evidence changed '+key)
        strict['exits'][key]=rc
        shutil.copyfile(root/(key+'.log'),out/'strict'/(key+'.log'))
        shutil.copyfile(root/(key+'.exit.txt'),out/'strict'/(key+'.exit.txt'))
    require(doc['exit']==(strict['exits']['run'] or strict['exits'].get('device',0)),'inconsistent rebuild exit')
    binary,=list((root/'run/vk/lib/bin').glob('*/release/PhysX_64.dll'))
    folder=binary.parent
    hashes={name:digest(folder/name) for name in amd.DLLS}
    require(doc.get('native_dll_sha256')==hashes,'runtime differs from rebuild or missing DLL hashes')
    binding='four DLLs match the native rebuild record'
    if replay:
        manifest=read(root/'local/manifest.json')
        require(manifest['candidate']==doc['local_candidate']=='local-sha256-'+fingerprint(manifest['sha256']),
                'changed local replay manifest')
        require(all(manifest['sha256']['bin/'+k]==v for k,v in hashes.items()),'replay DLLs differ from build')
        result=root/doc['device_result']
        require(result.resolve().is_relative_to((root/'local').resolve()),'invalid replay result path')
        require(strict['exits']['verify-local']==0 and strict['exits']['device'] in (0,1),'replay failed to complete')
        bound='device_result_sha256' in doc or 'device_log_sha256' in doc
        strict['replay_hashes_recorded']=bound
        if bound:
            require(digest(result)==doc['device_result_sha256'] and bool(doc['device_log_sha256']),'changed replay result')
        else:
            print('Older rebuild: replay logs lack original hashes; checking identities and contents only.',flush=True)
        raw=read(result)
        require(raw['base']==ref['base'] and raw['package']==digest(root/'local/manifest.json') and
                raw['regression_passed']==all(row['passed'] for row in raw['steps'].values()),'inconsistent replay report')
        preserve(result.parent,'replay',raw['steps'],doc.get('device_log_sha256'),doc['device_gpus'])
        require(raw['candidate']==doc['local_candidate'] and raw['same_device'] and
                raw['requested_device']==doc['requested_replay_device'] and set(raw['steps'])==set(ref['steps']) and
                raw['regression_passed']==doc['device_regression_passed']==(strict['exits']['device']==0),
                'incomplete device replay')
        strict.update(replay_devices=doc['device_gpus'],regression_passed=raw['regression_passed'],
                      failed=sorted(k for k,v in raw['steps'].items() if not v['passed']))
        shutil.copyfile(result,out/'strict-device-result.json')
        binding='four DLLs match the local replay manifest'
    info['local_build']=dict(id='local-sha256-'+fingerprint(hashes),dll_sha256=hashes,location=str(folder),
                             binding=binding,toolset=doc['toolset'],rebuild_sha256=digest(root/'rebuild.json'))
    return folder,hashes

def inventory(root):
    return {p.relative_to(root).as_posix():digest(p) for p in root.rglob('*') if p.is_file()}

def stage(out,perf,manifest,folder,hashes,base,ref,info):
    # No release manifest is fabricated for local measurements. Run.py
    # supports arbitrary backend labels with an explicit external --root.
    root=out/'runtime/pair'
    original='m210' if base=='m210' else 'candidate'
    label='m210' if base=='m210' else 'preview-89cc79b'
    local='local-'+fingerprint(hashes)[:16]
    wanted={}
    frozen=manifest['sha256']
    info['control']=dict(label=label,revision=ref[original],dll_sha256={k:frozen[original+'/'+k] for k in amd.DLLS})
    info['local_build'].update(label=local,identical_to_control=hashes==info['control']['dll_sha256'])
    for tag in (label,local):
        target=root/tag
        target.mkdir(parents=True)
        for name in (*PROGRAMS,*amd.DLLS):
            if tag==local and name in amd.DLLS:
                src,value=folder/name,hashes[name]
            else:
                key=(original if name in amd.DLLS else 'candidate')+'/'+name
                src,value=perf/key,frozen[key]
            shutil.copyfile(src,target/name)
            wanted[tag+'/'+name]=value
    require(inventory(root)==wanted,'unexpected measurement files')
    info['pair_sha256']=wanted
    return root,label,local

def inspect(folder,cases,rounds,warm,frames,device,base,local,info,ref):
    data=read(folder/'result.json')
    cfg=data['settings']
    require(data['passed'] and len(data['runs'])==len(cases)*rounds*2,'incomplete measurements')
    require(cfg['mode']=='time' and cfg['cases']==cases and cfg['backends']==[base,local] and
            (cfg['rounds'],cfg['warmup'],cfg['frames'],cfg['device'])==(rounds,warm,frames,device),'incorrect schedule')
    require({PureWindowsPath(k).as_posix():v for k,v in data['sha256'].items()}==info['pair_sha256'],
            'measured different files')
    table={}
    for r in data['runs']:
        require(r['passed'] and r['exit']==0 and digest(folder/r['log'])==r['sha256'],r['log'])
        require(r['device'].strip()==info['actual_gpu'] and
                r['cmd'][-2:]==['--device',str(device)],'GPU changed')
        case=f"{r['scene']}:{r['count']}:{r['solver']}"
        k=(case,r['backend'],r['round'])
        require(case in cases and k not in table,'unexpected measurement')
        table[k]=r
    rows={}
    for case in cases:
        key=case.replace(':','/')+f'/{warm}/{frames}'
        old=ref['timing'][key]
        values={tag:statistics.median(table[case,tag,i]['metrics']['mean_us'] for i in range(rounds))
                for tag in (base,local)}
        changes=[]
        for i in range(rounds):
            a,b=(table[case,t,i]['state'] for t in (base,local))
            changes.append({k:[a.get(k),b.get(k)] for k in a.keys()|b.keys() if a.get(k)!=b.get(k)})
        rows[key]=dict(median_us=values,observed_local_over_control=values[local]/values[base],
                       changed_state_by_round=changes,requires_review=any(changes),
                       descriptive_only=dict(local_over_rtx_cuda=values[local]/old['reference'],
                                             local_over_rtx_preview=values[local]/old['candidate']))
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--assets',type=Path,help='performance.zip and downloaded SHA256SUMS.txt')
    source.add_argument('--verified',type=Path,help='existing RunAMD.py output with runtime/performance')
    parser.add_argument('--build',type=Path,required=True,help='complete Rebuild.ps1 output root')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--require-amd',action='store_true')
    parser.add_argument('--expect-uuid',type=str.lower,help='require the 32 hex digits from a prior inventory')
    parser.add_argument('--mode',choices=['verify','quick','full'],default='quick')
    parser.add_argument('--base',choices=['89cc79b','m210'],default='89cc79b')
    args=parser.parse_args()
    if args.expect_uuid is not None and (args.mode=='verify' or not re.fullmatch('[0-9a-f]{32}',args.expect_uuid)):
        parser.error('use --expect-uuid with a GPU mode and 32 hexadecimal digits')
    out=args.out.resolve()
    archive=Path(str(out)+'.zip')
    if out.exists() or archive.exists() or any(out.is_relative_to(p.resolve())
            for p in (args.build,args.verified or args.assets)):
        parser.error('use a fresh output outside the inputs')
    if not 0<=args.device<0xffffffff:parser.error('invalid Vulkan device index')
    out.mkdir(parents=True)
    status=out/'summary.json'
    info=dict(mode=args.mode,requested_device=args.device,require_amd=args.require_amd,release_build=False,
              requested_control=args.base,platform=platform.platform(),errors=[],commands={},timing={},
              tools={p.name:digest(p) for p in (Path(__file__),HERE/'RunAMD.py',amd.REFERENCE)})
    info['expected_uuid']=args.expect_uuid
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(
        ('CUDA','VK_LAYER_','VK_LOADER_LAYERS_','VK_INSTANCE_LAYERS'))}
    win=Path(env.get('SystemRoot',r'C:\Windows'))
    env['PATH']=os.pathsep.join(map(str,[win/'System32',win]))
    def execute(label,program,*options):
        path=perf/program
        require(digest(path)==manifest['sha256'][program],'changed script '+program)
        cmd=[sys.executable,'-IB','-X','utf8',str(path),*map(str,options)]
        log=out/(label+'.log')
        print(time.strftime('%H:%M:%S'),label,flush=True)
        with log.open('xb') as f:
            rc=subprocess.run(cmd,cwd=out,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
        info['commands'][label]=dict(exit=rc,command=cmd,log_sha256=digest(log))
        write(status,info)
        require(rc==0,f'{label} exit {rc}')
    code=13
    try:
        ref=read(amd.REFERENCE)
        shutil.copyfile(amd.REFERENCE,out/'RTX3070.json')
        perf,manifest=source_kit(args,out,ref,info)
        plan=amd.groups(ref,perf,args.mode=='quick')
        execute('verify-performance','Run.py','--verify-only')
        folder,hashes=rebuild(args.build.resolve(),out,ref,info)
        root,base,local=stage(out,perf,manifest,folder,hashes,args.base,ref,info)
        print('Comparing',local,'against',base,flush=True)
        write(status,info)
        code=10 if info['strict']['exit'] else 0
        if args.mode!='verify':
            common=['--root',root,'--device',args.device,'--mode','time']
            execute('probe','Run.py',*common,'--out',out/'probe','--cases','stack:1000',
                    '--rounds',1,'--warmup',0,'--frames',1,'--backends',base)
            probe=read(out/'probe/result.json')
            info['actual_gpu']=probe['runs'][0].get('device')
            device=amd.probe_identity(probe,base,args)
            previous=info['strict'].get('replay_devices',info['strict']['native_devices'])
            info['same_device_as_strict']=previous==['Regression GPU '+device]
            print(device,flush=True)
            for (suite,warm,frames,rounds),cases in plan.items():
                try:
                    result=out/suite
                    require(inventory(root)==info['pair_sha256'],'staged files changed')
                    execute(suite,'Run.py',*common,'--out',result,'--cases',*cases,'--warmup',warm,
                            '--frames',frames,'--rounds',rounds,'--backends',base,local)
                    info['timing'].update(inspect(result,cases,rounds,warm,frames,args.device,base,local,info,ref))
                    if rounds>1:
                        execute(suite+'-paired','Assess.py',result,'--base',base,'--test',local)
                        estimates,=read(out/(suite+'-paired.log')).values()
                        require(len(estimates)==len(cases),'missing estimates')
                        for key,item in estimates.items():
                            require(item['reference']==base and item['candidate']==local and
                                    item['rounds']==rounds,'incorrect comparison')
                            info['timing'][key]['paired']=item
                except Exception as exc:
                    info['errors'].append(suite+' '+repr(exc))
                    code=12
                write(status,info)
            require(inventory(root)==info['pair_sha256'] and
                    all(digest(folder/k)==v for k,v in hashes.items()),'input changed during measurement')
            info['state_differences']=[k for k,v in info['timing'].items() if v['requires_review']]
            if not code and (info['state_differences'] or not info['same_device_as_strict']):code=11
    except Exception as exc:
        info['errors'].append(repr(exc))
        code=13
    except KeyboardInterrupt:
        info['errors'].append('interrupted')
        code=13
    finally:
        info.update(exit_code=code,passed=code==0,requires_review=code!=0,
                    timing_complete=(args.mode!='verify' and code in (0,10,11) and
                                     len(info['timing'])==(2 if args.mode=='quick' else 20)))
        write(status,info)
        files=[p for p in out.rglob('*') if p.is_file() and p.relative_to(out).parts[0]!='runtime'
               and p.suffix!='.zip']
        checks=out/'result-sha256.json'
        write(checks,{p.relative_to(out).as_posix():digest(p) for p in files})
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for file in [*files,checks]:z.write(file,file.relative_to(out).as_posix())
        print(archive,'exit',code,info['errors'],flush=True)
    return code

if __name__=='__main__':sys.exit(main())
