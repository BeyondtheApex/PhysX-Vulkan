# SPDX-License-Identifier: Apache-2.0
"""Offline Windows validation and paired Vulkan measurements for the 89cc79b preview."""
from pathlib import Path, PureWindowsPath
import argparse
import hashlib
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
REFERENCE=HERE/'RTX3070.json'
TRUSTED=HERE.parent/'data'/'SHA256SUMS.txt'
PREFIX='PhysX-Vulkan-89cc79b-candidate-'
DLLS=('PhysX_64.dll','PhysXCommon_64.dll','PhysXCooking_64.dll','PhysXFoundation_64.dll')

def require(condition,message):
    if not condition:
        raise ValueError(str(message))

def read(path):
    return json.loads(path.read_bytes())

def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf8')

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as data:
        for chunk in iter(lambda:data.read(1048576),b''):
            h.update(chunk)
    return h.hexdigest()

def gpu_uuid(device):
    match=re.fullmatch(r'vendor=[0-9a-f]{4,8} device=[0-9a-f]{4,8} driver=[0-9a-f]{8} '
                       r'api=[0-9a-f]{8} uuid=([0-9a-f]{32}) name=.+',device)
    require(match is not None,'malformed Regression GPU identity')
    return match[1]

def probe_identity(doc,backend,args):
    row,=doc['runs']
    require(doc['passed'] and row['passed'] and row['exit']==0 and row['backend']==backend and
            doc['settings']['device']==args.device and row['cmd'][-2:]==['--device',str(args.device)],
            'wrong or incomplete device probe')
    device=row['device'].strip()
    uuid=gpu_uuid(device)
    if args.require_amd:require(device.startswith('vendor=1002 '),'selected GPU is not AMD')
    if args.expect_uuid:require(uuid==args.expect_uuid,'selected GPU differs from expected UUID')
    return device

def regression_devices(path,label,row):
    text=path.read_text('utf-8-sig',errors='replace')
    found=[s.rstrip() for s in text.splitlines() if s.startswith('Regression GPU ')]
    require(text and '\ufffd' not in text and len(found)==int(label!='compare') and
            found==[s.strip() for s in row['devices']], 'inconsistent GPU log '+label)
    require(not row['validation_markers'] and not row['missing_output'] and
            not re.search(r'VUID-|SYNC-HAZARD|Validation Error',text,re.I), 'incomplete or invalid log '+label)
    for line in found:gpu_uuid(line.removeprefix('Regression GPU '))
    return found

def reserved(part):
    if hasattr(os.path, 'isreserved'):
        return os.path.isreserved(part)
    return PureWindowsPath(part).is_reserved()

def valid_name(name):
    parts=name.split('/')
    return (name and not PureWindowsPath(name).drive and '\\' not in name and ':' not in name
            and all(s not in ('','.','..') and s==s.rstrip('. ') and
                    not reserved(s) for s in parts))

def unpack(archive,dest,entry):
    names=set()
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            key=item.filename.rstrip('/')
            require(valid_name(key) and key.casefold() not in names,'unsafe or duplicate name '+key)
            names.add(key.casefold())
            if not item.is_dir():
                path=dest/key
                path.parent.mkdir(parents=True,exist_ok=True)
                with z.open(item) as src,path.open('xb') as dst:
                    shutil.copyfileobj(src,dst,1048576)
    matches=list(dest.rglob(entry))
    require(len(matches)==1,'missing or ambiguous '+entry)
    return matches[0].parent

def checksums(listing):
    files={}
    for line in listing.read_text('utf-8-sig').splitlines():
        if not line.strip():continue
        match=re.fullmatch(r'([a-fA-F0-9]{64}) [ *](.+)',line)
        require(match,'invalid SHA256SUMS.txt row')
        checksum,name=match.groups()
        require(valid_name(name) and name.casefold() not in files,'duplicate or invalid '+name)
        files[name.casefold()]=checksum.lower()
    return files

def assets(folder,output,ref,info):
    listing=folder/'SHA256SUMS.txt'
    require(not TRUSTED.samefile(listing),'downloaded checksums must be separate from the repository copy')
    trusted=checksums(TRUSTED)
    files=checksums(listing)
    info['sha256sums']=digest(listing)
    info['repository_sha256sums']=digest(TRUSTED)
    require(files==trusted,'downloaded SHA256SUMS.txt differs from repository data/SHA256SUMS.txt')
    kits={}
    for kind in ('sdk','validation','performance'):
        name=PREFIX+kind+'.zip'
        path=folder/name
        require(name.casefold() in trusted,'no repository SHA-256 for '+name)
        actual=digest(path)
        info['archives'][name]=actual
        require(actual==trusted[name.casefold()],'SHA-256 mismatch '+name)
    for kind,entry in [('sdk','manifest.json'),('validation','Validate.py'),('performance','Run.py')]:
        kits[kind]=unpack(folder/(PREFIX+kind+'.zip'),output/'runtime'/kind,entry)
    sdk,validation,perf=(kits[k] for k in ('sdk','validation','performance'))
    meta=read(sdk/'manifest.json')
    require(meta['cuda'] is False and meta['platform']=='Windows x64','not a no-CUDA x64 SDK')
    for name,checksum in meta['sha256'].items():
        require(valid_name(name) and digest(sdk/name)==checksum,'SDK mismatch '+name)
    other=read(validation/'manifest.json')
    for doc in (meta,other):
        require(doc['candidate']==ref['candidate'] and doc['base']==ref['base'],'wrong SDK or validation revision')
    performance=read(perf/'performance.json')
    require(all(performance[k]==ref[k] for k in ('candidate','m210','base')),
            'wrong performance revision')
    if 'validation_manifest' in performance:
        require(performance['validation_manifest']==digest(validation/'manifest.json'),'wrong validation archive')
    for name in DLLS:
        key='bin/'+name
        require(meta['sha256'][key]==other['sha256'][key]==digest(perf/'candidate'/name),'candidate DLL differs '+name)
    require((perf/'Assess.py').is_file() and (perf/'history.json').is_file(),'missing performance tools or history')
    require(other['sha256']['ref/volume-field-v1.ref']==performance['sha256']['volume-field-v1.ref'],
            'different heightfield references')
    require(len([k for k in other['sha256'] if k.startswith('ref/')])==264,'reference set incomplete')
    for name in ('performance.json','history.json','suites.json'):
        shutil.copyfile(perf/name,output/('archive-'+name))
    return kits

def strict_delta(root,rc,ref,device,requested=None):
    doc=read(root/'result.json')
    require(doc['candidate']==ref['candidate'] and doc['base']==ref['base'],'validation revision')
    if requested is not None:require(doc['requested_device']==requested,'wrong validation index')
    old=set(ref['mismatches'])|set(ref['stock'])
    steps=doc['steps']
    failed={k for k,v in steps.items() if not v['passed']}
    problem={}
    changed={}
    for label,row in steps.items():
        require(re.fullmatch(r'\w+',label),'invalid step')
        path=root/(label+'.log')
        allowed=(0,7) if label=='particles' else (0,2)
        try:gpus=regression_devices(path,label,row)
        except (OSError,ValueError) as exc:
            problem[label]=dict(row,evidence_error=str(exc))
            continue
        if (not path.is_file() or row['exit'] not in allowed or row['validation_markers'] or row['missing_output']
                or gpus!=([] if label=='compare' else ['Regression GPU '+device])):
            problem[label]=row
        if label in ref['mismatches'] and path.is_file():
            lines=path.read_text('utf8','replace').splitlines()
            observed=[s for s in lines if ' full: ' in s or 'topology errors' in s or ' above 1e-5' in s or ' values=' in s]
            if observed!=ref['mismatches'][label]:
                changed[label]=dict(expected=ref['mismatches'][label],actual=observed)
    actual={}
    if (root/'particles.log').is_file():
        text=(root/'particles.log').read_text('utf8','replace')
        for key,n,total,peak,status in re.findall(
            r'^(?:Volume|Surface) (\w+) full: (\d+)/(\d+) above 1e-5, max ([\d.eE+-]+), parity (passed|FAILED)\r?$',text,re.M):
            if key not in ref['fem']:continue
            require(key not in actual,'duplicate FEM '+key)
            actual[key]=dict(above_1e_5=int(n),components=int(total),max_abs=float(peak),passed=status=='passed')
    fem={k:dict(expected=v,actual=actual.get(k)) for k,v in ref['fem'].items() if actual.get(k)!=v}
    stock=doc.get('stock_differences')
    diff=dict(raw_exit=rc,regression_passed=doc['regression_passed'],same_device=doc['same_device'],
              failed=sorted(failed),new_failed=sorted(failed-old),no_longer_failed=sorted(old-failed),
              step_delta=sorted(set(steps)^set(ref['steps'])),step_errors=problem,
              stock=stock,stock_changed=stock!=ref['stock'],changed_client_summaries=changed,
              changed_fem=fem,first_particle_difference=doc.get('first_particle_difference'))
    complete=doc['same_device'] and not (problem or diff['step_delta'])
    same=complete and failed==old and not (diff['stock_changed'] or changed or fem or diff['first_particle_difference'])
    if complete and rc==0 and doc['regression_passed'] and not failed:
        code=0
    elif rc==1 and not doc['regression_passed'] and same:
        code=10
    else:
        code=11
    diff['classification']=code
    return diff

def groups(ref,perf,quick):
    specs=read(perf/'suites.json')
    hist=read(perf/'history.json')
    planned={}
    for key,record in ref['timing'].items():
        scene,n,solver,warm,frames=key.split('/')
        old=hist['/'.join((scene,n,solver,'time',warm,frames))]
        require(old['candidate']['mean_us']==record['candidate'] and old['cuda']['mean_us']==record['reference'],
                'history mismatch '+key)
        expected=specs[record['suite']]
        short=f'{scene}:{n}'+(':'+solver if solver!='pgs' else '')
        require(short in expected['cases'] and expected['warmup']==int(warm)
                and expected['frames']==int(frames) and expected['rounds']==record['rounds'],'suite mismatch '+key)
        if quick and scene not in ('solid','directcached'):continue
        if quick and (solver!='pgs' or n not in ('8','50000')):continue
        spec=(record['suite'],int(warm),int(frames),1 if quick else record['rounds'])
        planned.setdefault(spec,[]).append(f'{scene}:{n}:{solver}')
    require(sum(map(len,planned.values()))==(2 if quick else 20),'missing reference cases')
    return planned

def timing(path,cases,warm,frames,rounds,device,ref,requested=None):
    doc=read(path/'result.json')
    require(doc['passed'] and len(doc['runs'])==len(cases)*rounds*2,'incomplete Run.py results')
    settings=doc['settings']
    require(settings['mode']=='time' and settings['warmup']==warm and settings['frames']==frames and
            settings['rounds']==rounds and settings['cases']==cases,'timing settings changed')
    require(settings['backends']==['m210','candidate'] and
            (requested is None or settings['device']==requested),'wrong measurement schedule or device')
    pairs={}
    for row in doc['runs']:
        require(row['device'].strip()==device and (requested is None or
                row['cmd'][-2:]==['--device',str(requested)]),'unexpected physical device')
        require(row['passed'] and row['exit']==0 and digest(path/row['log'])==row['sha256'],row['log'])
        name=f"{row['scene']}:{row['count']}:{row['solver']}"
        key=(name,row['backend'],row['round'])
        require(name in cases and key not in pairs,'duplicate or unknown pairing')
        pairs[key]=row
    result={}
    for case in cases:
        label=case.replace(':','/')+f'/{warm}/{frames}'
        old=ref['timing'][label]
        means={b:statistics.median(pairs[case,b,i]['metrics']['mean_us'] for i in range(rounds))
               for b in ('m210','candidate')}
        changes=[]
        for i in range(rounds):
            a,b=(pairs[case,v,i]['state'] for v in ('m210','candidate'))
            changes.append(sorted(k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)))
        result[label]=dict(local_median_us=means,rounds=rounds,local_state_changed_fields=changes,
                           rtx_median_us=dict(cuda=old['reference'],candidate=old['candidate']),
                           descriptive_only=dict(candidate_over_rtx_cuda=means['candidate']/old['reference'],
                                                 candidate_over_rtx_candidate=means['candidate']/old['candidate']))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=HERE.parent/'assets')
    p.add_argument('--mode',choices=('verify','inventory','quick','validation','performance','full'),default='inventory')
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--require-amd',action='store_true')
    p.add_argument('--expect-uuid',type=str.lower,help='require the 32 hex digits from a prior inventory')
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    if args.expect_uuid is not None and (args.mode=='verify' or not re.fullmatch('[0-9a-f]{32}',args.expect_uuid)):
        p.error('use --expect-uuid with a GPU mode and 32 hexadecimal digits')
    out=args.out.resolve()
    archive=Path(str(out)+'.zip')
    if out.exists() or archive.exists() or not 0<=args.device<0xffffffff:
        p.error('use a fresh output and a valid Vulkan device index')
    out.mkdir(parents=True)
    status=out/'summary.json'
    info=dict(mode=args.mode,requested_device=args.device,require_amd=args.require_amd,platform=platform.platform(),
              python=sys.version,archives={},steps={},errors=[],timing={},validation=None)
    info['expected_uuid']=args.expect_uuid
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(
        ('CUDA','VK_INSTANCE_LAYERS','VK_LAYER_','VK_LOADER_LAYERS_'))}
    system=Path(os.environ.get('SystemRoot',r'C:\Windows'))
    env['PATH']=os.pathsep.join(map(str,(system/'System32',system)))
    code=13
    def execute(name,script,*options):
        cmd=[sys.executable,'-IB','-X','utf8',str(script),*map(str,options)]
        print(time.strftime('%H:%M:%S'),name,flush=True)
        log=out/(name+'.log')
        with log.open('xb') as f:
            rc=subprocess.run(cmd,cwd=out,stdout=f,stderr=subprocess.STDOUT,env=env).returncode
        info['steps'][name]=dict(exit=rc,command=cmd,sha256=digest(log))
        write(status,info)
        return rc
    try:
        ref=read(REFERENCE)
        info.update(candidate=ref['candidate'],m210=ref['m210'],reference_hash=digest(REFERENCE),reference_gpu=ref['device'])
        shutil.copyfile(REFERENCE,out/'RTX3070.json')
        kits=assets(args.assets.resolve(),out,ref,info)
        perf=kits['performance']
        validator=kits['validation']/'Validate.py'
        runner=perf/'Run.py'
        for name,program in [('validation',validator),('performance',runner)]:
            require(execute('verify-'+name,program,'--verify-only')==0,'failed to verify '+name)
        cfg=groups(ref,perf,args.mode=='quick')
        choice=('--device',args.device)
        if args.mode!='verify':
            # Exercise device selection without requiring validation layers.
            probe=out/'probe'
            rc=execute('inventory',runner,'--root',perf,'--out',probe,'--backends','candidate',
                       '--cases','stack:1000','--warmup',0,'--frames',1,'--rounds',1,*choice)
            doc=read(probe/'result.json')
            require(rc==0,'device probe failed')
            info['actual_gpu']=doc['runs'][0].get('device')
            device=probe_identity(doc,'candidate',args)
            print(device,flush=True)
        code=0
        if args.mode in ('validation','full'):
            try:
                rc=execute('strict',validator,*choice)
                directory,=kits['validation'].glob('results-*')
                diff=strict_delta(directory,rc,ref,device,args.device)
                info['validation']=diff
                code=diff['classification']
            except Exception as exc:
                info['errors'].append('validation '+repr(exc))
                code=11
            write(status,info)
        if args.mode in ('quick','performance','full'):
            for (suite,warm,frames,rounds),cases in cfg.items():
                try:
                    folder=out/suite
                    rc=execute(suite,runner,'--root',perf,'--out',folder,'--backends','m210','candidate',
                               '--mode','time','--warmup',warm,'--frames',frames,'--rounds',rounds,
                               '--cases',*cases,*choice)
                    require(rc==0,'Run.py exit '+str(rc))
                    info['timing'].update(timing(folder,cases,warm,frames,rounds,device,ref,args.device))
                    if rounds>1:
                        rc=execute(suite+'-paired',perf/'Assess.py',folder,'--base','m210','--test','candidate')
                        require(rc==0,'Assess.py exit '+str(rc))
                        result,=read(out/(suite+'-paired.log')).values()
                        require(len(result)==len(cases),'missing paired estimates')
                        for case,stats in result.items():
                            info['timing'][case]['paired']=stats
                except Exception as exc:
                    code=12
                    info['errors'].append(suite+' '+repr(exc))
                write(status,info)
    except Exception as exc:
        code=13
        info['errors'].append(repr(exc))
    except KeyboardInterrupt:
        code=13
        info['errors'].append('interrupted')
    finally:
        info.update(exit_code=code,passed=code==0)
        write(status,info)
        # Include untouched client logs, traces and stock result.json, not
        # SDK binaries, input reference data or duplicate result archives.
        files=[]
        for path in out.rglob('*'):
            rel=path.relative_to(out)
            if not path.is_file() or path.suffix=='.zip':continue
            if rel.parts[0]=='runtime' and not any(k.startswith('results-') for k in rel.parts):continue
            files.append(path)
        manifest=out/'result-sha256.json'
        write(manifest,{path.relative_to(out).as_posix():digest(path) for path in files})
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for path in [*files,manifest]:z.write(path,path.relative_to(out).as_posix())
        print('Results',archive,'exit',code,info['errors'],flush=True)
    return code

if __name__=='__main__':sys.exit(main())
