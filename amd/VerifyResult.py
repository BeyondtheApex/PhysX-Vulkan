# SPDX-License-Identifier: Apache-2.0
"""Read-only return-archive integrity check. Never launches a client or changes a test verdict."""
import argparse,hashlib,io,json,math,re,runpy,sys,zipfile
from pathlib import Path, PureWindowsPath

def require(ok,msg):
    if not ok:raise ValueError(str(msg))

def unique(pairs):
    result={}
    for k,v in pairs:
        require(k not in result,'duplicate JSON key '+k)
        result[k]=v
    return result

def check_preflight_build(summary,manifest,read,raw,ref,tools,*,differences=False):
    build=read('rebuild.json')
    local,strict=summary['local_build'],summary['strict']
    amd,fingerprint=tools['amd'],tools['fingerprint']
    dlls=build['native_dll_sha256']
    require(local['rebuild_sha256']==manifest['rebuild.json'] and build['complete'] and
            not build['errors'] and not build['native_incomplete'] and build['log_count']==179 and
            set(build['native_logs'])==set(ref['steps']) and build['references_verified']==264 and
            build['reference_manifest']==fingerprint(read_reference('data/references.json')),
            'incomplete or different strict build')
    require(set(dlls)==set(amd.DLLS) and all(re.fullmatch('[0-9a-f]{64}',v) for v in dlls.values()) and
            dlls==local['dll_sha256'] and local['id']=='local-sha256-'+fingerprint(dlls),
            'local build DLLs')
    replay=build.get('requested_replay_device') is not None
    keys={'run','verify-local','device'} if replay else {'run'}
    exits=strict['exits']
    require(set(build['steps'])==set(exits)==keys,'missing build commands')
    for key,row in build['steps'].items():
        require(manifest['strict/'+key+'.log']==row['sha256'] and
                int(raw('strict/'+key+'.exit.txt'))==row['exit']==exits[key],'build command '+key)
    require(build['exit']==strict['exit']==(exits['run'] or exits.get('device',0)) and
            summary['exit_code']==(10 if build['exit'] else 11 if differences else 0),'strict exit changed')
    require(len(build['native_devices'])==1 and strict['native_devices']==build['native_devices'],
            'native build device')
    def identities(section,rows,device):
        require(device.startswith('Regression GPU '),'missing strict GPU')
        amd.gpu_uuid(device.removeprefix('Regression GPU '))
        for label,row in rows.items():
            expected=[] if label=='compare' else [device]
            require([x.strip() for x in row['devices']]==expected,'strict device '+label)
            path='strict/'+section+'/'+label+'.log'
            if path not in manifest:continue  # Report missing logs in the shared coverage check.
            found=[s.rstrip() for s in raw(path).decode('utf-8-sig').splitlines()
                   if s.startswith('Regression GPU ')]
            require(found==expected,'strict GPU log '+label)
    identities('native',build['native_logs'],build['native_devices'][0])
    if replay:
        result=read('strict-device-result.json')
        if 'device_log_sha256' in build or 'device_result_sha256' in build:
            require(build['device_result_sha256']==manifest['strict-device-result.json'],'strict replay digest')
        require(exits['verify-local']==0 and exits['device'] in (0,1) and
                result['same_device'] and result['requested_device']==build['requested_replay_device'] and
                result['base']==ref['base'] and result['candidate']==build['local_candidate'] and
                set(result['steps'])==set(ref['steps']) and len(build['device_gpus'])==1 and
                strict['replay_devices']==build['device_gpus'] and
                result['regression_passed']==build['device_regression_passed']==(exits['device']==0)==
                all(v['passed'] for v in result['steps'].values()),'strict replay changed')
        identities('replay',result['steps'],build['device_gpus'][0])
    return dlls

def read_reference(name):
    return json.loads((Path(__file__).resolve().parents[1]/name).read_bytes(),object_pairs_hook=unique)

def check_preflight(summary,manifest,read,raw,ref,info):
    # Only use the local repository's pins. Never load Python from the return archive.
    tools=runpy.run_path(str(Path(__file__).with_name('MeasureBuild.py')))
    amd=tools['amd']
    local=info['local']
    holdout=local and summary.get('suite')=='holdouts19'
    require(not summary['errors'] and not summary.get('actual_gpu') and not summary.get('timing') and
            not summary.get('groups') and ref==read_reference('amd/RTX3070.json'),'invalid verify-only evidence')
    expected={'verify-performance':('Run.py','Performance kit verified')}
    if holdout:
        groups=['flow52','mixed48','rigid47','sdf47','steady54']
        expected={'verify-kit':('Offline54.py','Verified '+ref['candidate']+' '+str(groups))}
    elif not local:
        expected['verify-validation']=('Validate.py','Validated package hashes for '+ref['candidate'])
    commands=summary['commands' if local else 'steps']
    require(set(commands)==set(expected),'missing or unexpected verification commands')
    for key,(script,success) in expected.items():
        row=commands[key]
        cmd=row['command']
        require(row['exit']==0 and isinstance(cmd,list) and len(cmd)>=2 and
                PureWindowsPath(cmd[-2]).name==script and cmd[-1]=='--verify-only' and
                raw(key+'.log').decode('utf-8-sig').splitlines().count(success)==1,
                'incomplete verification '+key)
    info.update(verified_commands=sorted(commands),gpu_tested=False)
    if local:
        dlls=check_preflight_build(summary,manifest,read,raw,ref,tools)
    if holdout:
        release=amd.checksums(amd.TRUSTED.with_name('HOLDOUTS.sha256'))
        plan=summary['plan']
        require(summary['archive']==release[(amd.PREFIX+'holdouts.zip').casefold()] and
                summary['control']==ref['candidate'] and plan and len(set(plan))==len(plan) and
                set(plan)<=set(groups) and set(summary['staged'])==set(plan),'holdout staged plan')
        first=summary['staged'][plan[0]]
        for name,files in summary['staged'].items():
            clients={'flow52':('FluidBench.exe',),'sdf47':('RigidBench.exe',)}.get(
                name,('RigidBench.exe','AnimationBench.exe','Animation.spv'))
            require(set(files)=={tag+'/'+f for tag in ('rebuilt','preview-89cc79b') for f in (*clients,*dlls)}
                    and all(re.fullmatch('[0-9a-f]{64}',v) for v in files.values()) and
                    all(files['rebuilt/'+k]==v for k,v in dlls.items()) and
                    all(files['preview-89cc79b/'+k]==first['preview-89cc79b/'+k] for k in dlls) and
                    all(files['rebuilt/'+k]==files['preview-89cc79b/'+k] for k in clients),
                    'holdout runtime '+name)
        info['staged_groups']=plan
        return
    check_release(summary,manifest,read,ref,tools,dlls if local else None)

def check_release(summary,manifest,read,ref,tools,dlls):
    amd=tools['amd']
    frozen=read('archive-performance.json')
    files=frozen['sha256']
    require(manifest['archive-performance.json']==tools['MANIFEST'] and
            all(frozen[k]==ref[k] for k in ('base','candidate','m210')) and
            all(manifest['archive-'+f]==files[f] for f in ('history.json','suites.json')),
            'preview manifest or timing reference changed')
    release=amd.checksums(amd.TRUSTED)
    if dlls is None:
        # The two source text files can legitimately use different line endings.
        require(summary['exit_code']==0 and summary['reference_hash']==manifest['RTX3070.json'] and
                all(summary[k]==ref[k] for k in ('candidate','m210')) and
                {k.casefold():v for k,v in summary['archives'].items()}==release,
                'different release archives or reference')
        return
    control=summary['control']
    tag=control['label']
    base={'m210':'m210','preview-89cc79b':'candidate'}[tag]
    candidate='local-'+tools['fingerprint'](dlls)[:16]
    require(summary['release_manifest']==tools['MANIFEST'] and
            summary['requested_control']==('m210' if base=='m210' else '89cc79b') and
            summary['release_archive']==release[(amd.PREFIX+'performance.zip').casefold()] and
            control['revision']==ref[base] and summary['local_build']['label']==candidate and
            control['dll_sha256']=={k:files[base+'/'+k] for k in dlls},'different measurement inputs')
    pair={t+'/'+k:files['candidate/'+k] for t in (tag,candidate) for k in tools['PROGRAMS']}
    pair.update({tag+'/'+k:v for k,v in control['dll_sha256'].items()})
    pair.update({candidate+'/'+k:v for k,v in dlls.items()})
    require(summary['pair_sha256']==pair,'staged measurement files changed')

def check_runtimes(summary,manifest,read,info):
    labels={'current':summary['runtime'],'baseline':summary['baseline']}
    cores=summary['runtimes']
    require(set(cores)==set(labels),'runtime list')
    comparison='single' if labels['baseline'] is None else (
        'same-core' if labels['baseline']==labels['current'] else 'different-core')
    require(summary['comparison']==comparison,'CCD library comparison')
    info['comparison']=comparison
    info['strict_exit']={}
    for key,sha in labels.items():
        entry=cores[key]
        source=key+'-rebuild.json'
        if key=='baseline' and sha is None:
            require(entry is None and source not in manifest,'unexpected baseline record')
            continue
        dlls=entry['dlls']
        require(set(dlls)=={'PhysX_64.dll','PhysXCommon_64.dll','PhysXCooking_64.dll','PhysXFoundation_64.dll'}
                and all(re.fullmatch(r'[0-9a-f]{64}',v) for v in dlls.values())
                and dlls['PhysX_64.dll']==sha,'runtime identities '+key)
        require(entry['rebuild_sha256']==manifest.get(source),'unbound build '+key)
        if source in manifest:
            build=read(source)
            require(build['complete'] and build['native_dll_sha256']==dlls and
                    build['exit']==entry['strict_exit'],'runtime differs from strict build '+key)
        else:
            require(entry['strict_exit'] is None,'strict status without build '+key)
        info['strict_exit'][key]=entry['strict_exit']

def check_special(name,lines,raw):
    csv={'Neighbor':('ParticleNeighborTile',464),'Density':('ParticleDensityLocal',2506),
         'Projection':('ParticleProjectionLocal',2528),'Normal':('ParticleNormalRegression',54),
         'Shell':('SurfaceShellOrder',120),'GroupContact':('SurfaceGroupContact',232)}
    if name in csv:
        stem,count=csv[name]
        rows=raw(name+'/'+stem+'.csv').decode('utf-8-sig').splitlines()
        require(len(rows)==count+1 and all(rows),'incomplete CSV '+name)
    markers={'Neighbor':'PASS neighbor cases=464','Density':'PASS density cases=2506',
             'Projection':'PASS projection cases=2528',
             'Normal':'PROBE rows=54 stale=0 status=0 finite_changes=0 unexpected=0',
             'Inspection':'PASS scene inspection','Batch':'PASS scene batch','Reuse':'PASS scene buffer reuse',
             'Timeline':'PASS borrowed timeline and scene teardown',
             'Materials':'PASS independent Vulkan scene and material lifetimes'}
    if name in markers:require(markers[name] in lines,'missing completion '+name)
    if name=='External':
        require(any(re.fullmatch(r'PASS external allocator, tokens=(\d+) released=\1, wait recovery, ring=128, timestampBits=\d+',s)
                    for s in lines),'incomplete allocator recovery')
    if name=='GroupContact':
        require(all(f'rollback,{n},{mode},{value}' in lines for mode in (0,1) for n,value in ((15,4),(24,5))),
                'missing contact recovery')
    if name=='Shell':
        require(any(re.fullmatch(r'cases=120 words=4204544 max=\S+',s) and
                    0<=float(s.split('=')[-1])<1e-5 for s in lines),'incomplete shell validation')

def check_compute(summary,manifest,raw,info):
    def lines(name):
        return raw(name).decode('utf-8-sig').splitlines()
    def source(step,stem,label,sha):
        expected='Runtime '+label+' PhysX_64.dll SHA256 '+sha.upper()
        require(lines(step+'.log').count(expected)==1,'DLL identity '+step+' '+label)
        body=lines(step+'/'+stem+'-'+label+'.log')
        require([s for s in body if s.startswith('Regression GPU ')]==summary['steps'][step]['gpu'],
                'GPU identity '+step+' '+label)
        return body
    body=source('Intervals','ComputeIntervals','current',summary['runtime'])
    skipped=body.count('SKIP timestamp wrap because this queue has no timestamp bits')
    observed=sum(bool(re.fullmatch(r'Timestamp bits=\d+ samples=\d+ gpuNs=\d+',s)) for s in body)
    require(skipped+observed==1 and body.count('PASS compute interval API')==1 and
            summary['steps']['Intervals']['timestamp_wrap_skipped']==bool(skipped),'timestamp record')
    info['timestamp_wrap_skipped']=bool(skipped)
    labels={'current':summary['runtime']}
    if summary['baseline']:labels['baseline']=summary['baseline']
    traces=summary['steps']['Ccd']['runtimes']
    require(traces.keys()==labels.keys(),'CCD runtime set')
    expected=[(a,b,str(i)) for a in ('pgs','tgs') for b in
              ('steady','dt','velocity','queued','offsets','hybrid','reinsert') for i in range(14)]
    for label,sha in labels.items():
        body=source('Ccd','DirectCcdReuse',label,sha)
        samples=[re.match(r'solver=(\w+) case=(\w+) frame=(\d+) ',s) for s in body if s.startswith('solver=')]
        require(all(samples) and [s.groups() for s in samples]==expected and
                body.count('PASS CCD reuse samples=196 bytes=51744')==1,'incomplete CCD run '+label)
        trace='Ccd/DirectCcdReuse-'+label+'.raw'
        require(len(raw(trace))==51744 and manifest[trace]==traces['current']['raw_sha256'] and
                traces[label]==dict(runtime=sha,gpu=summary['steps']['Ccd']['gpu'][0],samples=196,
                                    bytes=51744,raw_sha256=manifest[trace]),'CCD trace '+label)
    info['ccd_libraries']=len(labels)

def check_runner_command(group,step,settings,runs,raw):
    command=step['command']
    require(len(command)>5 and PureWindowsPath(command[4]).name=='Run.py','unexpected runner '+group)
    options={}
    key=None
    for token in command[5:]:
        if token.startswith('--'):
            key=token[2:]
            require(key not in options,'duplicate argument '+group)
            options[key]=[]
        else:
            require(key is not None,'missing argument name '+group)
            options[key].append(token)
    expected={k:[str(settings[k])] for k in ('root','out','device','warmup','frames','rounds','mode')}
    expected.update(cases=settings['cases'],backends=settings['backends'])
    require(options==expected,'command disagrees with measured schedule '+group)
    lines=raw(group+'.log').decode('utf-8-sig').splitlines()
    require(lines==[r['log'][:-4]+' '+str(round(r['metrics']['mean_us'],2)) for r in runs],
            'incomplete or inconsistent runner log '+group)

class Entry:
    """Read-only view for local tools. Paths are always resolved inside the ZIP."""
    def __init__(self,raw,name=''):
        self.raw,self.name=raw,name
    def __truediv__(self,child):
        return Entry(self.raw,self.name+'/'+child if self.name else child)
    def read_bytes(self):
        return self.raw(self.name)
    def read_text(self,encoding):
        return self.read_bytes().decode(encoding)
    def open(self,mode):
        require(mode=='rb','archive access must be read-only')
        return io.BytesIO(self.read_bytes())

def check_pairs(group,raw,labels,reported):
    # Give the trusted, local Assess.py a read-only view of ZIP entries. Its
    # original pairing, confidence intervals and decision thresholds apply.
    assess=Path(__file__).resolve().parents[1]/'physx/tests/vulkan/perf/Assess.py'
    calculated=runpy.run_path(str(assess))['analyze'](Entry(raw,group),*labels)
    require(isinstance(reported,dict) and set(reported)==set(calculated),'missing paired cases '+group)
    for case,values in calculated.items():
        actual=reported[case]
        require(set(actual)==set(values),'paired fields '+case)
        for key,value in values.items():
            if not isinstance(value,dict):
                require(actual[key]==value,'paired '+key+' '+case)
                continue
            saved=actual[key]
            require(set(saved)==set(value),'paired metric '+case+' '+key)
            for field,x in value.items():
                # Allow libm rounding only in derived log/exp estimates. Pairs,
                # medians, labels, decisions and physics outputs remain exact.
                if field in ('ratio','lo','hi'):
                    match=math.isclose(saved[field],x,rel_tol=1e-12)
                else:
                    match=saved[field]==([list(p) for p in x] if field=='pairs' else x)
                require(match,'paired '+case+' '+key+' '+field)
    return len(calculated)

def check_holdouts(summary,manifest,read,raw,identities,gpu,info):
    tools=runpy.run_path(str(Path(__file__).with_name('HoldoutResults.py')))
    build=read('rebuild.json')
    require(summary['local_build']['rebuild_sha256']==manifest['rebuild.json'] and
            summary['strict']['exit']==build['exit'] and build['complete'] and
            build['native_dll_sha256']==summary['local_build']['dll_sha256'],'holdout build binding')
    devices=build['native_devices'] if build.get('requested_replay_device') is None else build['device_gpus']
    require(summary['same_device_as_strict']==(devices==['Regression GPU '+gpu]),'inconsistent strict GPU')
    plan={
        'steady54':(48,64,'stack:8701 animstack:8701 stack:32749:tgs animstack:32749:tgs'),
        'rigid47':(12,64,'stack:12289 animstack:12289 stack:24577:tgs animstack:24577:tgs'),
        'mixed48':(12,64,'stack:16403 animstack:16403 stack:30107:tgs animstack:30107:tgs'),
        'flow52':(12,64,'fluid:65533 fluid:91757 granular:131101'),
        'sdf47':(12,48,'sdf:13 sdf:47:tgs dual:13 dual:47:tgs')}
    groups=summary['plan']
    require(groups and set(groups)<=plan.keys() and len(groups)==len(set(groups)) and
            set(groups)==set(summary['groups']),'missing groups')
    require(summary['mode'] in ('time','check'),'unexpected holdout mode')
    commands=summary['commands']
    require(not summary['errors'] and set(commands)=={'verify-kit','probe',*groups} and
            all(v['exit']==0 for v in commands.values()),'incomplete or failed holdout commands')
    verify=commands['verify-kit']['command']
    require(len(verify)>=2 and PureWindowsPath(verify[-2]).name=='Offline54.py' and
            verify[-1]=='--verify-only' and raw('verify-kit.log').decode('utf-8-sig').splitlines()==
            ['Verified '+summary['control']+' '+str(sorted(plan))],'holdout verification log')
    clients=runpy.run_path(str(Path(__file__).resolve().parents[1]/'physx/tests/vulkan/perf/Run.py'))['CLIENTS']
    info['check_runs']=0
    info['paired_cases']=0
    info['same_device_as_strict']=summary['same_device_as_strict']
    info['holdout_differences']={k:len(v['differences']) for k,v in summary['groups'].items()}
    changed=any(info['holdout_differences'].values()) or not info['same_device_as_strict']
    expected=10 if summary['strict']['exit'] else (11 if changed else 0)
    require(summary['exit_code']==expected,'inconsistent holdout verdict')
    for group in ['probe',*groups]:
        probe=group=='probe'
        name=groups[0] if probe else group
        warm,frames,names=plan[name]
        cases=names.split()
        labels=['preview-89cc79b','rebuilt']
        if probe:
            cases=cases[:1]
            labels=labels[:1]
        mode='time' if probe else summary['mode']
        rounds=1 if probe or mode=='check' else 6
        doc=read(group+'/result.json')
        cfg=doc['settings']
        require(doc['passed'] and cfg['device']==summary['requested_device'] and
                (cfg['warmup'],cfg['frames'],cfg['rounds'],cfg['cases'],cfg['mode'],cfg['backends'])==
                (warm,frames,rounds,cases,mode,labels),'wrong holdout schedule '+group)
        hashes={k:v for k,v in summary['staged'][name].items() if k.split('/')[0] in labels}
        if not probe:
            for dll,digest in build['native_dll_sha256'].items():
                require(hashes['rebuilt/'+dll]==digest,'different built DLL '+group)
            for k,h in hashes.items():
                if k.startswith('rebuilt/') and not k.endswith('.dll'):
                    require(hashes[k.replace('rebuilt/','preview-89cc79b/')]==h,'different client '+group)
        require({k.replace('\\','/'):v for k,v in doc['sha256'].items()}==hashes,'different runtime '+group)
        order=[(case,i,b) for case in cases for i in range(rounds) for b in (labels[::-1] if i%2 else labels)]
        require(len(order)==len(doc['runs']),'incomplete holdout group')
        if not probe:
            counts=summary['groups'][name]
            require(counts['cases']==len(cases) and counts['processes']==len(order),'incorrect group counts')
        observed={}
        for row,(case,i,b) in zip(doc['runs'],order):
            file=group+'/'+row['log']
            scene,n,*tail=case.split(':')
            solver=(tail or ['pgs'])[0]
            require((row['scene'],row['count'],row['solver'],row['round'],row['backend'])==
                    (scene,int(n),solver,i,b),'run order '+file)
            require(row['log']==f'{scene}-{n}-{solver}-{i}-{b}.log' and len(row['cmd'])==9 and
                    PureWindowsPath(row['cmd'][0])==PureWindowsPath(cfg['root'])/b/clients[scene] and
                    row['cmd'][1:7]==[scene,n,str(warm),str(frames),solver,mode],'holdout input '+file)
            require(row['passed'] and row['exit']==0 and manifest[file]==row['sha256'] and
                    row['device'].strip()==gpu and identities(file)==['Regression GPU '+gpu] and
                    row['cmd'][-2:]==['--device',str(cfg['device'])],file)
            if not probe:
                info['timing_runs' if mode=='time' else 'check_runs']+=1
            observed.setdefault((case,i),{})[b]=tools['evidence'](name,raw(file),row,cfg)
        check_runner_command(group,commands[group],cfg,doc['runs'],raw)
        if not probe:
            require(tools['compare'](observed)==summary['groups'][group]['differences'],
                    'holdout differences disagree with raw logs '+group)
            if mode=='time':
                info['paired_cases']+=check_pairs(group,raw,labels,counts.get('paired'))
            else:
                require('paired' not in counts,'check-only group has timing claims '+group)

def measurement_metrics(saved,parsed):
    if saved==parsed:return True
    # Python 3.10 takes sqrt of a rounded variance. Newer pstdev can differ
    # by one representable value. This exception applies only to positive SD.
    a,b=saved.get('sd_us'),parsed['sd_us']
    return (isinstance(a,(int,float)) and 0<a<math.inf and b>0 and math.nextafter(b,a)==a
            and {**saved,'sd_us':b}==parsed)

def check_measurement_batch(group,cases,warm,frames,rounds,labels,summary,manifest,read,raw,runner):
    """Validate the actual Run.py invocation and each uninstrumented process."""
    doc=read(group+'/result.json')
    cfg=doc['settings']
    device=summary['requested_device']
    require(doc['passed'] and cfg['mode']=='time' and not cfg['verify_only'] and not cfg['monitor'] and
            (cfg['warmup'],cfg['frames'],cfg['rounds'],cfg['cases'],cfg['backends'],cfg['device'])==
            (warm,frames,rounds,cases,labels,device),'incorrect measurement schedule '+group)
    folder=PureWindowsPath(cfg['out'])
    root=PureWindowsPath(cfg['root'])
    require(folder.name==group and root==folder.parent/'runtime'/'pair','different staging root '+group)
    hashes={k:h for k,h in summary['pair_sha256'].items() if k.split('/')[0] in labels}
    require(len(doc['sha256'])==len(hashes) and
            {PureWindowsPath(k).as_posix():v for k,v in doc['sha256'].items()}==hashes,
            'measured different runtime '+group)
    order=[(case,i,b) for case in cases for i in range(rounds) for b in (labels[::-1] if i%2 else labels)]
    require(len(doc['runs'])==len(order),'incomplete measurement '+group)
    logs=set()
    for row,(case,i,b) in zip(doc['runs'],order):
        scene,n,*tail=case.split(':')
        solver=(tail or ['pgs'])[0]
        name=f'{scene}-{n}-{solver}-{i}-{b}.log'
        file=group+'/'+name
        require((row['scene'],row['count'],row['solver'],row['round'],row['backend'],row['log'])==
                (scene,int(n),solver,i,b,name),'measurement order '+file)
        cmd=row['cmd']
        require(len(cmd)==9 and PureWindowsPath(cmd[0])==root/b/runner['CLIENTS'][scene] and
                cmd[1:]==[scene,n,str(warm),str(frames),solver,'time','--device',str(device)],
                'measurement input '+file)
        require(row['passed'] and row['exit']==0 and row['sha256']==manifest[file] and
                row['device']==summary['actual_gpu'],'measurement identity '+file)
        parsed=runner['parse'](raw(file),frames,False,'time')
        require(row['device']==parsed['device'] and row['state']==parsed['state'] and
                measurement_metrics(row['metrics'],parsed['metrics']),'measurement log disagrees '+file)
        logs.add(file)
    require(logs=={p for p in manifest if p.startswith(group+'/') and p.endswith('.log')},
            'unexpected measurement logs '+group)
    check_runner_command(group,summary['commands'][group],cfg,doc['runs'],raw)
    require(read(group+'/summary.json')==runner['summarize'](doc,{}),'measurement summary '+group)
    return cfg

def check_measurements(summary,manifest,read,raw,gpu,info):
    """Check the local MeasureBuild quick/full protocol without running any client."""
    tools=runpy.run_path(str(Path(__file__).with_name('MeasureBuild.py')))
    runner=runpy.run_path(str(Path(__file__).resolve().parents[1]/'physx/tests/vulkan/perf/Run.py'))
    ref=read_reference('amd/RTX3070.json')
    require(read('RTX3070.json')==ref and summary['reference_gpu']==ref['device'] and
            not summary['release_build'] and not summary['errors'] and summary['timing_complete'],
            'incomplete local measurements or different reference')
    quick=summary['mode']=='quick'
    plan=tools['amd'].groups(ref,Entry(lambda name:raw('archive-'+name)),quick)
    commands=summary['commands']
    expected_commands={'verify-performance','probe'}
    for group,_,_,rounds in plan:
        expected_commands.add(group)
        if rounds>1:expected_commands.add(group+'-paired')
    require(set(commands)==expected_commands and all(row['exit']==0 for row in commands.values()),
            'missing or failed measurement commands')
    verify=commands['verify-performance']['command']
    require(len(verify)>=2 and PureWindowsPath(verify[-2]).name=='Run.py' and verify[-1]=='--verify-only'
            and raw('verify-performance.log').decode('utf-8-sig').splitlines()==['Performance kit verified'],
            'measurement preflight command')
    build=read('rebuild.json')
    dlls=build['native_dll_sha256']
    check_release(summary,manifest,read,ref,tools,dlls)
    require(summary['local_build']['identical_to_control']==(dlls==summary['control']['dll_sha256']),
            'control identity')
    labels=[summary['control']['label'],summary['local_build']['label']]
    args=summary,manifest,read,raw,runner
    probe=check_measurement_batch('probe',['stack:1000'],0,1,1,labels[:1],*args)
    info['paired_cases']=0
    results={}
    for (group,warm,frames,rounds),cases in plan.items():
        cfg=check_measurement_batch(group,cases,warm,frames,rounds,labels,*args)
        require(cfg['root']==probe['root'],'measurement root changed '+group)
        rows=tools['inspect'](Entry(raw,group),cases,rounds,warm,frames,summary['requested_device'],
                              *labels,summary,ref)
        if rounds>1:
            key=group+'-paired'
            cmd=commands[key]['command']
            require(len(cmd)==10 and PureWindowsPath(cmd[4]).name=='Assess.py' and
                    cmd[5:]==[cfg['out'],'--base',labels[0],'--test',labels[1]],'pairing command '+group)
            report=read(key+'.log')
            require(set(report)=={cfg['out']},'pairing output '+group)
            paired=report[cfg['out']]
            info['paired_cases']+=check_pairs(group,raw,labels,paired)
            for case,row in rows.items():
                row['paired']=paired[case]
        results.update(rows)
        info['timing_runs']+=len(cases)*rounds*len(labels)
    require(results==summary['timing'],'local timing, paired estimates or STATE changes disagree')
    changes=[k for k,v in results.items() if v['requires_review']]
    replay=build.get('requested_replay_device') is not None
    devices=build['device_gpus' if replay else 'native_devices']
    same=devices==['Regression GPU '+gpu]
    strict=summary['strict']
    require(summary['state_differences']==changes and summary['same_device_as_strict']==same and
            summary['requires_review']==(summary['exit_code']!=0) and
            strict['native_mismatch_warnings']==build['native_mismatch_warnings'] and
            all(not r['missing_output'] and not r['validation_markers'] for r in build['native_logs'].values()),
            'local strict or STATE summary disagrees')
    if replay:
        result=read('strict-device-result.json')
        require(strict['failed']==sorted(k for k,row in result['steps'].items() if not row['passed']) and
                strict['regression_passed']==result['regression_passed'],'local replay verdict')
    check_preflight_build(summary,manifest,read,raw,ref,tools,differences=bool(changes) or not same)
    info.update(measured_cases=len(results),state_differences=changes,same_device_as_strict=same,
                strict_exit=build['exit'],strict_device_source='replay' if replay else 'native')

def check(archive):
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        require(len(set(name.casefold() for name in names))==len(names),'duplicate ZIP member')
        require(all('\\' not in s and ':' not in s and all(p not in ('','.','..') and p==p.rstrip('. ')
                    for p in s.split('/')) for s in names),'unexpected member path')
        def read(name):return json.loads(z.read(name),object_pairs_hook=unique)
        key='result-sha256.json'
        manifest=read(key)
        require(set(manifest)==set(names)-{key},'member list differs from result-sha256.json')
        for file,value in manifest.items():
            h=hashlib.sha256()
            with z.open(file) as stream:
                for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
            require(h.hexdigest()==value,'bad hash '+file)
        summary=read('summary.json')
        code=summary['exit_code']
        require(summary['passed']==(code==0),'contradictory original exit')
        local='commands' in summary
        commands=summary['commands' if local else 'steps']
        for k,v in commands.items():
            require(manifest.get(k+'.log')==v['log_sha256' if local else 'sha256'],'step log mismatch '+k)
        # Incomplete and failed archives can still have a complete file manifest.
        # Never report them as a successful validation or performance capture.
        info=dict(mode=summary['mode'],original_exit=code,original_passed=summary['passed'],
                  manifest_entries=len(manifest),manifest_verified=True,local=local,
                  timing_runs=0,strict_logs=0,missing_evidence=[])
        if summary['mode']=='integration':
            names='Neighbor Density Projection Normal Shell GroupContact External Inspection Batch Reuse Timeline Materials Intervals Ccd'.split()
            require(not local and summary['complete'] and set(commands)==set(names),'special test set')
            check_runtimes(summary,manifest,read,info)
            require(summary['sha256']=={n:v for n,v in manifest.items() if n!='summary.json'},'special log set')
            require(all(v['passed'] for v in commands.values())==summary['passed'],'inconsistent special result')
            if not code:
                require(all(v['exit']==0 and not v['markers'] and len(v['gpu'])==1 for v in commands.values())
                        and len({v['gpu'][0] for v in commands.values()})==1,'special device or exit')
                for name,step in commands.items():
                    logs=[n for n in manifest if n==name+'.log' or
                          (n.startswith(name+'/') and n.count('/')==1 and n.lower().endswith('.log'))]
                    lines=[line for f in logs for line in z.read(f).decode('utf-8-sig','replace').splitlines()]
                    require({s for s in lines if s.startswith('Regression GPU vendor=')}==set(step['gpu']),
                            'special GPU mismatch '+name)
                    require(not any(re.search(r'VUID-|SYNC-HAZARD|UNASSIGNED-|Validation (Error|Warning)',s,re.I)
                                    for s in lines),'validation marker '+name)
                    check_special(name,lines,z.read)
                check_compute(summary,manifest,z.read,info)
            info['integration_checks']=len(commands)
            return info
        if code in (12,13):
            info['missing_evidence'].append('collection did not finish successfully; inspect original status')
            return info
        ref=read('RTX3070.json')
        require(len(set(ref['steps']))==179,'strict reference count')
        if summary['mode']=='verify':
            check_preflight(summary,manifest,read,z.read,ref,info)
        if summary['mode']!='verify':
            gpu=summary['actual_gpu'].strip()
            m=re.fullmatch(r'vendor=[0-9a-f]{4,8} device=[0-9a-f]{4,8} driver=[0-9a-f]{8} api=[0-9a-f]{8} uuid=([0-9a-f]{32}) name=.+',gpu)
            require(m and (not summary['require_amd'] or gpu.startswith('vendor=1002 ')),'GPU identity')
            require(not summary.get('expected_uuid') or m[1]==summary['expected_uuid'],'GPU UUID changed')
            info['actual_gpu']=gpu
            def identities(name):
                return [s.rstrip() for s in z.read(name).decode('utf-8-sig','replace').splitlines()
                        if s.startswith('Regression GPU ')]
            plan={k:r for k,r in ref['timing'].items() if summary['mode'] in ('performance','full') or
                  (summary['mode']=='quick' and k.split('/')[:3] in (['solid','8','pgs'],['directcached','50000','pgs']))}
            if local and summary.get('suite')=='holdouts19':
                check_holdouts(summary,manifest,read,z.read,identities,gpu,info)
                suites=set()
            elif local and summary['mode'] in ('quick','full'):
                check_measurements(summary,manifest,read,z.read,gpu,info)
                suites=set()
            else:
                require(set(plan)==set(summary['timing']),'missing or extra timing cases')
                suites={'probe'}|{r['suite'] for r in plan.values()}
            for suite in suites:
                doc=read(suite+'/result.json')
                cfg=doc['settings']
                require(doc['passed'] and cfg['device']==summary['requested_device'],'unexpected schedule device')
                expected={k for k,v in plan.items() if v['suite']==suite}
                if suite=='probe':expected={'stack/1000/pgs/0/1'}
                backends=[summary['control']['label'],summary['local_build']['label']] if local else ['m210','candidate']
                if suite=='probe':backends=[backends[0] if local else backends[1]]
                require(cfg['backends']==backends and cfg['mode']=='time','wrong backends or mode')
                needed={(k,b,i) for k in expected for b in backends for i in
                        range(1 if suite=='probe' or summary['mode']=='quick' else plan[k]['rounds'])}
                for row in doc['runs']:
                    case='/'.join(map(str,(row['scene'],row['count'],row['solver'],cfg['warmup'],cfg['frames'])))
                    label=case,row['backend'],row['round']
                    require(label in needed,'duplicate or unexpected run '+repr(label))
                    needed.remove(label)
                    file=suite+'/'+row['log']
                    require(row['passed'] and row['exit']==0 and manifest[file]==row['sha256'],file)
                    require(row['device'].strip()==gpu and identities(file)==['Regression GPU '+gpu] and
                            row['cmd'][-2:]==['--device',str(cfg['device'])],'different device '+file)
                    if suite!='probe':info['timing_runs']+=1
                require(not needed,'missing timing runs '+suite)
            if not local and summary['mode'] in ('validation','full'):
                choices=[n for n in names if re.fullmatch(r'runtime/validation/results-[^/]+/result.json',n)]
                require(len(choices)==1,'no unique strict result.json')
                result=read(choices[0])
                root=choices[0].removesuffix('result.json')
                require(set(result['steps'])==set(ref['steps']) and result['candidate']==ref['candidate'] and
                        result['requested_device']==summary['requested_device'],'incomplete or different strict evidence')
                for label,row in result['steps'].items():
                    found=identities(root+label+'.log')
                    require(found==[s.strip() for s in row['devices']]==([] if label=='compare' else ['Regression GPU '+gpu]),
                            'inconsistent strict GPU '+label)
                    info['strict_logs']+=1
                for file in ('bp.trace','scene.trace','scene.trace.direct','particle-scene-v4.trace'):
                    if root+file not in manifest:info['missing_evidence'].append(file)
        if local:
            build=read('rebuild.json')
            for name,hashes in [('native',{k:v['sha256'] for k,v in build['native_logs'].items()}),
                                ('replay',build.get('device_log_sha256'))]:
                if name=='replay' and build.get('requested_replay_device') is None:continue
                if hashes is None or set(hashes)!=set(ref['steps']):
                    info['missing_evidence'].append(name+' logs not bound at rebuild')
                    continue
                if any(manifest.get('strict/'+name+'/'+k+'.log')!=h for k,h in hashes.items()):
                    info['missing_evidence'].append(name+' raw build logs absent or changed')
                else:info['strict_logs']+=len(hashes)
        return info

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    try:
        report=check(parser.parse_args().archive)
        print(json.dumps(report,ensure_ascii=False,indent=2))
        sys.exit(2 if report['missing_evidence'] else report['original_exit'])
    except (ValueError,KeyError,OSError,zipfile.BadZipFile,TypeError) as error:
        print('Return archive error:',error,file=sys.stderr)
        sys.exit(2)
