# SPDX-License-Identifier: Apache-2.0
"""Read-only return-archive integrity check. Never launches a client or changes a test verdict."""
import argparse,hashlib,json,re,sys,zipfile
from pathlib import Path

def require(ok,msg):
    if not ok:raise ValueError(str(msg))

def unique(pairs):
    result={}
    for k,v in pairs:
        require(k not in result,'duplicate JSON key '+k)
        result[k]=v
    return result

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
        if code in (12,13):
            info['missing_evidence'].append('collection did not finish successfully; inspect original status')
            return info
        ref=read('RTX3070.json')
        require(len(set(ref['steps']))==179,'strict reference count')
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
