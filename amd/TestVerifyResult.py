# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for verify-mode return ZIPs. Run with python -IB amd/TestVerifyResult.py."""
import hashlib
import io
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch
import zipfile

HERE=Path(__file__).resolve().parent
CHECK=runpy.run_path(str(HERE/'VerifyResult.py'))['check']
TOOLS=runpy.run_path(str(HERE/'MeasureBuild.py'))
AMD=TOOLS['amd']
REF=AMD.read(AMD.REFERENCE)
GPU='Regression GPU vendor=1002 device=0001 driver=00000001 api=00000001 uuid='+'1'*32+' name=test'

def encode(value):
    return json.dumps(value).encode('utf8')

def sha(data):
    return hashlib.sha256(data).hexdigest()

def archive(files,summary):
    # Regenerate the outer manifest after each change. Semantic checks must
    # catch inconsistent evidence even if all ZIP member digests match.
    members={**files,'summary.json':encode(summary)}
    members['result-sha256.json']=encode({k:sha(v) for k,v in members.items()})
    data=io.BytesIO()
    with zipfile.ZipFile(data,'w') as z:
        for name,value in members.items():
            z.writestr(name,value)
    data.seek(0)
    return data

class VerifyOnly(unittest.TestCase):
    def setUp(self):
        self.files={'RTX3070.json':AMD.REFERENCE.read_bytes()}
        self.summary=dict(mode='verify',exit_code=0,passed=True,errors=[])

    def command(self,step,script,message):
        log=(message+'\r\n').encode()
        self.files[step+'.log']=log
        local='commands' in self.summary
        row=dict(exit=0,command=['python','-IB','-X','utf8','kit\\'+script,'--verify-only'])
        row['log_sha256' if local else 'sha256']=sha(log)
        self.summary['commands' if local else 'steps'][step]=row

    def preview(self):
        s=self.summary
        s.update(steps={},reference_hash=sha(self.files['RTX3070.json']),candidate=REF['candidate'],
                 m210=REF['m210'],archives=AMD.checksums(AMD.TRUSTED))
        self.command('verify-performance','Run.py','Performance kit verified')
        self.command('verify-validation','Validate.py','Validated package hashes for '+REF['candidate'])
        mock={k:REF[k] for k in ('base','candidate','m210')}
        mock['sha256']={}
        for name in ('history.json','suites.json'):
            self.files['archive-'+name]=b'{}'
            mock['sha256'][name]=sha(b'{}')
        self.files['archive-performance.json']=encode(mock)
        # Only the fixture's small performance manifest replaces the release
        # pin. The archive never supplies this trusted value to production.
        trusted={**TOOLS,'MANIFEST':sha(self.files['archive-performance.json'])}
        mock_pin=patch.object(runpy,'run_path',return_value=trusted)
        mock_pin.start()
        self.addCleanup(mock_pin.stop)

    def local(self,rc=1):
        hashes={k:sha(k.encode()) for k in AMD.DLLS}
        native={}
        for label in REF['steps']:
            ids=[] if label=='compare' else [GPU]
            raw=('\n'.join(ids)+'\n').encode()
            self.files['strict/native/'+label+'.log']=raw
            native[label]=dict(sha256=sha(raw),devices=ids)
        self.files['strict/run.log']=b'completed'
        self.files['strict/run.exit.txt']=str(rc).encode()
        steps={'run':dict(sha256=sha(b'completed'),exit=rc)}
        build=dict(complete=True,exit=rc,log_count=len(native),native_logs=native,native_devices=[GPU],
                   errors=[],native_incomplete=[],references_verified=264,native_dll_sha256=hashes,
                   reference_manifest=TOOLS['fingerprint'](AMD.read(AMD.TRUSTED.with_name('references.json'))),
                   steps=steps)
        self.files['rebuild.json']=encode(build)
        local=dict(id='local-sha256-'+TOOLS['fingerprint'](hashes),dll_sha256=hashes,
                   rebuild_sha256=sha(self.files['rebuild.json']))
        self.summary.update(commands={},local_build=local,exit_code=10 if rc else 0,passed=not rc,
                            strict=dict(exit=rc,native_devices=[GPU],exits={'run':rc}))
        return hashes

    def holdouts(self,rc=1):
        hashes=self.local(rc)
        release=AMD.checksums(AMD.TRUSTED.with_name('HOLDOUTS.sha256'))
        files={tag+'/'+k:v for tag in ('preview-89cc79b','rebuilt')
               for k,v in {**hashes,'FluidBench.exe':sha(b'client')}.items()}
        self.summary.update(archive=release[(AMD.PREFIX+'holdouts.zip').casefold()],plan=['flow52'],
                            suite='holdouts19',control=REF['candidate'],staged={'flow52':files},groups={})
        self.command('verify-kit','Offline54.py','Verified '+REF['candidate']+
                     " ['flow52', 'mixed48', 'rigid47', 'sdf47', 'steady54']")

    def check(self):
        return CHECK(archive(self.files,self.summary))

    def test_empty_success_record(self):
        self.summary['steps']={}
        with self.assertRaisesRegex(ValueError,'verification commands'):
            self.check()

    def test_preview_without_device(self):
        self.preview()
        report=self.check()
        self.assertFalse(report['gpu_tested'])
        self.assertEqual((report['original_exit'],report['strict_logs'],report['timing_runs']),(0,0,0))
        self.assertEqual(report['missing_evidence'],[])

    def test_failed_child_with_green_summary(self):
        self.preview()
        self.summary['steps']['verify-performance']['exit']=1
        with self.assertRaisesRegex(ValueError,'incomplete verification'):
            self.check()

    def test_replaced_log_with_matching_digest(self):
        self.preview()
        self.command('verify-validation','Validate.py','aborted')
        with self.assertRaisesRegex(ValueError,'incomplete verification'):
            self.check()

    def test_replaced_release_archive(self):
        self.preview()
        self.summary['archives'].popitem()
        with self.assertRaisesRegex(ValueError,'release archives'):
            self.check()

    def test_replaced_history(self):
        self.preview()
        self.files['archive-history.json']=b'[]'
        with self.assertRaisesRegex(ValueError,'timing reference'):
            self.check()

    def test_local_measurement_staging(self):
        self.preview()
        dlls=self.local(0)
        s=self.summary
        del s['steps'],self.files['verify-validation.log']
        self.command('verify-performance','Run.py','Performance kit verified')
        frozen=json.loads(self.files['archive-performance.json'])
        candidate='local-'+TOOLS['fingerprint'](dlls)[:16]
        s['local_build']['label']=candidate
        pair={}
        for key in TOOLS['PROGRAMS']:
            pair['m210/'+key]=pair[candidate+'/'+key]=frozen['sha256']['candidate/'+key]=sha(key.encode())
        for key,value in dlls.items():
            pair['m210/'+key]=pair[candidate+'/'+key]=frozen['sha256']['m210/'+key]=value
        self.files['archive-performance.json']=encode(frozen)
        pin=sha(self.files['archive-performance.json'])
        runpy.run_path.return_value['MANIFEST']=pin
        s.update(requested_control='m210',release_manifest=pin,pair_sha256=pair,
                 release_archive=s['archives'][(AMD.PREFIX+'performance.zip').casefold()],
                 control=dict(label='m210',revision=REF['m210'],dll_sha256=dlls))
        self.assertEqual(self.check()['strict_logs'],179)
        pair[candidate+'/Animation.spv']=sha(b'changed')
        with self.assertRaisesRegex(ValueError,'measurement files'):
            self.check()

    def test_replay_attribution_and_legacy_missing_hashes(self):
        self.holdouts(0)
        s=self.summary
        build=json.loads(self.files['rebuild.json'])
        gpu=GPU.replace('1'*32,'2'*32)
        rows={}
        for key,record in build['native_logs'].items():
            text=self.files['strict/native/'+key+'.log'].replace(GPU.encode(),gpu.encode())
            self.files['strict/replay/'+key+'.log']=text
            rows[key]=dict(devices=[gpu] if record['devices'] else [],passed=True)
        for step in ('verify-local','device'):
            build['steps'][step]=dict(exit=0,sha256=sha(b'finished'))
            self.files['strict/'+step+'.exit.txt']=b'0'
            self.files['strict/'+step+'.log']=b'finished'
            s['strict']['exits'][step]=0
        s['strict']['replay_devices']=[gpu]
        build.update(requested_replay_device=1,local_candidate='local',device_gpus=[gpu],
                     device_regression_passed=True)
        result=dict(base=REF['base'],candidate='local',steps=rows,regression_passed=True,
                    same_device=True,requested_device=1)
        self.files['strict-device-result.json']=encode(result)
        def bind():
            self.files['rebuild.json']=encode(build)
            s['local_build']['rebuild_sha256']=sha(self.files['rebuild.json'])
        bind()
        self.assertIn('replay logs not bound at rebuild',self.check()['missing_evidence'])
        build.update(device_result_sha256=sha(encode(result)),
                     device_log_sha256={k:sha(self.files['strict/replay/'+k+'.log']) for k in rows})
        bind()
        self.assertEqual(self.check()['strict_logs'],358)
        s['strict']['replay_devices']=[GPU]
        with self.assertRaisesRegex(ValueError,'strict replay changed'):
            self.check()

    def test_retains_strict_failure(self):
        self.holdouts()
        report=self.check()
        self.assertEqual((report['original_exit'],report['strict_logs']),(10,179))
        self.assertEqual(report['staged_groups'],['flow52'])
        self.assertFalse(report['original_passed'])
        self.summary.update(passed=True,exit_code=0)
        with self.assertRaisesRegex(ValueError,'strict exit changed'):
            self.check()

    def test_missing_strict_log(self):
        self.holdouts(0)
        del self.files['strict/native/compare.log']
        self.assertTrue(self.check()['missing_evidence'])

    def test_different_staged_dll(self):
        self.holdouts(0)
        self.summary['staged']['flow52']['rebuilt/PhysX_64.dll']=sha(b'other build')
        with self.assertRaisesRegex(ValueError,'holdout runtime'):
            self.check()

    def test_no_gpu_claim_for_staging(self):
        self.holdouts(0)
        self.assertFalse(self.check()['gpu_tested'])
        self.summary['actual_gpu']=GPU
        with self.assertRaisesRegex(ValueError,'verify-only evidence'):
            self.check()

    def capture(self,mode='time'):
        self.holdouts(0)
        self.summary.update(mode=mode,requested_device=1,require_amd=True,
                            actual_gpu=GPU.removeprefix('Regression GPU '),same_device_as_strict=True)
        perf=HERE.parent/'physx/tests/vulkan/perf'
        parse=runpy.run_path(str(perf/'Run.py'))['parse']
        names=['fluid:65533','fluid:91757','granular:131101']
        root=r'D:\test\runtime\pairs\flow52'
        for group in ('probe','flow52'):
            probe=group=='probe'
            labels=['preview-89cc79b'] if probe else ['preview-89cc79b','rebuilt']
            cases=names[:1] if probe else names
            trial='time' if probe else mode
            rounds=1 if probe or trial=='check' else 6
            cfg=dict(root=root,out='D:\\test\\'+group,device=1,mode=trial,frames=64,warmup=12,
                     rounds=rounds,cases=cases,backends=labels)
            command=['python','-IB','-X','utf8',r'D:\source\Run.py']
            for k,v in cfg.items():
                command+=['--'+k,*(v if isinstance(v,list) else [str(v)])]
            files={k:v for k,v in self.summary['staged']['flow52'].items() if k.split('/')[0] in labels}
            doc=dict(settings=cfg,passed=True,sha256=files,runs=[])
            runner=[]
            for case in cases:
                scene,n=case.split(':')
                for i in range(rounds):
                    for backend in (labels[::-1] if i%2 else labels):
                        stem=f'{scene}-{n}-pgs-{i}-{backend}'
                        exe=root+'\\'+backend+'\\FluidBench.exe'
                        row=dict(scene=scene,count=int(n),solver='pgs',round=i,backend=backend,
                                 exit=0,passed=True,log=stem+'.log',
                                 cmd=[exe,scene,n,'12','64','pgs',trial,'--device','1'])
                        counters='' if trial=='time' else (
                            ' submissions=64 timed=64 gpu_us=5 wait_us=4 device_B=50 mapped_B=32')
                        values=[50+i+(j%7)+(3 if backend=='rebuilt' else 0) for j in range(64)]
                        text=(GPU+'\nMETRIC cpu_us=1 first_us=52'+counters+
                              '\nFRAMES '+' '.join(map(str,values))+
                              '\nSTATE particles='+n+' sigHi=3 sigLo=4 outside=0 meanNear=8 floorNear=1 crossPairs=2\n')
                        if trial=='check':text+='Released device_B=0 mapped_B=0\n'
                        log=text.encode()
                        self.files[group+'/'+row['log']]=log
                        row.update(sha256=sha(log),**parse(log,64,False,trial))
                        doc['runs'].append(row)
                        runner.append(stem+' '+str(round(row['metrics']['mean_us'],2)))
            self.files[group+'/result.json']=encode(doc)
            log=('\r\n'.join(runner)+'\r\n').encode()
            self.files[group+'.log']=log
            self.summary['commands'][group]=dict(command=command,exit=0,log_sha256=sha(log))
        result=dict(cases=3,processes=3*rounds*2,differences=[])
        if mode=='time':
            analyze=runpy.run_path(str(perf/'Assess.py'))['analyze']
            with zipfile.ZipFile(archive(self.files,self.summary)) as z:
                result['paired']=json.loads(encode(analyze(zipfile.Path(z,'flow52/'),*labels)))
        self.summary['groups']['flow52']=result
        return result

    def test_time_recomputed_all_metrics(self):
        stats=self.capture()['paired']
        result=self.check()
        self.assertEqual((result['paired_cases'],result['timing_runs']),(3,36))
        first=stats['fluid/65533/pgs/12/64']
        for metric,field in [('mean_us','pairs'),('p50_us','reference'),('p95_us','lo'),('p99_us','ratio')]:
            with self.subTest(metric=metric),patch.dict(first[metric],{field:0}):
                with self.assertRaisesRegex(ValueError,'paired '):
                    self.check()
        first['decision']='faster'
        with self.assertRaisesRegex(ValueError,'paired decision'):
            self.check()
        del self.summary['groups']['flow52']['paired']
        with self.assertRaisesRegex(ValueError,'missing paired cases'):
            self.check()

    def test_holdout_commands_and_runner_logs(self):
        self.capture('check')
        result=self.check()
        self.assertEqual((result['paired_cases'],result['check_runs'],result['timing_runs']),(0,6,0))
        for key,cmd in self.summary['commands'].items():
            with self.subTest(key=key),patch.dict(cmd,exit=1):
                with self.assertRaisesRegex(ValueError,'failed holdout commands'):
                    self.check()
            with patch.dict(self.files,{key+'.log':b''}),patch.dict(cmd,log_sha256=sha(b'')):
                with self.assertRaisesRegex(ValueError,'verification log|runner log'):
                    self.check()
        del self.summary['commands']['probe']
        with self.assertRaisesRegex(ValueError,'holdout commands'):
            self.check()

    def test_holdout_process_arguments(self):
        self.capture('check')
        doc=json.loads(self.files['flow52/result.json'])
        doc['runs'][0]['cmd'][3]='0'
        self.files['flow52/result.json']=encode(doc)
        with self.assertRaisesRegex(ValueError,'holdout input'):
            self.check()

class IntegrationEvidence(unittest.TestCase):
    def test_dll_coverage_and_self_comparison(self):
        check=runpy.run_path(str(HERE/'VerifyResult.py'))['check_runtimes']
        names=['PhysX_64.dll','PhysXCommon_64.dll','PhysXCooking_64.dll','PhysXFoundation_64.dll']
        dlls={name:hashlib.sha256(name.encode()).hexdigest() for name in names}
        core=dlls[names[0]]
        build=dict(complete=True,exit=1,native_dll_sha256=dict(dlls))
        digest=hashlib.sha256(encode(build)).hexdigest()
        manifest={'current-rebuild.json':digest}
        runtimes=dict(current=dict(dlls=dlls,strict_exit=1,rebuild_sha256=digest),
                      baseline=dict(dlls=dict(dlls),strict_exit=None,rebuild_sha256=None))
        data=dict(runtimes=runtimes,comparison='same-core',runtime=core,baseline=core)
        report={}
        check(data,manifest,lambda key:build,report)
        self.assertEqual(report['strict_exit'],{'current':1,'baseline':None})
        with self.assertRaisesRegex(ValueError,'library comparison'):
            check(dict(data,comparison='different-core'),manifest,lambda key:build,{})
        with self.assertRaisesRegex(ValueError,'unbound build'):
            check(data,{},lambda key:build,{})
        dlls[names[-1]]=core
        with self.assertRaisesRegex(ValueError,'differs from strict'):
            check(data,manifest,lambda key:build,{})

    def test_missing_completion(self):
        check=runpy.run_path(str(HERE/'VerifyResult.py'))['check_special']
        with self.assertRaisesRegex(ValueError,'missing completion'):
            check('Timeline',['Regression GPU vendor=test'],None)
        with self.assertRaisesRegex(ValueError,'incomplete CSV'):
            check('Density',['PASS density cases=2506'],lambda name:b'partial')
        with self.assertRaisesRegex(ValueError,'allocator recovery'):
            check('External',['PASS external allocator, tokens=6 released=5, wait recovery, ring=128, timestampBits=64'],None)

if __name__=='__main__':
    unittest.main()
