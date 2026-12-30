# SPDX-License-Identifier: Apache-2.0
#Requires -Version 7.2
[CmdletBinding()]
param(
    [Parameter(Mandatory)][Alias('Reference')][string]$OfflineReference,
    [Parameter(Mandatory)][Alias('Out')][string]$OutputRoot,
    [ValidatePattern('^\d+\.\d+$')][string]$Toolset='14.44',
    [ValidateRange(-1,4294967294)][long]$Device=-1
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
if(!$IsWindows -or ![Environment]::Is64BitProcess){throw 'Use Windows x64 PowerShell 7.2+'}
$repo=(Resolve-Path -LiteralPath "$PSScriptRoot/..").Path
$reference=(Resolve-Path -LiteralPath $OfflineReference).Path
if(Test-Path -LiteralPath "$reference/runtime/validation/ref" -PathType Container){
    $reference=(Resolve-Path -LiteralPath "$reference/runtime/validation/ref").Path
}
$output=[IO.Path]::GetFullPath($OutputRoot,$PWD.Path)
if(Test-Path -LiteralPath $output){throw 'Use a fresh output directory'}
foreach($root in $repo,$reference){
    if($output.StartsWith($root.TrimEnd('\')+'\',[StringComparison]::OrdinalIgnoreCase)){
        throw 'Output must be outside the repository and reference tree'
    }
}
$python=(Get-Command python.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$workspace=Join-Path $output 'workspace'
$link=Join-Path $workspace 'engine'
New-Item -ItemType Directory -Path $workspace | Out-Null
New-Item -ItemType Junction -Path $link -Target $repo | Out-Null
# Keep the runner and all source include roots under the same spelling of
# workspace/engine. Resolving the link for the script alone can cause C2011.
$driver=@'
from pathlib import Path
import ctypes,hashlib,json,os,re,runpy,shutil,subprocess,sys

repo,refs,out,pwsh=map(Path,sys.argv[1:5])
toolset,device=sys.argv[5],int(sys.argv[6])
work=out/'workspace'
tests=work/'engine/physx/tests/vulkan'
original=tests/'Run-Windows.ps1'
build=out/'run/vk'
info=dict(reference=str(refs),toolset=toolset,requested_replay_device=device if device>=0 else None,
          native_device='SDK default',errors=[],steps={})
def save():
    (out/'rebuild.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False),'utf8')
def require(value,msg):
    if not value:raise ValueError(str(msg))
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as src:
        for block in iter(lambda:src.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def read(f):return json.loads(f.read_bytes())
def fingerprint(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
env={k:v for k,v in os.environ.items() if not k.upper().startswith(
    ('CUDA','PM_CUDA','VK_LAYER_','VK_LOADER_LAYERS_','VK_INSTANCE_LAYERS','PYTHONPATH'))}
env['PATH']=os.pathsep.join(p for p in env['PATH'].split(os.pathsep) if 'cuda' not in p.lower())
env['PYTHONDONTWRITEBYTECODE']='1'
def run_child(command,stream):
    # Windows slangc can switch the shared console to UTF-8 even for
    # redirected output. Input and output may have different original CPs.
    win=ctypes.WinDLL('kernel32',use_last_error=True)
    pages=[(get,set_cp,get()) for get,set_cp in (
        (win.GetConsoleCP,win.SetConsoleCP),
        (win.GetConsoleOutputCP,win.SetConsoleOutputCP))]
    try:
        return subprocess.run(command,cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
    finally:
        for get,set_cp,original_page in pages:
            # A process without a console reports zero.
            if original_page and get() not in (0,original_page) and not set_cp(original_page):
                info['errors'].append(str(ctypes.WinError(ctypes.get_last_error())))
def launch(name,args):
    command=list(map(str,args))
    log=out/(name+'.log')
    print(name,'->',log,flush=True)
    with log.open('xb') as stream:
        rc=run_child(command,stream)
    (out/(name+'.exit.txt')).write_text(str(rc)+'\n','ascii')
    info['steps'][name]=dict(command=command,exit=rc,sha256=digest(log))
    save()
    return rc
def inspect(v):
    rows={}
    devices=set()
    bad=[]
    for label in sorted(v['REQUIRED_OUTPUT']):
        log=build/(label+'.log')
        if not log.is_file():
            bad.append(label)
            continue
        text=log.read_text('utf8',errors='replace')
        gpu=re.findall(r'^Regression GPU .+$',text,re.M)
        devices.update(gpu)
        missing=v['missing_output'](label,text)
        markers=len(re.findall(r'VUID-|SYNC-HAZARD|Validation Error',text,re.I))
        row=rows[label]=dict(sha256=digest(log),devices=gpu,missing_output=missing,validation_markers=markers)
        if label in ('particles','tgs','compare') and not missing:row['stock']=v['stock_results'](label,text)
        if label=='particles':row['fem']=v['volume_results'](text)
        if missing or markers or len(gpu)!=(0 if label=='compare' else 1):bad.append(label)
    info.update(native_logs=rows,native_devices=sorted(devices),native_incomplete=bad,log_count=len(rows))
    info['complete']=len(rows)==179 and len(devices)==1 and not bad
    info['native_mismatch_warnings']=re.findall(r'CUDA comparison failed for (\w+)\.',
        (out/'run.log').read_text('utf8','replace'))
    save()
def replay(v,hashes):
    # Use the original validation entrypoint. A working tree may be dirty.
    # Identify its actual binary set, never claim this is the release SDK.
    staging=out/'local'
    binary,=list((build/'lib/bin').glob('*/release/PhysX_64.dll'))
    sources={'bin/'+name:binary.parent/name for name in v['PROGRAMS']}
    sources.update({'ref/'+name:refs/name for name in v['REFERENCES']})
    sources.update({'Validate.py':tests/'Validate.py','CompareTraces.py':tests/'CompareTraces.py',
                    'README.md':tests/'ValidationKit.md','LICENSE.md':repo/'physx/LICENSE.md',
                    'LICENSE-repo.md':repo/'LICENSE.md'})
    require(set(sources)==v['FILES'],'unexpected validator file set')
    actual={}
    for key,src in sorted(sources.items()):
        dst=staging/key
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
        actual[key]=digest(dst)
        require(actual[key]==(hashes[key] if key in hashes else digest(src)),key)
    local='local-sha256-'+fingerprint(actual)
    info['local_candidate']=local
    (staging/'manifest.json').write_text(json.dumps(dict(format=209,base=v['BASE'],candidate=local,sha256=actual),indent=2),'utf8')
    cmd=[sys.executable,'-IB',staging/'Validate.py']
    require(launch('verify-local',[*cmd,'--verify-only'])==0,'local validation manifest failed')
    rc=launch('device',[*cmd,'--device',device])
    path,=staging.glob('results-*/result.json')
    doc=read(path)
    info['device_result']=str(path.relative_to(out))
    info['device_result_sha256']=digest(path)
    info['device_log_sha256']={label:digest(path.parent/(label+'.log')) for label in v['REQUIRED_OUTPUT']}
    info['device_gpus']=sorted({d.strip() for row in doc['steps'].values() for d in row['devices']})
    info['device_regression_passed']=doc['regression_passed']
    require(doc['candidate']==local and doc['requested_device']==device and doc['same_device'] and
            set(doc['steps'])==set(v['REQUIRED_OUTPUT']),'incomplete or mixed-device replay')
    return rc
code=13
try:
    require(sys.version_info>=(3,10),'Python 3.10+ required')
    require((work/'engine').samefile(repo) and original.is_file(),original)
    require(not out.resolve().is_relative_to(repo.resolve()) and not out.resolve().is_relative_to(refs.resolve()),
            'output resolves inside inputs')
    manifest=read(repo/'data/references.json')
    require(fingerprint(manifest)=='41e33068d7e8771c89e0175e4c88dba44d4b75a430cd74ce4a120041be1ffd09',
            'unexpected repository reference manifest')
    v=runpy.run_path(str(tests/'Validate.py'))
    hashes=manifest['sha256']
    require(v['BASE']==manifest['base'] and len(hashes)==264 and set(hashes)=={'ref/'+n for n in v['REFERENCES']},
            'reference list changed')
    require(set(v['REQUIRED_OUTPUT'])==set(read(repo/'amd/RTX3070.json')['steps']) and
            len(v['REQUIRED_OUTPUT'])==179,'expected 179 validation steps')
    require(set(p.name for p in refs.iterdir())==set(v['REFERENCES']),'extra or missing reference files')
    info['reference_manifest']=fingerprint(manifest)
    info['runner_sha256']=digest(original)
    print('Checking all 264 references before compilation',flush=True)
    for name in v['REFERENCES']:
        require((refs/name).is_file() and digest(refs/name)==hashes['ref/'+name],'reference mismatch '+name)
    info['references_verified']=len(hashes)
    save()
    rc=launch('run',[pwsh,'-NoProfile','-File',original,'-Workspace',work,'-Toolset',toolset,
                     '-OutputRoot',out/'run','-VulkanOnly','-OfflineReference',refs])
    inspect(v)
    if info['complete']:
        binary,=list((build/'lib/bin').glob('*/release/PhysX_64.dll'))
        info['native_dll_sha256']={k:digest(binary.parent/k) for k in v['PROGRAMS'] if k.endswith('.dll')}
        require(len(info['native_dll_sha256'])==4,'unexpected runtime set')
        save()
    code=rc
    if not info['complete']:
        info['errors'].append('Incomplete native logs, validation markers or multiple GPUs')
        code=rc or 11
    if device>=0:
        require(info['complete'],'cannot replay a partial build')
        replay_rc=replay(v,hashes)
        code=rc or replay_rc
except Exception as exc:
    code=13
    info['errors'].append(repr(exc))
finally:
    if info['errors'] and not code:
        code=13
    info['exit']=code
    save()
    print('Rebuild',out/'rebuild.json','exit',code,info['errors'],flush=True)
sys.exit(code)
'@
try {
    $driver | & $python -IB -X utf8 - $repo $reference $output "$PSHOME/pwsh.exe" $Toolset $Device
    $status=$LASTEXITCODE
} finally {
    # Remove only the new directory junction. Never recurse into its target.
    $node=Get-Item -LiteralPath $link -Force
    if($node.LinkType -eq 'Junction' -and [IO.Directory]::ResolveLinkTarget($link,$false).FullName -eq $repo){
        [IO.Directory]::Delete($link,$false)
    } else {Write-Warning 'Junction changed, left untouched'}
}
exit $status
