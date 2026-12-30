# SPDX-License-Identifier: Apache-2.0
# Run from an x64 MSVC developer shell. Use the same Vulkan runtime to
# compare shader modules from several release build directories, if desired.
param([Parameter(Mandatory)][string]$Build,
      [Parameter(Mandatory)][string]$Output,
      [string[]]$ShaderDirs,
      [uint32]$Device=0,
      [ValidateRange(1,32)][int]$Rounds=4,
      [ValidateSet('48','56')][int[]]$ShapePushBytes)
$ErrorActionPreference='Stop'
if($Device -eq [uint32]::MaxValue){throw 'Choose a device'}
$src=(Resolve-Path -LiteralPath "$PSScriptRoot/../../physx").Path
$lib=(Resolve-Path -LiteralPath "$Build/lib/bin/win.x86_64.vc143.md/release").Path
if(!$ShaderDirs){$ShaderDirs=@("$Build/vulkan")}
$dirs=@($ShaderDirs | ForEach-Object {(Resolve-Path -LiteralPath $_).Path})
if($ShapePushBytes -and $ShapePushBytes.Count -ne $dirs.Count){throw 'Supply one SceneShapes push size per directory'}
$expected=if($ShapePushBytes){'PASS shape pipeline creation'}else{'PASS particle pipeline creation'}
$out=(New-Item -ItemType Directory -Path $Output).FullName
$stem="$out/PipelineCost"
$flags=@('/nologo','/O2','/fp:precise','/std:c++17','/EHsc','/utf-8','/W4','/WX','/MD','/DNDEBUG',
        '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',"/I$src/include","/I$src/tests/vulkan",
        "/I$env:VULKAN_SDK/Include","$PSScriptRoot/PipelineCost.cpp","/Fo$stem.obj","/Fe$stem.exe",
        '/link',"/LIBPATH:$lib",'PhysX_64.lib','PhysXFoundation_64.lib','PhysXExtensions_static_64.lib',
        'PhysXCommon_64.lib','PhysXPvdSDK_static_64.lib',"$env:VULKAN_SDK/Lib/vulkan-1.lib")
& cl.exe @flags
if($LASTEXITCODE){throw 'Compilation failed'}
$previous=@{}
$keys='PATH','VK_ADD_LAYER_PATH','VK_LAYER_VALIDATE_SYNC','VK_LAYER_ENABLES','VK_INSTANCE_LAYERS'
foreach($key in $keys){$previous[$key]=[Environment]::GetEnvironmentVariable($key)}
try {
    $env:PATH="$lib;$env:PATH"
    $env:VK_ADD_LAYER_PATH="$env:VULKAN_SDK/Bin"
    $env:VK_INSTANCE_LAYERS=$null
    $env:VK_LAYER_ENABLES=$null
    $gpu=$null
    for($i=0;$i -le $Rounds;$i++){
        $order=@(0..($dirs.Count-1))
        $mode='diag'
        if(!$i){$mode='check';$env:VK_LAYER_VALIDATE_SYNC='1'}
        else{$env:VK_LAYER_VALIDATE_SYNC=$null}
        if($i -and !($i % 2)){[array]::Reverse($order)}
        foreach($j in $order){
            $log="$out/$mode-$i-$j.log"
            $options=@($dirs[$j],$mode)
            if($ShapePushBytes){$options+=$ShapePushBytes[$j]}
            & "$stem.exe" @options --device $Device *> $log
            $rc=$LASTEXITCODE
            $lines=Get-Content -LiteralPath $log
            $id=@($lines -clike 'Regression GPU vendor=*')
            if(!$gpu -and $id.Count -eq 1){$gpu=$id[0]}
            if($rc -or $id.Count -ne 1 -or $id[0] -cne $gpu -or
               @($lines -ceq $expected).Count -ne 1 -or
               ($lines -match 'Validation Error|Validation Warning|SYNC-HAZARD|VUID-|UNASSIGNED-')){
                throw "Check $log"
            }
            "PASS $mode $i shader set $j"
        }
    }
} finally {
    foreach($k in $keys){[Environment]::SetEnvironmentVariable($k,$previous[$k])}
}
