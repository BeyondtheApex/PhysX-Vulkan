# SPDX-License-Identifier: Apache-2.0
# x64 MSVC shell. Uses Ninja's include paths and the exact existing host
# object. -Source optionally recompiles only the candidate Vulkan unit.
param([Parameter(Mandatory)][string]$Build,[Parameter(Mandatory)][string]$Output,
      [switch]$Cuda,[string]$Source)
$ErrorActionPreference='Stop'
$buildDir=(Resolve-Path $Build).Path
$bin=Join-Path $buildDir 'lib/bin/win.x86_64.vc143.md/release'
$name=if($Cuda){'PxgFEMCloth.cpp'}else{'SurfaceTopology.cpp'}
$target=Select-String -LiteralPath "$buildDir/build.ninja" -Pattern "^build (.*\\$([regex]::Escape($name)).obj): " -Context 0,6
if(@($target).Count -ne 1){throw "Expected one $name object"}
$unit=Join-Path $buildDir $target.Matches[0].Groups[1].Value
if($Source){
    if($Cuda){throw "Use original CUDA object only"}
    $unit=(Resolve-Path $Source).Path
}
$includes=($target.Context.PostContext | Where-Object {$_ -match '^  INCLUDES = '}) -replace '^  INCLUDES = ',''
if(!$includes){throw "Missing includes"}
$dir=New-Item -ItemType Directory -Path $Output
Push-Location $dir.FullName
try {
    Set-Content flags.rsp $includes -Encoding utf8NoBOM
    [string[]]$defines=if($Cuda){'/DTEST_CUDA'}else{'/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1'}
    cl /nologo /utf-8 /MD /O2 /fp:fast /std:c++17 /EHsc /DNDEBUG /DPX_SUPPORT_OMNI_PVD=0 /DPX_SUPPORT_PVD=0 @defines '@flags.rsp' "$PSScriptRoot/FemEdges.cpp" $unit /FeFemEdges.exe /link "/LIBPATH:$bin" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib PhysXExtensions_static_64.lib
    if($LASTEXITCODE){throw "Build failed"}
    $old=$env:Path
    try {
        $env:Path="$bin;$old"
        .\FemEdges.exe | Tee-Object -FilePath edges.log
        $code=$LASTEXITCODE
        Set-Content -Path exit.txt -Value $code
        if($code){throw "Topology check returned $code"}
    } finally {$env:Path=$old}
} finally {Pop-Location}
