# SPDX-License-Identifier: Apache-2.0
param([Parameter(Mandatory)][string]$Build,[Parameter(Mandatory)][string]$Output)
$ErrorActionPreference='Stop'
$bin=(Resolve-Path -LiteralPath "$Build/lib/bin/win.x86_64.vc143.md/release").Path
$src=(Resolve-Path -LiteralPath "$PSScriptRoot/../../../../physx").Path
$tests="$src/tests/vulkan"
$out=(New-Item -ItemType Directory -Path $Output).FullName
python -IB "$PSScriptRoot/Prepare.py" $out $tests
if($LASTEXITCODE){throw 'Prepare failed'}
foreach($client in 'Phase','PhaseLocal','Callback','Diffuse'){
 $stem="$out/$client"
 $flags=@('/nologo','/utf-8','/EHsc','/MD','/O2','/fp:precise','/std:c++17','/W4','/WX','/DNDEBUG',
    '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',
    "/I$src/include","/I$tests","/I$env:VULKAN_SDK/Include",
    "$stem.cpp","/Fo$stem.obj","/Fe$stem.exe",
    '/link',"/IMPLIB:$stem.lib","/LIBPATH:$bin",'PhysX_64.lib','PhysXFoundation_64.lib',
    'PhysXCommon_64.lib','PhysXCooking_64.lib','PhysXExtensions_static_64.lib',"$env:VULKAN_SDK/Lib/vulkan-1.lib")
 & cl.exe @flags
 if($LASTEXITCODE){throw "Build $client"}
}
Get-ChildItem -File -LiteralPath $out |Where-Object {$_.Extension -in '.cpp','.h','.json','.exe'} |
 Sort-Object Name | ForEach-Object {[pscustomobject]@{Name=$_.Name; SHA256=(Get-FileHash -LiteralPath $_.FullName).Hash}} |
 Export-Csv -NoTypeInformation -Encoding ascii -LiteralPath "$out/identity.csv"
