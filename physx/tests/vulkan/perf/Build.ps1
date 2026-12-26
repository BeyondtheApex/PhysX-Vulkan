# SPDX-License-Identifier: Apache-2.0
# Run from an x64 MSVC 14.44 shell. Link into a fresh directory, never in a reference tree.
param([Parameter(Mandatory)][string]$Build,[Parameter(Mandatory)][string]$Output,
      [switch]$Cuda,[string]$Client='*Bench',[string]$Sdk,[switch]$Animation)
$ErrorActionPreference='Stop'
$tests=Split-Path $PSScriptRoot
# The private frozen-actor accessor requires the matching Vulkan SDK source.
$mixedCcd=$Client -eq 'MixedCcd'
if($mixedCcd -and $Cuda){throw 'MixedCcd is a Vulkan-only diagnostic'}
if(!$Sdk) {
    $Sdk=if($Cuda){"$tests/../../../../upstream/PhysX/physx"}else{"$tests/../.."}
}
$bin=(Resolve-Path "$Build/lib/bin/win.x86_64.vc143.md/release").Path
if(Test-Path -LiteralPath $Output){throw "Use a new output directory for each build"}
New-Item -ItemType Directory -Force -Path $Output | Out-Null
[string[]]$flags=if($Cuda){'/DTEST_CUDA'}else{
    '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',"/I$env:VULKAN_SDK/Include","$env:VULKAN_SDK/Lib/vulkan-1.lib"
}
if($mixedCcd){$flags+="/I$Sdk/source/physx/src"}
$libs='PhysX_64','PhysXFoundation_64','PhysXCommon_64','PhysXCooking_64'
foreach($lib in $libs){Copy-Item -LiteralPath "$bin/$lib.dll" -Destination $Output}
if($Cuda){Copy-Item -LiteralPath "$bin/PhysXGpu.dll" -Destination $Output}
$sources=Get-ChildItem $PSScriptRoot -Filter "$Client.cpp"
if(!$mixedCcd){$sources=$sources | Where-Object BaseName -ne MixedCcd}
if(!$Animation -and $Client -ne 'AnimationBench'){
    $sources=$sources | Where-Object BaseName -ne AnimationBench
}
if(!$sources){throw 'No matching benchmark'}
foreach($src in $sources){
    $dest="$Output/$($src.BaseName)"
    cl /nologo /utf-8 /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$Sdk/include" "/I$tests" @flags $src.FullName "/Fo$dest.obj" "/Fe$dest.exe" /link "/LIBPATH:$bin" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib PhysXExtensions_static_64.lib
    if($LASTEXITCODE){throw "Failed to build $src"}
    if($src.BaseName -eq 'AnimationBench'){
        & "$PSScriptRoot/BuildAnimation.ps1" -Output $Output -ShaderOnly -Cuda:$Cuda
    }
}
if($mixedCcd){
    Copy-Item -LiteralPath "$PSScriptRoot/MixedCcd.py" -Destination $Output
    $manifest=[ordered]@{}
    foreach($file in @('MixedCcd.exe','MixedCcd.py')+@($libs | ForEach-Object {"$_.dll"})){
        $manifest[$file]=(Get-FileHash -Algorithm SHA256 -LiteralPath "$Output/$file").Hash.ToLowerInvariant()
    }
    $manifest | ConvertTo-Json | Set-Content -LiteralPath "$Output/MixedCcd.sha256.json" -Encoding ascii
}
if($Client -eq '*Bench'){
    if($Cuda){
        cl /nologo /utf-8 /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG /DTEST_CUDA "/I$Sdk/include" "$tests/BroadPhaseRegression.cpp" "/Fo$Output/bp.obj" "/Fe$Output/bp.exe" /link "/LIBPATH:$bin" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib PhysXExtensions_static_64.lib
        if($LASTEXITCODE){throw "Failed to build access client"}
    } else {
        Copy-Item -LiteralPath "$bin/bp.exe" -Destination $Output
    }
}
