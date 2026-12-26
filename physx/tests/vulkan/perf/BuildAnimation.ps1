# SPDX-License-Identifier: Apache-2.0
# From an x64 MSVC shell. With -ShaderOnly, use an existing client directory.
param([Parameter(Mandatory)][string]$Output,[string]$Build,[switch]$Cuda,
      [string]$Sdk,[switch]$ShaderOnly)
$ErrorActionPreference='Stop'
if(!$ShaderOnly){
    if(!$Build){throw 'Specify -Build as for Build.ps1'}
    & "$PSScriptRoot/Build.ps1" -Build $Build -Output $Output -Client AnimationBench -Sdk $Sdk -Cuda:$Cuda
    return
}
if(!(Test-Path -LiteralPath "$Output/AnimationBench.exe")){throw "No animation client in $Output"}
if($Cuda){
    if(!$env:CUDA_PATH){throw 'Set CUDA_PATH to the CUDA toolkit for the CUDA reference client'}
    & "$env:CUDA_PATH/bin/nvcc.exe" -ptx -arch=compute_75 -o "$Output/Animation.ptx" "$PSScriptRoot/Animation.cu"
    if($LASTEXITCODE){throw 'nvcc failed'}
} else {
    & "$env:VULKAN_SDK/Bin/slangc.exe" "$PSScriptRoot/Animation.slang" -entry main -stage compute -target spirv -profile spirv_1_5 -o "$Output/Animation.spv"
    if($LASTEXITCODE){throw 'slangc failed'}
    & "$env:VULKAN_SDK/Bin/spirv-val.exe" --target-env vulkan1.2 "$Output/Animation.spv"
    if($LASTEXITCODE){throw 'spirv-val failed'}
}
