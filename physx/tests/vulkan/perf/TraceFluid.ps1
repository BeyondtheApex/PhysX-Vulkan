# SPDX-License-Identifier: Apache-2.0
# Isolated diagnostic only. Uses the same scene and the same strict end check as FluidBench.
param([Parameter(Mandatory)][string]$Build,[Parameter(Mandatory)][string]$Output,
      [Parameter(Mandatory)][string]$Sdk,[switch]$Cuda)
$ErrorActionPreference='Stop'
$tests=Split-Path $PSScriptRoot
$bin=(Resolve-Path "$Build/lib/bin/win.x86_64.vc143.md/release").Path
if(Test-Path -LiteralPath $Output){throw 'Use an empty destination'}
New-Item -ItemType Directory -Path $Output -Force | Out-Null
$source=Get-Content -LiteralPath "$PSScriptRoot/FluidBench.cpp" -Raw
$injection=@'
            timer.end();
            if(user->getNbActiveParticles()!=count || !IO<count>::transfer(context,*user,*data,false)) return false;
            PxU32 outer=0,violations=0;
            float peak=0;
            for(PxU32 j=0;j<count;++j)
            {
                const auto& p=data->position[j];
                const auto& v=data->velocity[j];
                if(!p.isFinite() || !v.isFinite() || p.w!=1 || data->phase[j]!=phase) return false;
                const float d=PxMax(-p.y,PxMax(PxAbs(p.x)-x,PxAbs(p.z)-z));
                if(d<=0) continue;
                ++violations;
                if(d>=2*t) ++outer;
                if(d>peak) peak=d;
                if(violations<=5)
                    std::printf("POINT %u %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n",
                        frame,j,d,p.x,p.y,p.z,v.x,v.y,v.z);
            }
            std::printf("WALL %u %u %u %.9g\n",frame,violations,outer,peak);
'@
if([regex]::Matches($source,'timer\.end\(\);').Count -ne 1){throw 'Benchmark source changed'}
$source.Replace('            timer.end();',$injection) | Set-Content -Encoding utf8NoBOM "$Output/Trace.cpp"
foreach($lib in 'PhysX_64','PhysXFoundation_64','PhysXCommon_64','PhysXCooking_64'){
    Copy-Item -LiteralPath "$bin/$lib.dll" -Destination $Output
}
[string[]]$flags=if($Cuda){
    Copy-Item -LiteralPath "$bin/PhysXGpu.dll" -Destination $Output
    '/DTEST_CUDA'
}else{
    '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',"/I$env:VULKAN_SDK/Include","$env:VULKAN_SDK/Lib/vulkan-1.lib"
}
cl /nologo /utf-8 /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$Sdk/include" "/I$tests" "/I$PSScriptRoot" @flags "$Output/Trace.cpp" "/Fo$Output/Trace.obj" "/Fe$Output/FluidBench.exe" /link "/LIBPATH:$bin" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib PhysXExtensions_static_64.lib
if($LASTEXITCODE){throw 'Trace build failed'}
