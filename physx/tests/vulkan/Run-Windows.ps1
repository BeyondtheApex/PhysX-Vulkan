# SPDX-License-Identifier: Apache-2.0
# Run in PowerShell 7. Keep reference and candidate in separate process/DLL directories.
[CmdletBinding()]
param(
    [string]$Workspace = (Resolve-Path (Join-Path $PSScriptRoot '../../../..')).Path,
    [string]$Toolset = '14.44',
    [string]$CudaArch = '86',
    [string]$TgsReference,
    [switch]$VulkanOnly,
    [switch]$SkipBuild,
    [string]$OutputRoot = "$Workspace/out",
    [string]$OfflineReference,
    [string]$ParticleReference
)
$ErrorActionPreference = 'Stop'
$OutputRoot = [IO.Path]::GetFullPath($OutputRoot, $PWD.Path)
if ($OfflineReference) {
    $OfflineReference = (Resolve-Path -LiteralPath $OfflineReference).Path
    $VulkanOnly = $true
    if (!$TgsReference) { $TgsReference = "$OfflineReference/tgs.ref" }
    if (!$ParticleReference) {
        if (Test-Path -LiteralPath "$OfflineReference/particles.ref" -PathType Leaf) {
            $ParticleReference = "$OfflineReference/particles.ref"
        } else { Write-Warning 'Legacy offline input without particles.ref. Particle comparison not run.' }
    }
    foreach ($file in "$OfflineReference/bp.trace","$OfflineReference/scene.trace",$TgsReference) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing offline reference $file" }
    }
    if ([IO.Path]::TrimEndingDirectorySeparator($OfflineReference) -eq [IO.Path]::GetFullPath("$OutputRoot/vk")) {
        throw 'The Vulkan output directory would overwrite the reference traces'
    }
}
$locator = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vsPath = & $locator -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vsPath) { throw 'Visual C++ tools unavailable' }
Import-Module "$vsPath/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments "-arch=amd64 -host_arch=amd64 -vcvars_ver=$Toolset -no_logo"
if ($env:VCToolsVersion -notlike "$Toolset*") { throw "Requested MSVC $Toolset not available" }
$env:CL = '/utf-8'
$env:VK_LAYER_VALIDATE_SYNC = '1'
$script:utilityMismatch=@()
function Test-StockLog([string]$Label,[string]$Path) {
    python -B "$PSScriptRoot/Validate.py" --stock-log $Label $Path
    if ($LASTEXITCODE -eq 2) { $script:utilityMismatch+="stock-$Label" }
    elseif ($LASTEXITCODE) { throw "Incomplete stock check in $Path" }
}
function Invoke-UtilityClient([string]$Backend, [string]$SdkRoot, [string]$BinaryDir,
        [string[]]$Flags, [string]$SourceName, [string]$Program, [string]$Reference, [long]$Size) {
    $build = "$OutputRoot/$Backend"
    $cuda = $Backend -eq 'cuda'
    if (!$cuda -and $VulkanOnly -and !$OfflineReference) { return }
    $root = if ($OfflineReference) { $OfflineReference } else { "$OutputRoot/cuda" }
    $file = Join-Path $root $Reference
    $inputPath = if ($cuda) { "$file.$([guid]::NewGuid().ToString('N')).partial" } else { $file }
    if (!$cuda -and (Get-Item -LiteralPath $file).Length -ne $Size) { throw "Invalid reference $file" }
    cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$SdkRoot/include" @Flags "$PSScriptRoot/$SourceName.cpp" "/Fo$build/$Program.obj" "/Fe$BinaryDir/$Program.exe" /link "/LIBPATH:$BinaryDir" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib PhysXExtensions_static_64.lib
    if ($LASTEXITCODE) { throw "$Backend $Program build failed" }
    & "$BinaryDir/$Program.exe" $inputPath 2>&1 | Tee-Object -FilePath "$build/$Program.log"
    $status=$LASTEXITCODE
    if (($status -ne 0 -and ($cuda -or $status -ne 2)) -or (Get-Item -LiteralPath $inputPath).Length -ne $Size -or
        (Select-String -Path "$build/$Program.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) {
        throw "See $build/$Program.log"
    }
    if ($status -eq 2) {
        $script:utilityMismatch+=$Program
        Write-Warning "CUDA comparison failed for $Program. Continuing the other tests."
    }
    if ($cuda) { [IO.File]::Move($inputPath, $file, $true) }
}
function Invoke-BroadPhaseTest([string]$Backend, [string]$Source) {
    $cuda = $Backend -eq 'cuda'
    $build = "$OutputRoot/$Backend"
    $sdk = "$Workspace/$Source/physx"
    if (!$SkipBuild) {
        $options = @('-G','Ninja','-DCMAKE_BUILD_TYPE=release','-DCMAKE_TRY_COMPILE_CONFIGURATION=Release',
            "-DPX_OUTPUT_LIB_DIR=$build/lib","-DPX_OUTPUT_BIN_DIR=$build/bin","-DPX_OUTPUT_DLL_DIR=$build/bin")
        $targets = @('PhysX','PhysXCooking','PhysXExtensions')
        if ($cuda) {
            $targets += 'PhysXGpu'
            $options += @('-DPX_GENERATE_GPU_PROJECTS=ON',"-DCMAKE_CUDA_ARCHITECTURES=$CudaArch")
        } else {
            $options += @('-DPX_GENERATE_GPU_PROJECTS=OFF','-DPX_GENERATE_VULKAN_PROJECTS=ON')
            $options += "-DCMAKE_PROJECT_INCLUDE:FILEPATH=$PSScriptRoot/WindowsCompiler.cmake"
        }
        # CMake can emit a GBK rules.ninja while the localized compiler writes
        # UTF-8 /showIncludes. Use the same console code page for both processes.
        # Do not assume a console exists (e.g. when running as a service).
        $page = (& chcp.com 2>$null) -join ''
        $restorePage = $null
        try {
            if ($page -match '\b936\s*$') {
                & chcp.com 65001 | Out-Null
                if ($LASTEXITCODE -eq 0) { $restorePage = 936 }
            }
            cmake -S $sdk -B $build @options
            if ($LASTEXITCODE) { throw "$Backend configure failed" }
            $jobs = if ($cuda) { 2 } else { 6 }
            cmake --build $build --target @targets --parallel $jobs *> "$build/last-build.log"
            if ($LASTEXITCODE) { throw "See $build/last-build.log" }
        } finally {
            if ($restorePage) { & chcp.com $restorePage | Out-Null }
        }
        if (!$cuda) {
            $dependencies = ninja -C $build -t deps
            if ($LASTEXITCODE -or !($dependencies -match 'vulkan[/\\]BroadPhase.inl') -or
                !($dependencies -match 'vulkan[/\\]SurfaceDynamic.inl') -or
                !($dependencies -match 'vulkan[/\\]ArrayConverter.inl') -or
                !($dependencies -match 'vulkan[/\\]IsosurfaceParticles.inl') -or
                !($dependencies -match 'vulkan[/\\]IsosurfaceGrid.inl') -or
                !($dependencies -match 'vulkan[/\\]IsosurfaceMesh.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFBuilder.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFCompress.inl') -or
                !($dependencies -match 'vulkan[/\\]DeformableSkinning.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleNeighborhood.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleSmoothing.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleCovariance.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleAnisotropy.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticlePredict.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleOrder.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleNeighbors.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleDensity.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleSolve.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleDiffuse.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleFrame.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleTransfer.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleBounds.inl') -or
                !($dependencies -match 'vulkan[/\\]ParticleVorticity.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneBodies.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneRead.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneMotion.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneD6Read.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneArticulationState.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneArticulationRead.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneArticulationWrite.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneArticulationUpdate.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneContactRead.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneSDF.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFTriangles.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFTeamTriangles.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFEditTriangles.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFQueue.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFPatches.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFContacts.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFOverlap.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFMeshScan.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFMeshPairs.inl') -or
                !($dependencies -match 'vulkan[/\\]SDFMeshRoots.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneWrite.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneShapes.inl') -or
                !($dependencies -match 'vulkan[/\\]ScenePoses.inl') -or
                !($dependencies -match 'vulkan[/\\]SceneMeshQueries.inl') -or
                !($dependencies -match 'vulkan[/\\]RigidShapes.inl') -or
                !($dependencies -match 'vulkan[/\\]DirectRigid.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsAverage.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationInertia.inl') -or
                !($dependencies -match 'vulkan[/\\]LinkFriction.inl') -or
                !($dependencies -match 'vulkan[/\\]LinkD6.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationResponse.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationSelfResponse.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationJoints.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationMimic.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationContactPrep.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationRigid.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationContactSolve.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationImpulses.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationTendon.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationSolve.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationStatic.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationSelfContacts.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationVelocity.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationStep.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationFrame.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationPublish.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationAdvance.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationAcceleration.inl') -or
                !($dependencies -match 'vulkan[/\\]ArticulationPropagation.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsMixed.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsBodies.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsContacts.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsJointSolve.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsJointPrep.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsD6.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsRouting.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsPre.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsPost.inl') -or
                !($dependencies -match 'vulkan[/\\]PrimitiveNphase.inl') -or
                !($dependencies -match 'vulkan[/\\]BoxNphase.inl') -or
                !($dependencies -match 'vulkan[/\\]BoxPcmNphase.inl') -or
                !($dependencies -match 'vulkan[/\\]HullPcmNphase.inl') -or
                !($dependencies -match 'vulkan[/\\]PolyNphase.inl') -or
                !($dependencies -match 'vulkan[/\\]MeshMidphase.inl') -or
                !($dependencies -match 'vulkan[/\\]SphereMesh.inl') -or
                !($dependencies -match 'vulkan[/\\]PolyMesh.inl') -or
                !($dependencies -match 'vulkan[/\\]MeshPost.inl') -or
                !($dependencies -match 'vulkan[/\\]SphereMerge.inl') -or
                !($dependencies -match 'vulkan[/\\]SphereRefresh.inl') -or
                !($dependencies -match 'vulkan[/\\]SphereFinish.inl') -or
                !($dependencies -match 'vulkan[/\\]MeshImpulses.inl') -or
                !($dependencies -match 'vulkan[/\\]ForceThreshold.inl') -or
                !($dependencies -match 'vulkan[/\\]ContactModify.inl') -or
                !($dependencies -match 'vulkan[/\\]ContactChanges.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsPrimitive.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsSDF.inl') -or
                !($dependencies -match 'vulkan[/\\]TgsPrep.inl')) {
                throw 'Ninja did not track embedded shader includes. Check MSVC /showIncludes encoding.'
            }
        }
    }
    if (!$cuda) {
        $depth = spirv-dis "$build/vulkan/ParticleCoreDepth.spv"
        if ($LASTEXITCODE -or !($depth -match 'OpLoopMerge') -or !($depth -match ' Fma ') -or
            !($depth -match 'OpAtomicOr') -or !($depth -match 'NoContraction') -or
            ($depth -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
            throw 'Convex core depth lost FP32 plane reconstruction or bounded expansion'
        }
    }
    $dlls = @(Get-ChildItem -Path "$build/lib/bin/*/release/PhysX_64.dll")
    if ($dlls.Count -ne 1) { throw "Expected one Release PhysX_64.dll in $build/lib/bin" }
    $bin = $dlls[0].DirectoryName
    $define = if ($cuda) { '/DTEST_CUDA' } else { '/DDISABLE_CUDA_PHYSX' }
    if (!$cuda) {
        $deps = dumpbin /dependents "$bin/PhysX_64.dll"
        if ($LASTEXITCODE -or ($deps -match '(nvcuda|cudart|PhysXGpu)')) { throw 'Unexpected CUDA dependency' }
    }
    $client = if (!$cuda) { @("/I$env:VULKAN_SDK/Include","$env:VULKAN_SDK/Lib/vulkan-1.lib") } else { @() }
    if (!$cuda) {
        slangc "$PSScriptRoot/ReadContacts.slang" -I "$sdk/include" -entry main -stage compute -target spirv -profile spirv_1_5 -o "$build/ReadContacts.spv"
        if ($LASTEXITCODE) { throw 'Application contact shader failed to compile' }
        spirv-val --target-env vulkan1.2 "$build/ReadContacts.spv"
        if ($LASTEXITCODE) { throw 'Invalid application contact shader' }
        cmake "-DINPUT=$build/ReadContacts.spv" "-DOUTPUT=$build/ReadContacts.inl" -P "$sdk/source/vulkan/Embed.cmake"
        if ($LASTEXITCODE) { throw 'Application contact shader embedding failed' }
        $client += "/I$build"
    }
    cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG $define "/I$sdk/include" @client "$PSScriptRoot/BroadPhaseRegression.cpp" "/Fo$build/bp.obj" "/Fe$bin/bp.exe" /link "/LIBPATH:$bin" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib PhysXExtensions_static_64.lib
    if ($LASTEXITCODE) { throw "$Backend test compile failed" }
    [string[]]$clientFlags = if ($cuda) { @('/DTEST_CUDA') } else { @('/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1','/DPX_TEST_PARTICLE_CLIENT',"/I$PSScriptRoot","/I$env:VULKAN_SDK/Include","$env:VULKAN_SDK/Lib/vulkan-1.lib") }
    cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$sdk/include" @clientFlags "$PSScriptRoot/InstalledClient/main.cpp" "/Fo$build/particle_client.obj" "/Fe$bin/particle_client.exe" /link "/LIBPATH:$bin" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXExtensions_static_64.lib
    if ($LASTEXITCODE) { throw 'Particle client build failed' }
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ArrayConverterClient array_converter array-converter-v1.ref 1606776
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SmoothingClient smoothing smoothing-v1.ref 222336
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags AnisotropyClient anisotropy anisotropy-v1.ref 667008
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags IsosurfaceClient isosurface isosurface-v1.ref 800696
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_SPARSE') IsosurfaceClient sparse_isosurface sparse-isosurface-v2.ref 874084
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DYNAMIC') SurfaceKinematicAttachment surface_dynamic_attachment surface-dynamic-attachment-v1.ref 475136
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SurfaceKinematicAttachment surface_kinematic_attachment surface-kinematic-attachment-v1.ref 475136
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DYNAMIC') SurfaceKinematicClient surface_dynamic surface-dynamic-v1.ref 453632
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DYNAMIC') SurfaceVolumeClient surface_volume_dynamic surface-volume-dynamic-v1.ref 84480
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SurfaceParticleClient surface_particle surface-particle-v1.ref 122880
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DYNAMIC') SurfaceParticleClient surface_particle_dynamic surface-particle-dynamic-v1.ref 155648
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags VolumeParticleLinkClient volume_particle_link volume-particle-link-v1.ref 133120
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SurfaceParticleLinkClient surface_particle_link surface-particle-link-v1.ref 179200
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_SURFACE_LINK_MULTI') SurfaceLinkContactClient surface_link_multi surface-link-multi-v1.ref 122368
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_SURFACE_LINK_MULTI' + '/DTEST_SURFACE_LINK_UPLOAD') SurfaceLinkContactClient surface_link_upload surface-link-upload-v1.ref 122368
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_VULKAN_REBIND') SurfaceLinkClient surface_link_rebind surface-link-v1.ref 60416 }
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags VolumeLinkFilterClient volume_link_filter volume-link-filter-v1.ref 154624
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_VULKAN_REBIND') VolumeLinkFilterClient volume_link_filter_rebind volume-link-filter-v1.ref 154624 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_VULKAN_REBIND') SurfaceLinkContactClient surface_link_contact_rebind surface-link-contact-v1.ref 181248 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_LINK_MULTI_HIT') VolumeLinkFilterClient volume_link_multi_hit volume-link-multi-hit-v1.ref 53248
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_LINK_MULTI_HIT') SurfaceLinkContactClient surface_link_multi_hit surface-link-multi-hit-v1.ref 38912
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CCD_EXTENDED') CcdClient ccd_extended ccd-extended-v1.ref 27648
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags CcdClient ccd ccd-v1.ref 29952
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CCD_RESIDENT') CcdClient ccd_resident ccd-resident-v1.ref 15360
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_FILTER_UPDATES') FemFilterCallbackClient fem_filter_updates fem-filter-updates-v1.ref 19712
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags FemFilterCallbackClient fem_filter_callback fem-filter-callback-v1.ref 27520
    if (!$cuda) {
        cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$sdk/include" @clientFlags "$PSScriptRoot/FemPostSolveClient.cpp" "/Fo$build/fem_post_solve.obj" "/Fe$bin/fem_post_solve.exe" /link "/LIBPATH:$bin" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib PhysXExtensions_static_64.lib
        if ($LASTEXITCODE) { throw 'Vulkan fem_post_solve client build failed' }
        & "$bin/fem_post_solve.exe" 2>&1 | Tee-Object -FilePath "$build/fem_post_solve.log"
        if ($LASTEXITCODE -or !(Select-String -Path "$build/fem_post_solve.log" -Pattern 'FEM post-solve callbacks passed') -or
            (Select-String -Path "$build/fem_post_solve.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) {
            throw "See $build/fem_post_solve.log"
        }
        cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$sdk/include" @clientFlags "$PSScriptRoot/ArticulationSubmitClient.cpp" "/Fo$build/articulation_submit.obj" "/Fe$bin/articulation_submit.exe" /link "/LIBPATH:$bin" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib PhysXExtensions_static_64.lib
        if ($LASTEXITCODE) { throw 'Vulkan async articulation client build failed' }
        & "$bin/articulation_submit.exe" 2>&1 | Tee-Object -FilePath "$build/articulation_submit.log"
        if ($LASTEXITCODE -or !(Select-String -Path "$build/articulation_submit.log" -Pattern 'Articulation submit passed') -or
            (Select-String -Path "$build/articulation_submit.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) {
            throw "See $build/articulation_submit.log"
        }
        cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$sdk/include" @clientFlags "$PSScriptRoot/ParticleCallbackGuardClient.cpp" "/Fo$build/particle_callback_guard.obj" "/Fe$bin/particle_callback_guard.exe" /link "/LIBPATH:$bin" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib PhysXExtensions_static_64.lib
        if ($LASTEXITCODE) { throw 'Vulkan particle callback registration client build failed' }
        & "$bin/particle_callback_guard.exe" 2>&1 | Tee-Object -FilePath "$build/particle_callback_guard.log"
        if ($LASTEXITCODE -or !(Select-String -Path "$build/particle_callback_guard.log" -Pattern 'Particle callback registration passed') -or
            (Select-String -Path "$build/particle_callback_guard.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) {
            throw "See $build/particle_callback_guard.log"
        }
    }
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags MeshPlaneClient mesh_plane mesh-plane-v1.ref 65280
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_MESH_PLANE_BATCH') MeshPlaneClient mesh_plane_batch mesh-plane-batch-v1.ref 26112
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_MESH_PLANE_BATCH' + '/DTEST_MESH_PLANE_CONTACTS') MeshPlaneClient mesh_plane_contacts mesh-plane-contacts-v1.ref 26112
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_MESH_PLANE_AVERAGE') MeshPlaneClient mesh_plane_average mesh-plane-average-v1.ref 65280
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags MeshFieldClient mesh_field mesh-field-v1.ref 6144
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ConvexCorePlaneClient convex_core_plane convex-core-plane-v1.ref 65536
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ConvexCoreContactClient convex_core_contact convex-core-contact-v1.ref 98304
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CORE_HULL') ConvexCoreContactClient convex_core_hull convex-core-hull-v1.ref 49152
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CORE_DRIVEN') ConvexCoreContactClient convex_core_driven convex-core-driven-v1.ref 98304
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CORE_BATCH') ConvexCoreContactClient convex_core_batch convex-core-batch-v1.ref 532480
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ConvexCoreMeshClient convex_core_mesh convex-core-mesh-v1.ref 301056
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CORE_MESH_CONTACTS') ConvexCoreMeshClient convex_core_mesh_contacts convex-core-mesh-contacts-v1.ref 301056
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CORE_MESH_MIXED') ConvexCoreMeshClient convex_core_mesh_mixed convex-core-mesh-mixed-v1.ref 51712
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SurfaceCoreClient surface_core surface-core-v1.ref 184320
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CORE_GRID') SurfaceCoreClient surface_core_grid surface-core-grid-v1.ref 995328
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags VolumeCoreClient volume_core volume-core-v1.ref 61440
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_VOLUME_CORE_DEEP') VolumeCoreClient volume_core_deep volume-core-deep-v1.ref 61440
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_VOLUME_CORE_FILTER') VolumeCoreClient volume_core_filter volume-core-filter-v1.ref 61440
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CORE_FILTER') SurfaceCoreClient surface_core_filter surface-core-filter-v1.ref 184320
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CORE_HEIGHTFIELD') ConvexCoreMeshClient convex_core_heightfield convex-core-heightfield-v1.ref 301056
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CORE_HEIGHTFIELD' + '/DTEST_CORE_MESH_MIXED') ConvexCoreMeshClient convex_core_heightfield_mixed convex-core-heightfield-mixed-v1.ref 51712
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags FemPairFlagsClient fem_pair_flags fem-pair-flags-v1.ref 80640
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags FemCoupledFlagsClient fem_coupled_flags fem-coupled-flags-v1.ref 125568
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags FemTriggerClient fem_trigger fem-trigger-v1.ref 35712
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags RigidPairFlagsClient rigid_pair_flags rigid-pair-flags-v1.ref 11520
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CORE_HEIGHTFIELD' + '/DTEST_CORE_FIELD_RELIEF') ConvexCoreMeshClient convex_core_heightfield_relief convex-core-heightfield-relief-v1.ref 301056
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags KinematicDirectClient direct_kinematic direct-kinematic-v1.ref 57600
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_KINEMATIC_REBIND') KinematicDirectClient direct_kinematic_rebind_case direct-kinematic-rebind-case-v1.ref 23040
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_KINEMATIC_CPU_TARGET') KinematicDirectClient direct_kinematic_target direct-kinematic-target-v1.ref 11520
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ParticleTerrainClient particle_terrain particle-terrain-v1.ref 297216
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_MIXED_FIELD') ParticleTerrainClient particle_mixed_field particle-mixed-field-v1.ref 99072
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_MIXED_QUAD') ParticleTerrainClient particle_mixed_quad particle-mixed-quad-v1.ref 99072
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_TERRAIN_REINSERT') ParticleTerrainClient particle_terrain_rebind particle-terrain-v1.ref 297216 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_SPARSE' + '/DTEST_SPARSE_CAPACITY') IsosurfaceClient sparse_capacity sparse-capacity-v1.ref 332664
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_KINEMATIC_LOADS') KinematicDirectClient direct_kinematic_loads direct-kinematic-loads-v1.ref 276480
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ArticulationPropertyClient articulation_properties articulation-properties-v1.ref 15360
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ParticleTerrainMotionClient particle_terrain_motion particle-terrain-motion-v1.ref 659456
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags LinkContactAccessClient link_contact_access link-contact-access-v1.ref 6144
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_LINK_CONTACT_HOST') LinkContactAccessClient link_contact_host link-contact-host-v1.ref 3072
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_TERRAIN_STRESS') ParticleTerrainMotionClient particle_terrain_stress particle-terrain-stress-v1.ref 5528064
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_ROUTING') SurfaceParticleMany surface_particle_routing surface-particle-routing-v1.ref 1054208
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_MIXED_OVERFLOW') ParticleTerrainClient particle_mixed_overflow particle-mixed-overflow-v1.ref 99072
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_KINEMATIC_MASS_FRAME') KinematicDirectClient direct_mass_frame direct-mass-frame-v1.ref 110592
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ParticleJointFeedbackClient particle_joint_feedback particle-joint-feedback-v1.ref 86016
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_JOINT_CHILD') ParticleJointFeedbackClient particle_joint_child particle-joint-child-v1.ref 32768
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ParticlePhaseClient particle_phases particle-phases-v1.ref 155520
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_PHASE_DIAGNOSTIC') ParticlePhaseClient particle_phase_switch particle-phase-switch-v1.ref 27648
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ContactMaskClient contact_mask contact-mask-v1.ref 768
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ParticleCallbackClient particle_callback_chain particle-callback-chain-v1.ref 117600
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_CALLBACK_RETRY') ParticleCallbackClient particle_callback_retry particle-callback-chain-v1.ref 117600 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_CALLBACK_DIAGNOSTIC') ParticleCallbackClient particle_callback_change particle-callback-change-v1.ref 84000
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SceneLifecycleClient scene_lifecycle scene-lifecycle-v1.ref 10880
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_VOLUME_SDF_MIRROR') VolumeSdfMirror volume_sdf_mirror volume-sdf-mirror-v1.ref 177280
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_ARTICULATION_MASS_FRAME') ArticulationPropertyClient articulation_mass_frames articulation-mass-frames-v1.ref 128000
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_ARTICULATION_JOINT_FRAME') ArticulationPropertyClient articulation_joint_frames articulation-joint-frames-v1.ref 64000
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_CALLBACK_FAILURE') ParticleCallbackClient particle_callback_failure particle-callback-chain-v1.ref 117600 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_ARTICULATION_JOINT_LIMIT') ArticulationPropertyClient articulation_joint_limits articulation-joint-limits-v1.ref 67840
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_ARTICULATION_GRAVITY') ArticulationPropertyClient articulation_gravity articulation-gravity-v1.ref 16000
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ArticulationStateClient articulation_state articulation-state-v1.ref 56960
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_GRID') ParticleCallbackClient particle_callback_grid particle-callback-grid-v1.ref 117600
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_GRID') SurfaceParticleLinkClient surface_particle_link_grid surface-particle-link-grid-v1.ref 55296
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_ROUTING' + '/DTEST_PARTICLE_GRID') SurfaceParticleMany surface_particle_routing_grid surface-particle-routing-grid-v1.ref 1054208
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ArticulationMatrixClient articulation_matrices articulation-matrices-v1.ref 75264
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_CALLBACK_FEM_RETRY') ParticleCallbackClient particle_callback_fem_retry particle-callback-chain-v1.ref 117600 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_MODIFY') ParticleJointFeedbackClient particle_joint_modify particle-joint-modify-v1.ref 36864
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags FemBatchAttachments fem_batch_attachments fem-batch-attachments-v1.ref 45560
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ParticleDiffuseContactClient particle_diffuse_contacts particle-diffuse-contacts-v1.ref 3456
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ArticulationResidentClient articulation_residence articulation-residence-v1.ref 18944
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DIFFUSE_PRIOR') ParticleDiffuseContactClient particle_diffuse_prior particle-diffuse-prior-v1.ref 4224
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DIFFUSE_TERRAIN') ParticleDiffuseContactClient particle_diffuse_terrain particle-diffuse-terrain-v1.ref 1920
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_ARTICULATION_RESIDENT_CONTACT') ArticulationResidentClient articulation_residence_contact articulation-residence-contact-v1.ref 18432
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_ARTICULATION_DRIVE_MOTION') ArticulationStateClient articulation_drive_motion articulation-drive-motion-v1.ref 37632
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags FemSleep fem_sleep fem-sleep-v1.ref 196096
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ArticulationTendonArrayClient articulation_tendon_array articulation-tendon-array-v1.ref 1280
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION') ArticulationResidentClient articulation_residence_device articulation-residence-v1.ref 18944 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_ARTICULATION_RESIDENT_CONTACT') ArticulationResidentClient articulation_residence_contact_device articulation-residence-contact-v1.ref 18432 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION') KinematicDirectClient direct_kinematic_device direct-kinematic-v1.ref 57600 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_KINEMATIC_LOADS') KinematicDirectClient direct_kinematic_loads_device direct-kinematic-loads-v1.ref 276480 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_KINEMATIC_MASS_FRAME') KinematicDirectClient direct_mass_frame_device direct-mass-frame-v1.ref 110592 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_KINEMATIC_REBIND') KinematicDirectClient direct_kinematic_rebind_case_device direct-kinematic-rebind-case-v1.ref 23040 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_KINEMATIC_CPU_TARGET') KinematicDirectClient direct_kinematic_target_device direct-kinematic-target-v1.ref 11520 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION') ArticulationMatrixClient articulation_matrices_device articulation-matrices-v1.ref 75264 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_ARTICULATION_DRIVE_MOTION') ArticulationStateClient articulation_drive_motion_device articulation-drive-motion-v1.ref 37632 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION') ArticulationStateClient articulation_state_device articulation-state-v1.ref 56960 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_ANCHOR_SLEEP') FemSleep fem_anchor_sleep fem-anchor-sleep-v1.ref 98304
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_SLEEP') SurfaceParticleClient surface_particle_sleep surface-particle-sleep-v1.ref 30720
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DIFFUSE_ORDER') ParticleDiffuseContactClient particle_diffuse_order particle-diffuse-order-v1.ref 11520
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_ARTICULATION_SUBMIT_WRITE') ArticulationMatrixClient articulation_matrices_queued articulation-matrices-v1.ref 75264 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_ARTICULATION_SUBMIT_WRITE') ArticulationStateClient articulation_state_queued articulation-state-v1.ref 56960 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_ARTICULATION_SUBMIT_WRITE') ArticulationPropertyClient articulation_properties_queued articulation-properties-v1.ref 15360 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_DETACHED_SLEEP') FemSleep fem_detached_sleep fem-detached-sleep-v1.ref 63488
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ParticleBoundaryClient particle_boundary particle-boundary-v1.ref 40960
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_LATE_SLEEP') FemSleep fem_late_sleep fem-late-sleep-v1.ref 37888
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_ARTICULATION_SUBMIT_WRITE') ArticulationResidentClient articulation_residence_queued articulation-residence-v1.ref 18944 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_ARTICULATION_RESIDENT_CONTACT' + '/DTEST_ARTICULATION_SUBMIT_WRITE') ArticulationResidentClient articulation_residence_contact_queued articulation-residence-contact-v1.ref 18432 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_ARTICULATION_MASS_FRAME' + '/DTEST_ARTICULATION_SUBMIT_WRITE') ArticulationPropertyClient articulation_mass_frames_queued articulation-mass-frames-v1.ref 128000 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_RIGID_SUBMIT_WRITE') KinematicDirectClient direct_kinematic_queued direct-kinematic-v1.ref 57600 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_KINEMATIC_LOADS' + '/DTEST_RIGID_SUBMIT_WRITE') KinematicDirectClient direct_kinematic_loads_queued direct-kinematic-loads-v1.ref 276480 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_KINEMATIC_MASS_FRAME' + '/DTEST_RIGID_SUBMIT_WRITE') KinematicDirectClient direct_mass_frame_queued direct-mass-frame-v1.ref 110592 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_KINEMATIC_REBIND' + '/DTEST_RIGID_SUBMIT_WRITE') KinematicDirectClient direct_kinematic_rebind_case_queued direct-kinematic-rebind-case-v1.ref 23040 }
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_DEVICE_MOTION' + '/DTEST_KINEMATIC_CPU_TARGET' + '/DTEST_RIGID_SUBMIT_WRITE') KinematicDirectClient direct_kinematic_target_queued direct-kinematic-target-v1.ref 11520 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_MULTITET') VolumeParticleClient volume_particle_multitet volume-particle-multitet-v1.ref 172032
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags DirectShapeClient direct_shape direct-shape-v1.ref 1792
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_RIGID_SUBMIT_WRITE' + '/DTEST_ARTICULATION_SUBMIT_WRITE') DirectShapeClient direct_shape_queued direct-shape-v1.ref 1792 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_RING') VolumeParticleClient volume_particle_ring volume-particle-ring-v1.ref 229376
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_TRANSITION_SLEEP') FemSleep fem_transition_sleep fem-transition-sleep-v1.ref 146624
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_TRANSITION_SELF') FemSleep fem_transition_self fem-transition-self-v1.ref 101120
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags DirectCcdClient direct_ccd direct-ccd-v1.ref 2880
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_RIGID_SUBMIT_WRITE' + '/DTEST_ARTICULATION_SUBMIT_WRITE') DirectCcdClient direct_ccd_queued direct-ccd-v1.ref 2880 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_SPECULATIVE_LIFETIME') DirectCcdClient direct_ccd_lifetime direct-ccd-lifetime-v1.ref 3456
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_SPECULATIVE_LIFETIME' + '/DTEST_RIGID_SUBMIT_WRITE' + '/DTEST_ARTICULATION_SUBMIT_WRITE') DirectCcdClient direct_ccd_lifetime_queued direct-ccd-lifetime-v1.ref 3456 }
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ParticleBufferCallbackClient particle_buffer_callback particle-buffer-callback-v1.ref 8192
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_BUFFER_CALLBACK_REJECT') ParticleBufferCallbackClient particle_buffer_callback_reject particle-buffer-callback-v1.ref 8192 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_BUFFER_PEER') ParticleBufferCallbackClient particle_buffer_peer particle-buffer-peer-v1.ref 11264
    if (!$cuda) { Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_BUFFER_PEER' + '/DTEST_PARTICLE_BUFFER_CALLBACK_REJECT') ParticleBufferCallbackClient particle_buffer_peer_reject particle-buffer-peer-v1.ref 11264 }
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_FILTER_LIFETIME') FemSleep fem_filter_lifetime fem-filter-lifetime-v1.ref 266240
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags BroadPhaseSelectionClient broad_phase_selection broad-phase-selection-v1.ref 61440
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_DRIVER_SLEEP') FemSleep fem_driver_sleep fem-driver-sleep-v1.ref 129024
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_DRIVER_SHAPE') FemSleep fem_driver_shape fem-driver-shape-v1.ref 129024
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_DRIVER_STRETCH') FemSleep fem_driver_stretch fem-driver-stretch-v1.ref 64512
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_FEM_DRIVER_STRETCH' + '/DTEST_FEM_DRIVER_EVERY') FemSleep fem_driver_every fem-every-v1.ref 64512
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ArticulationEventClient articulation_events articulation-events-v1.ref 36864
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags ParticleBroadPhaseClient particle_broad_phase particle-broad-phase-v1.ref 5760
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_SDK_BROAD_PHASE') VolumeLinkContactClient volume_sdk_broad_phase volume-sdk-broad-phase-v1.ref 76800
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags AggregateClient aggregate aggregate-v1.ref 12288
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SurfaceLinkClient surface_link surface-link-v1.ref 60416
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SurfaceLinkContactClient surface_link_contact surface-link-contact-v1.ref 181248
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags VolumeLinkContactClient volume_link_contact volume-link-contact-v1.ref 194560
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags VolumeLinkClient volume_link volume-link-v1.ref 81920
    if (!$cuda) {
        Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_VULKAN_REBIND') VolumeLinkClient volume_link_rebind volume-link-v1.ref 81920
    }
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SurfaceRigidFilterClient surface_rigid_filter surface-rigid-filter-v1.ref 196992
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SurfaceParticleMany surface_particle_many surface-particle-many-v1.ref 3162624
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags VolumeParticleClient volume_particle volume-particle-v1.ref 61440
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_PARTICLE_DISABLE') VolumeParticleClient volume_particle_disable volume-particle-disable-v1.ref 36864
    if (!$cuda -and (!$VulkanOnly -or $OfflineReference)) {
        $log="$build/volume_particle_capacity.log"
        & "$bin/volume_particle.exe" --capacity 2>&1 | Tee-Object -FilePath $log
        if ($LASTEXITCODE -or !(Select-String -Path $log -SimpleMatch 'VolumeParticle retry 3072') -or
            !(Select-String -Path $log -SimpleMatch 'VolumeParticle capacity passed, 3072') -or
            (Select-String -Path $log -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) { throw 'Volume particle capacity test failed' }
        $log="$build/volume_particle_multitet_capacity.log"
        & "$bin/volume_particle_multitet.exe" --capacity 2>&1 | Tee-Object -FilePath $log
        if ($LASTEXITCODE -or !(Select-String -Path $log -SimpleMatch 'Mode 74 overflow status=20 unchanged=1') -or
            !(Select-String -Path $log -SimpleMatch 'Mode 75 overflow status=20 unchanged=1') -or !(Select-String -Path $log -SimpleMatch 'VolumeParticle retry 3584') -or
            !(Select-String -Path $log -SimpleMatch 'VolumeParticle capacity passed, 3584') -or
            (Select-String -Path $log -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) { throw 'Volume multi-tet particle capacity test failed' }
        $log="$build/volume_particle_ring_capacity.log"
        & "$bin/volume_particle_ring.exe" --capacity 2>&1 | Tee-Object -FilePath $log
        if ($LASTEXITCODE -or !(Select-String -Path $log -SimpleMatch 'Mode 586 overflow status=20 unchanged=1') -or
            !(Select-String -Path $log -SimpleMatch 'Mode 587 overflow status=20 unchanged=1') -or !(Select-String -Path $log -SimpleMatch 'VolumeParticle retry 4096') -or
            !(Select-String -Path $log -SimpleMatch 'VolumeParticle capacity passed, 4096') -or
            (Select-String -Path $log -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) { throw 'Volume ring particle capacity test failed' }
    }
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SurfaceFlagClient surface_flags surface-flags-v1.ref 356352
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_CONTACTS') SurfaceVolumeClient surface_volume_contacts surface-volume-contacts-v1.ref 103936
    Invoke-UtilityClient $Backend $sdk $bin ($clientFlags + '/DTEST_MIXED_FILTER') SurfaceVolumeClient surface_volume_filter surface-volume-filter-v1.ref 148480
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SurfaceVolumeClient surface_volume surface-volume-v2.ref 74240
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SurfaceKinematicClient surface_kinematic surface-kinematic-v1.ref 466944
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags SDFBuilderRegression sdf_builder sdf-builder-v1.ref 2012672
    Invoke-UtilityClient $Backend $sdk $bin $clientFlags DeformableSkinningClient skinning deformable-skinning-v1.ref 1588620
    # Avoid truncating or exclusively locking a trace used by offline replays.
    $runId = [Guid]::NewGuid().ToString('N')
    $bp = Join-Path $build "bp-$runId.partial"
    $scene = Join-Path $build "scene-$runId.partial"
    $clientTrace = Join-Path $build "particle-scene-$runId.partial"
    try {
        & "$bin/particle_client.exe" $clientTrace 2>&1 | Tee-Object -FilePath "$build/particle_client.log"
        if ($LASTEXITCODE -or (Get-Item $clientTrace).Length -ne 7324400 -or
            (Select-String -Path "$build/particle_client.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) {
            throw "See $build/particle_client.log"
        }
        [System.IO.File]::Move($clientTrace, "$build/particle-scene-v4.trace", $true)
        & "$bin/bp.exe" $bp $scene 2>&1 | Tee-Object -FilePath "$build/bp.log"
        if ($LASTEXITCODE -or (Select-String -Path "$build/bp.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) {
            throw "See $build/bp.log"
        }
        if (!$cuda) {
            # Never reuse a device-owned trace left by an earlier run.
            if (!(Test-Path -LiteralPath "$scene.direct" -PathType Leaf) -or
                !(Get-Item -LiteralPath "$scene.direct").Length) { throw 'Missing Direct scene trace' }
            [System.IO.File]::Move("$scene.direct", "$build/scene.trace.direct", $true)
        }
        [System.IO.File]::Move($bp, "$build/bp.trace", $true)
        [System.IO.File]::Move($scene, "$build/scene.trace", $true)
    } finally {
        foreach ($path in $bp,$scene,"$scene.direct",$clientTrace) {
            if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path }
        }
    }
}
function New-ParticlePrimitiveReference {
    $build="$OutputRoot/cuda"
    $unit=Get-Content "$build/compile_commands.json" -Raw | ConvertFrom-Json |
        Where-Object { $_.file -match '[/\\]cudaParticleSystem\.cu$' } | Select-Object -First 1
    if(!$unit){ throw 'CUDA particle narrow phase compile information missing' }
    $flags = [regex]::Matches($unit.command,'(?:-I|-D)(?:"[^"]+"|[^ ]+)') | ForEach-Object { $_.Value.Replace('"','') }
    $dir=Split-Path -Parent $unit.file
    $bin=(Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    $particles=(Get-ChildItem $build -Recurse -Filter 'particlesystem.cu.obj').FullName
    $diffuse=(Get-ChildItem $build -Recurse -Filter 'diffuseParticles.cu.obj').FullName
    nvcc "-I$dir" -use_fast_math -std=c++17 "-arch=sm_$CudaArch" -Xcompiler=-MD @flags -c "$PSScriptRoot/ParticlePrimitiveReference.cu" -o "$build/particle-primitive.obj"
    if($LASTEXITCODE){throw 'Particle primitive driver compilation failed'}
    link /nologo "$build/particle-primitive.obj" $diffuse $particles "$env:CUDA_PATH/lib/x64/cudart.lib" "/LIBPATH:$bin" PhysXFoundation_64.lib PhysXCommon_64.lib "/out:$bin/particle-primitive.exe"
    if($LASTEXITCODE){throw 'Particle primitive reference link failed'}
    $pending=Join-Path $build ("primitives-" + [Guid]::NewGuid().ToString('N') + ".partial")
    & "$bin/particle-primitive.exe" $pending
    if($LASTEXITCODE){throw 'Particle primitive reference execution failed'}
    [IO.File]::Move($pending,"$build/particle-primitives.ref",$true)
}
function New-ParticleBoxReference {
    $build="$OutputRoot/cuda"
    $bin=(Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    $sdk="$Workspace/upstream/PhysX/physx"
    cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG /DTEST_CUDA "/I$sdk/include" "$PSScriptRoot/ParticleBoxReference.cpp" "/Fo$build/particle-box.obj" "/Fe$bin/particle-box.exe" /link "/LIBPATH:$bin" PhysXCooking_64.lib PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXExtensions_static_64.lib
    if($LASTEXITCODE){throw 'Particle box CUDA client build failed'}
    python -I "$PSScriptRoot/ParticleLinkDiagnostic.py" "$build" "$bin"
    if($LASTEXITCODE){throw 'CUDA particle articulation references failed'}
    $pending=Join-Path $build ("box-" + [Guid]::NewGuid().ToString('N') + ".partial")
    $pairs="$pending.pairs"
    $hulls="$pending.hulls"
    $cores="$pending.cores"
    $surfaces="$pending.surfaces"
    $fields="$pending.fields"
    & "$bin/particle-box.exe" $pending $pairs $hulls $cores $surfaces $fields
    if($LASTEXITCODE){throw 'Particle box CUDA client failed'}
    [IO.File]::Move($pending,"$build/particle-box-v2.ref",$true)
    [IO.File]::Move($pairs,"$build/particle-pair-modes-v4.ref",$true)
    [IO.File]::Move($hulls,"$build/particle-hulls-v1.ref",$true)
    [IO.File]::Move($fields,"$build/particle-sdf-v2.ref",$true)
    [IO.File]::Move($surfaces,"$build/particle-meshes-v1.ref",$true)
    [IO.File]::Move($cores,"$build/particle-cores-v1.ref",$true)
}
$volumePartnerFiles = [ordered]@{
    pair     = @("volume-pair-v2.ref",442368)
    plane    = @("volume-floor-v1.ref",294912)
    sphere   = @("volume-sphere-v1.ref",331776)
    mixed    = @("volume-blend-v1.ref",442368)
    filtered = @("volume-static-filter-v1.ref",147456)
    capsule  = @("volume-capsule-v1.ref",442368)
    box      = @("volume-box-v1.ref",442368)
    hull     = @("volume-hull-v1.ref",589824)
    hullpair = @("volume-hull-pair-v1.ref",147456)
    mesh     = @("volume-mesh-v1.ref",442368)
    field    = @("volume-field-v1.ref",442368)
    interior = @("volume-interior-v1.ref",1867520)
    sdf      = @("volume-sdf-v1.ref",589824)
    sdfpair  = @("volume-sdf-pair-v1.ref",147456)
    compound = @("volume-compound-v1.ref",1802240)
    tetpair = @("volume-tet-pair-v1.ref",2359296)
    tetrepeat = @("volume-tet-pair-repeat-v1.ref",2359296)
    moving = @("volume-moving-v1.ref",2162688)
    anchorpair = @("volume-anchor-pair-v1.ref",589824)
    anchor = @("volume-anchor-v1.ref",589824)
    anchoridentity = @("volume-anchor-identity-v1.ref",589824)
    anchorretain = @("volume-anchor-retain-v1.ref",589824)
    dynamic = @("volume-dynamic-v1.ref",1441792)
    kinematic = @("volume-kinematic-v1.ref",1474560)
    driverfilter = @("volume-driver-filter-v1.ref",589824)
    drivermask = @("volume-driver-field-mask-v1.ref",36864)
}

function New-VolumeSceneReference {
    $build="$OutputRoot/cuda"
    $bin=(Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$Workspace/upstream/PhysX/physx/include" "$PSScriptRoot/VolumeSceneReference.cpp" "/Fo$build/volume.obj" "/Fe$bin/volume.exe" /link "/LIBPATH:$bin" PhysXCooking_64.lib PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXExtensions_static_64.lib
    if($LASTEXITCODE) {throw 'FEM compile failed'}
    $ref="$build/volume-v2.ref"
    $tmp="$build/volume-$([guid]::NewGuid().ToString('N')).partial"
    & "$bin/volume.exe" $tmp --extended "$tmp.reports" 2>&1 | Tee-Object -FilePath "$tmp.log"
    if($LASTEXITCODE -or (Select-String -LiteralPath "$tmp.log" -Pattern 'error|warning|failed|VUID-|SYNC-HAZARD')){throw 'FEM CUDA runtime failed'}
    if((Get-Item $tmp).Length -ne 3882432 -or (Get-Item "$tmp.reports").Length -ne 24576){throw 'Incomplete CUDA volume scene trace'}
    & "$bin/volume.exe" "$tmp.sleep" --sleep 2>&1 | Tee-Object -FilePath "$tmp.sleep.log"
    if($LASTEXITCODE -or (Select-String -LiteralPath "$tmp.sleep.log" -Pattern 'error|warning|failed') -or
       (Get-Item "$tmp.sleep").Length -ne 1253952){throw 'Incomplete CUDA volume sleep trace'}
    & "$bin/volume.exe" "$tmp.targets" --targets 2>&1 | Tee-Object -FilePath "$tmp.targets.log"
    if($LASTEXITCODE -or (Select-String -LiteralPath "$tmp.targets.log" -Pattern 'error|warning|failed') -or
       (Get-Item "$tmp.targets").Length -ne 426560){throw 'Incomplete CUDA volume targets trace'}
    [IO.File]::Move("$tmp.targets","$build/volume-targets-v1.ref",$true)
    [IO.File]::Move("$tmp.sleep","$build/volume-sleep-v2.ref",$true)
    [IO.File]::Move("$tmp.reports","$build/volume-reports-v1.ref",$true)
    [IO.File]::Move($tmp,$ref,$true)
    python -I "$PSScriptRoot/VolumeStressDiagnostic.py" "$build" "$bin"
    if($LASTEXITCODE){throw 'FEM CUDA scene stress diagnostic failed'}
    & "$bin/volume.exe" $tmp --self "$tmp.reports" 2>&1 | Tee-Object -FilePath "$tmp.self.log"
    if($LASTEXITCODE -or (Select-String -LiteralPath "$tmp.self.log" -Pattern 'error|warning|failed') -or
       (Get-Item $tmp).Length -ne 67680 -or (Get-Item "$tmp.reports").Length -ne 4096) {
        throw 'Incomplete CUDA volume self collision trace'
    }
    [IO.File]::Move($tmp,"$build/volume-self-v1.ref",$true)
    [IO.File]::Move("$tmp.reports","$build/volume-self-reports-v1.ref",$true)
    & "$bin/volume.exe" $tmp --filters "$tmp.reports" 2>&1 | Tee-Object -FilePath "$tmp.filters.log"
    if($LASTEXITCODE -or (Select-String -LiteralPath "$tmp.filters.log" -Pattern 'error|warning|failed') -or
       (Get-Item $tmp).Length -ne 67680 -or (Get-Item "$tmp.reports").Length -ne 4096) {
        throw 'Incomplete CUDA volume element filter trace'
    }
    [IO.File]::Move($tmp,"$build/volume-filter-v1.ref",$true)
    [IO.File]::Move("$tmp.reports","$build/volume-filter-reports-v1.ref",$true)
    & "$bin/volume.exe" $tmp --grid "$tmp.reports" 2>&1 | Tee-Object -FilePath "$tmp.grid.log"
    if($LASTEXITCODE -or (Select-String -LiteralPath "$tmp.grid.log" -Pattern 'error|warning|failed') -or
       (Get-Item $tmp).Length -ne 3079344 -or (Get-Item "$tmp.reports").Length -ne 2048) {
        throw 'Incomplete CUDA volume grid trace'
    }
    [IO.File]::Move($tmp,"$build/volume-grid-v1.ref",$true)
    [IO.File]::Move("$tmp.reports","$build/volume-grid-reports-v1.ref",$true)
    python -I "$PSScriptRoot/VolumeStressDiagnostic.py" "$build" "$bin" --grid
    if($LASTEXITCODE){throw 'FEM CUDA grid stress diagnostic failed'}
    cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$Workspace/upstream/PhysX/physx/include" "$PSScriptRoot/VolumePairReference.cpp" "/Fo$build/volumepair.obj" "/Fe$bin/volumepair.exe" /link "/LIBPATH:$bin" PhysXCooking_64.lib PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXExtensions_static_64.lib
    if($LASTEXITCODE) {throw 'FEM compile failed'}
    $probe="$build/sdf-texture"
    nvcc -std=c++17 "-arch=sm_$CudaArch" -O3 "$PSScriptRoot/SDFTextureReference.cu" -o "$probe.exe"
    if($LASTEXITCODE) { throw "SDF texture reference compilation failed" }
    & "$probe.exe" "$tmp.texture"
    if($LASTEXITCODE -or (Get-Item "$tmp.texture").Length -ne 4456448) { throw "SDF texture capture failed" }
    [IO.File]::Move("$tmp.texture","$build/sdf-texture-v1.ref",$true)
    foreach($kind in $volumePartnerFiles.Keys) {
        $name,$bytes=$volumePartnerFiles[$kind]
        $log="$tmp.$kind.log"
        $case=if($kind -eq "tetrepeat"){"tetpair"}else{$kind}
        & "$bin/volumepair.exe" $tmp "--$case" *> $log
        if($LASTEXITCODE -or (Select-String -LiteralPath $log -Pattern 'error|warning|failed') -or
           (Get-Item $tmp).Length -ne $bytes) {throw "Incomplete CUDA volume $kind trace"}
        [IO.File]::Move($tmp,"$build/$name",$true)
    }
    python -I "$PSScriptRoot/VolumeSdfDiagnostic.py" "$build" "$bin"
    if($LASTEXITCODE){throw 'FEM CUDA SDF material diagnostic failed'}
}

$surfaceBytes=[ordered]@{Motion=49446480; Damping=6087904; Membrane=10703328; Shell=10213328; Contact=12193192}

function New-SurfaceSceneReference {
    $build="$OutputRoot/cuda"
    $bin=(Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$Workspace/upstream/PhysX/physx/include" "$PSScriptRoot/SurfaceReference.cpp" "/Fo$build/surface-scene.obj" "/Fe$bin/surface-scene.exe" /link "/LIBPATH:$bin" PhysXCooking_64.lib PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXExtensions_static_64.lib
    if($LASTEXITCODE){throw 'CUDA surface scene build failed'}
    $file="$build/surface-scene-v1.ref"
    $tmp="$file.$([guid]::NewGuid().ToString('N')).partial"
    & "$bin/surface-scene.exe" $tmp
    if($LASTEXITCODE -or (Get-Item -LiteralPath $tmp).Length -ne 4036608){throw 'CUDA surface scene capture failed'}
    [IO.File]::Move($tmp,$file,$true)
}

$surfacePairReferences = [ordered]@{
    'surface-pair-v1.ref' = 720896
    'surface-pair-near-v1.ref' = 720896
    'surface-stitch-v1.ref' = 1441792
    'surface-patch-v1.ref' = 10092544
    'surface-maskduo-v1.ref' = 720896
    'surface-masktrio-v1.ref' = 540672
}
function New-SurfacePairReference {
    $build="$OutputRoot/cuda"
    $bin=(Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$Workspace/upstream/PhysX/physx/include" "$PSScriptRoot/SurfacePairReference.cpp" "/Fo$build/surface-pair.obj" "/Fe$bin/surface-pair.exe" /link "/LIBPATH:$bin" PhysXCooking_64.lib PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXExtensions_static_64.lib
    if($LASTEXITCODE){throw 'CUDA surface pair collision build failed'}
    foreach($entry in $surfacePairReferences.GetEnumerator()) {
        $file=Join-Path $build $entry.Key
        $tmp="$file.$([guid]::NewGuid().ToString('N')).partial"
        $case=switch ($entry.Key) {
            'surface-pair-v1.ref' {'0'}
            'surface-pair-near-v1.ref' {'1'}
            'surface-stitch-v1.ref' {'2'}
            'surface-patch-v1.ref' {'3'}
            'surface-maskduo-v1.ref' {'4'}
            'surface-masktrio-v1.ref' {'5'}
            default {throw "Unexpected surface reference"}
        }
        & "$bin/surface-pair.exe" $tmp $case
        if($LASTEXITCODE -or (Get-Item -LiteralPath $tmp).Length -ne $entry.Value){throw "CUDA surface pair capture failed: $file"}
        [IO.File]::Move($tmp,$file,$true)
    }
}

$surfacePinReferences = [ordered]@{
    'surface-world-v1.ref' = 360448
    'surface-static-v1.ref' = 360448
    'surface-offset-v1.ref' = 360448
    'surface-floor-v1.ref' = 360448
    'surface-corner-v1.ref' = 360448
    'surface-corner-repeat-v1.ref' = 360448
    'surface-ball-v1.ref' = 360448
    'surface-net-v1.ref' = 2523136
    'surface-net-repeat-v1.ref' = 2523136
    'surface-far-v1.ref' = 2523136
    'surface-capsule-v1.ref' = 360448
    'surface-maskplane-v1.ref' = 360448
    'surface-maskball-v1.ref' = 360448
    'surface-maskcapsule-v1.ref' = 360448
    'surface-masknet-v1.ref' = 2523136
    'surface-box-v1.ref' = 360448
    'surface-tilt-v1.ref' = 360448
    'surface-boxnet-v1.ref' = 2523136
    'surface-maskbox-v1.ref' = 360448
    'surface-maskboxnet-v1.ref' = 2523136
    'surface-boxnet-repeat-v1.ref' = 2523136
    'surface-maskboxnet-repeat-v1.ref' = 2523136
    'surface-hull-v1.ref' = 360448
    'surface-prism-v1.ref' = 360448
    'surface-cap-v1.ref' = 360448
    'surface-hullnet-v1.ref' = 2523136
    'surface-maskprism-v1.ref' = 360448
    'surface-maskhullnet-v1.ref' = 2523136
    'surface-hullnet-repeat-v1.ref' = 2523136
    'surface-maskhullnet-repeat-v1.ref' = 2523136
    'surface-cap-repeat-v1.ref' = 360448
    'surface-ground-v1.ref' = 360448
    'surface-groundmirror-v1.ref' = 360448
    'surface-tiles-v1.ref' = 360448
    'surface-tilesnet-v1.ref' = 2523136
    'surface-height-v1.ref' = 360448
    'surface-heightnet-v1.ref' = 2523136
    'surface-masktiles-v1.ref' = 360448
    'surface-maskheight-v1.ref' = 360448
    'surface-masktilesnet-v1.ref' = 2523136
    'surface-maskheightnet-v1.ref' = 2523136
    'surface-tilesnet-repeat-v1.ref' = 2523136
    'surface-heightnet-repeat-v1.ref' = 2523136
    'surface-fieldsurface-v1.ref' = 360448
    'surface-fieldnet-v1.ref' = 2523136
    'surface-maskfieldsurface-v1.ref' = 360448
    'surface-maskfieldnet-v1.ref' = 2523136
    'surface-fieldnet-repeat-v1.ref' = 2523136
    'surface-maskfieldnet-repeat-v1.ref' = 2523136
}
function New-SurfacePinReference {
    $build="$OutputRoot/cuda"
    $bin=(Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$Workspace/upstream/PhysX/physx/include" "$PSScriptRoot/SurfacePinReference.cpp" "/Fo$build/surface-pin.obj" "/Fe$bin/surface-pin.exe" /link "/LIBPATH:$bin" PhysXCooking_64.lib PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXExtensions_static_64.lib
    if($LASTEXITCODE){throw 'CUDA surface pin build failed'}
    foreach($entry in $surfacePinReferences.GetEnumerator()) {
        $file=Join-Path $build $entry.Key
        $tmp="$file.$([guid]::NewGuid().ToString('N')).partial"
        $case=switch ($entry.Key) {
            'surface-world-v1.ref' {'0'}
            'surface-static-v1.ref' {'1'}
            'surface-offset-v1.ref' {'2'}
            'surface-floor-v1.ref' {'3'}
            'surface-corner-v1.ref' {'4'}
            'surface-corner-repeat-v1.ref' {'4'}
            'surface-ball-v1.ref' {'6'}
            'surface-net-v1.ref' {'7'}
            'surface-net-repeat-v1.ref' {'7'}
            'surface-far-v1.ref' {'9'}
            'surface-capsule-v1.ref' {'10'}
            'surface-maskplane-v1.ref' {'11'}
            'surface-maskball-v1.ref' {'12'}
            'surface-maskcapsule-v1.ref' {'13'}
            'surface-masknet-v1.ref' {'14'}
            'surface-box-v1.ref' {'15'}
            'surface-tilt-v1.ref' {'16'}
            'surface-boxnet-v1.ref' {'17'}
            'surface-maskbox-v1.ref' {'18'}
            'surface-maskboxnet-v1.ref' {'19'}
            'surface-boxnet-repeat-v1.ref' {'17'}
            'surface-maskboxnet-repeat-v1.ref' {'19'}
            'surface-hull-v1.ref' {'22'}
            'surface-prism-v1.ref' {'23'}
            'surface-cap-v1.ref' {'24'}
            'surface-hullnet-v1.ref' {'25'}
            'surface-maskprism-v1.ref' {'26'}
            'surface-maskhullnet-v1.ref' {'27'}
            'surface-hullnet-repeat-v1.ref' {'25'}
            'surface-maskhullnet-repeat-v1.ref' {'27'}
            'surface-cap-repeat-v1.ref' {'24'}
            'surface-ground-v1.ref' {'31'}
            'surface-groundmirror-v1.ref' {'48'}
            'surface-tiles-v1.ref' {'32'}
            'surface-tilesnet-v1.ref' {'33'}
            'surface-height-v1.ref' {'34'}
            'surface-heightnet-v1.ref' {'35'}
            'surface-masktiles-v1.ref' {'36'}
            'surface-maskheight-v1.ref' {'37'}
            'surface-masktilesnet-v1.ref' {'38'}
            'surface-maskheightnet-v1.ref' {'39'}
            'surface-tilesnet-repeat-v1.ref' {'33'}
            'surface-heightnet-repeat-v1.ref' {'35'}
            'surface-fieldsurface-v1.ref' {'42'}
            'surface-fieldnet-v1.ref' {'43'}
            'surface-maskfieldsurface-v1.ref' {'44'}
            'surface-maskfieldnet-v1.ref' {'45'}
            'surface-fieldnet-repeat-v1.ref' {'43'}
            'surface-maskfieldnet-repeat-v1.ref' {'45'}
            default {throw "Unexpected surface reference"}
        }
        & "$bin/surface-pin.exe" $tmp $case
        if($LASTEXITCODE -or (Get-Item -LiteralPath $tmp).Length -ne $entry.Value){throw "CUDA surface pin capture failed: $file"}
        [IO.File]::Move($tmp,$file,$true)
    }
}

$surfaceSelfReferences = [ordered]@{
    'surface-self-v1.ref' = 327680
    'surface-maskself-v1.ref' = 327680
    'surface-maskcontrol-v1.ref' = 327680
    'surface-maskreset-v1.ref' = 327680
    'surface-grid-v1.ref' = 917504
    'surface-grid-repeat-v1.ref' = 917504
    'surface-layers-v1.ref' = 6324224
    'surface-layers-repeat-v1.ref' = 6324224
}
function New-SurfaceSelfReference {
    $build="$OutputRoot/cuda"
    $bin=(Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    cl /nologo /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$Workspace/upstream/PhysX/physx/include" "$PSScriptRoot/SurfaceSelfReference.cpp" "/Fo$build/surface-self.obj" "/Fe$bin/surface-self.exe" /link "/LIBPATH:$bin" PhysXCooking_64.lib PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXExtensions_static_64.lib
    if($LASTEXITCODE){throw 'CUDA surface self collision build failed'}
    foreach($entry in $surfaceSelfReferences.GetEnumerator()) {
        $file=Join-Path $build $entry.Key
        $tmp="$file.$([guid]::NewGuid().ToString('N')).partial"
        $case=switch -Wildcard ($entry.Key) {
            'surface-maskself-v1.ref' {'maskself'}
            'surface-maskcontrol-v1.ref' {'maskcontrol'}
            'surface-maskreset-v1.ref' {'maskreset'}
            'surface-layers-*' {'layers'}
            'surface-grid-*' {'grid'}
            default {'pair'}
        }
        & "$bin/surface-self.exe" $tmp $case
        if($LASTEXITCODE -or (Get-Item -LiteralPath $tmp).Length -ne $entry.Value){throw "CUDA surface self capture failed: $file"}
        [IO.File]::Move($tmp,$file,$true)
    }
}

function New-SurfaceReference([ValidateSet('Motion','Damping','Membrane','Shell','Contact')] [string]$kind) {
    $build="$OutputRoot/cuda"
    $kernel="FEMCloth.cu"
    $unit=Get-Content "$build/compile_commands.json" -Raw | ConvertFrom-Json |
        Where-Object { [IO.Path]::GetFileName($_.file) -eq $kernel } | Select-Object -First 1
    if(!$unit){throw 'CUDA surface compile information missing'}
    $flags=[regex]::Matches($unit.command,'(?:-I|-D)(?:"[^"]+"|[^ ]+)') | ForEach-Object { $_.Value.Replace('"','') }
    $bin=(Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    $objects=(Get-ChildItem "$build/sdk_gpu_source_bin" -Recurse -Include "FEMCloth.cu.obj","FEMClothExternalSolve.cu.obj").FullName
    if($objects.Count -ne 2){throw 'Missing CUDA surface kernels'}
    $name="surface-"+$kind.ToLowerInvariant()
    nvcc -use_fast_math -std=c++17 "-arch=sm_$CudaArch" -Xcompiler=-MD @flags -c "$PSScriptRoot/Surface${kind}Reference.cu" -o "$build/$name.obj"
    if($LASTEXITCODE){throw 'CUDA surface driver compile failed'}
    link /nologo "$build/$name.obj" $objects "$env:CUDA_PATH/lib/x64/cudart.lib" "/LIBPATH:$bin" PhysXFoundation_64.lib PhysXCommon_64.lib "/out:$bin/$name.exe"
    if($LASTEXITCODE){throw 'CUDA surface driver link failed'}
    $tmp=Join-Path $build ($name+"-"+[Guid]::NewGuid().ToString('N')+".partial")
    & "$bin/$name.exe" $tmp
    $bytes=$surfaceBytes[$kind]
    if($LASTEXITCODE -or (Get-Item $tmp).Length -ne $bytes){throw "CUDA surface $kind capture failed"}
    [IO.File]::Move($tmp,"$build/$name-v1.ref",$true)
}

function New-VolumeReference([ValidateSet("Motion","Elastic","Voxel","Stress","Tree","Response")] [string]$kind) {
    $build="$OutputRoot/cuda"
    $kernel=if($kind -in "Tree","Response"){"softBody.cu"}else{"softBodyGM.cu"}
    $unit=Get-Content "$build/compile_commands.json" -Raw | ConvertFrom-Json |
        Where-Object { [IO.Path]::GetFileName($_.file) -eq $kernel } | Select-Object -First 1
    if(!$unit){throw 'CUDA volume compile information missing'}
    $flags=[regex]::Matches($unit.command,'(?:-I|-D)(?:"[^"]+"|[^ ]+)') | ForEach-Object { $_.Value.Replace('"','') }
    $bin=(Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    $objects=(Get-ChildItem "$build/sdk_gpu_source_bin" -Recurse -Filter "$kernel.obj").FullName
    if($kind -eq "Response") {
        $objects=(Get-ChildItem "$build/sdk_gpu_source_bin" -Recurse -Include "softBody.cu.obj","softbodySoftbodyMidPhase.cu.obj","softbodyPrimitives.cu.obj").FullName
        if($objects.Count -ne 3){throw 'Missing CUDA volume contact kernels'}
    }
    $name="volume-"+$kind.ToLowerInvariant()
    nvcc -use_fast_math -std=c++17 "-arch=sm_$CudaArch" -Xcompiler=-MD @flags -c "$PSScriptRoot/Volume${kind}Reference.cu" -o "$build/$name.obj"
    if($LASTEXITCODE){throw 'CUDA volume driver compile failed'}
    link /nologo "$build/$name.obj" $objects "$env:CUDA_PATH/lib/x64/cudart.lib" "/LIBPATH:$bin" PhysXFoundation_64.lib PhysXCommon_64.lib "/out:$bin/$name.exe"
    if($LASTEXITCODE){throw 'CUDA volume driver link failed'}
    $tmp=Join-Path $build ($name+"-"+[Guid]::NewGuid().ToString('N')+".partial")
    & "$bin/$name.exe" $tmp
    if($LASTEXITCODE){throw 'CUDA volume driver failed'}
    [IO.File]::Move($tmp,"$build/${name}-v1.ref",$true)
    if($kind -eq "Stress"){
        & "$bin/$name.exe" $tmp --limit
        if($LASTEXITCODE){throw 'CUDA volume stress endpoint failed'}
        [IO.File]::Move($tmp,"$build/volume-limit-v1.ref",$true)
    }
}

function New-ParticleConstraintReference {
    $build="$OutputRoot/cuda"
    $unit=Get-Content "$build/compile_commands.json" -Raw | ConvertFrom-Json |
        Where-Object { $_.file -match '[/\\]particlesystem\.cu$' } | Select-Object -First 1
    if(!$unit){ throw 'Particle solver compile information missing' }
    $flags=[regex]::Matches($unit.command,'(?:-I|-D)(?:"[^"]+"|[^ ]+)') | ForEach-Object { $_.Value.Replace('"','') }
    $bin=(Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    $particles=(Get-ChildItem "$build/sdk_gpu_source_bin" -Recurse -Filter 'particlesystem.cu.obj').FullName
    $reduce=(Get-ChildItem "$build/sdk_gpu_source_bin" -Recurse -Filter 'rigidDeltaAccum.cu.obj').FullName
    nvcc -use_fast_math -std=c++17 "-arch=sm_$CudaArch" -Xcompiler=-MD @flags -c "$PSScriptRoot/ParticleConstraintReference.cu" -o "$build/particle-constraint.obj"
    if($LASTEXITCODE){throw 'Particle constraint driver compilation failed'}
    link /nologo "$build/particle-constraint.obj" $particles $reduce "$env:CUDA_PATH/lib/x64/cudart.lib" "/LIBPATH:$bin" PhysXFoundation_64.lib PhysXCommon_64.lib "/out:$bin/particle-constraint.exe"
    if($LASTEXITCODE){throw 'Particle constraint reference link failed'}
    $pending=Join-Path $build ("constraints-" + [Guid]::NewGuid().ToString('N') + ".partial")
    & "$bin/particle-constraint.exe" "$build/particle-primitives.ref" $pending
    if($LASTEXITCODE){throw 'Particle constraint reference execution failed'}
    [IO.File]::Move($pending,"$build/particle-constraints.ref",$true)
}
function New-ParticleReference {
    $build = "$OutputRoot/cuda"
    $db = Get-Content "$build/compile_commands.json" -Raw | ConvertFrom-Json
    $unit = $db | Where-Object { $_.file -match '[/\\]particlesystem\.cu$' } | Select-Object -First 1
    if (!$unit) { throw 'CUDA particle compile information missing' }
    $flags = [regex]::Matches($unit.command,'(?:-I|-D)(?:"[^"]+"|[^ ]+)') | ForEach-Object { $_.Value.Replace('"','') }
    $objects = (Get-ChildItem $build -Recurse -Filter 'particlesystem.cu.obj').FullName
    $radix = (Get-ChildItem $build -Recurse -Filter 'radixSortImpl.cu.obj').FullName
    $bin = (Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    # Retain the original object for raw results. In the diagnostic kernel
    # change only the first velocity lookup to use the first neighbor.
    $source = Get-Content -Raw -LiteralPath $unit.file
    $start = $source.IndexOf('template <bool shouldComputePotentials>')
    $end = $source.IndexOf('__device__ inline PxReal WCohesion')
    if ($start -lt 0 -or $end -le $start) { throw 'Missing pinned density kernel' }
    $control = $source.Substring($start,$end-$start)
    $first = 'vjNext = PxLoad3(sortedNewVelocities[collisionIndex[offset]])'
    if ($control.Split($first,[StringSplitOptions]::None).Count -ne 2) { throw 'Unexpected first velocity lookup' }
    $control.Replace($first,'vjNext = PxLoad3(sortedNewVelocities[collisionIndex[p]])').Replace('ps_calculateDensityAndPotentialLaunch','controlDensityLaunch') |
        Set-Content "$build/ParticleDensityControl.inl" -Encoding utf8NoBOM
    $particleDir = Split-Path -Parent $unit.file
    nvcc "-I$build" "-I$particleDir" -use_fast_math -std=c++17 "-arch=sm_$CudaArch" -Xcompiler=-MD @flags -c "$PSScriptRoot/ParticleReference.cu" -o "$build/particle-driver.obj"
    if ($LASTEXITCODE) { throw 'CUDA particle driver compilation failed' }
    link /nologo "$build/particle-driver.obj" $objects $radix "$env:CUDA_PATH/lib/x64/cudart.lib" "/LIBPATH:$bin" PhysXFoundation_64.lib PhysXCommon_64.lib "/out:$bin/particle-reference.exe"
    if ($LASTEXITCODE) { throw 'Particle reference link failed' }
    $pending = Join-Path $build ("particles-" + [Guid]::NewGuid().ToString('N') + ".partial")
    try {
        & "$bin/particle-reference.exe" $pending
        if ($LASTEXITCODE) { throw 'Particle reference execution failed' }
        [System.IO.File]::Move($pending, "$build/particles.ref", $true)
    } finally {
        if (Test-Path -LiteralPath $pending) { Remove-Item -LiteralPath $pending }
    }
}
function Invoke-ParticleRegression {
    $build = "$OutputRoot/vk"
    $sdk = "$Workspace/engine/physx"
    $bin = (Get-ChildItem "$build/lib/bin/*/release/PhysX_64.dll").DirectoryName
    $primitiveRef=Join-Path (Split-Path -Parent ([IO.Path]::GetFullPath($ParticleReference))) 'particle-primitives.ref'
    if(!(Test-Path -LiteralPath $primitiveRef -PathType Leaf)) { throw "Particle primitive reference required next to particles.ref: $primitiveRef" }
    $volumeRef=Join-Path (Split-Path -Parent $primitiveRef) 'volume-v2.ref'
    if(!(Test-Path -LiteralPath $volumeRef -PathType Leaf) -or (Get-Item $volumeRef).Length -ne 3882432) {
        throw "Missing or truncated CUDA volume scene reference: $volumeRef"
    }
    $targetsRef=Join-Path (Split-Path -Parent $primitiveRef) 'volume-targets-v1.ref'
    if(!(Test-Path -LiteralPath $targetsRef -PathType Leaf) -or (Get-Item $targetsRef).Length -ne 426560) {
        throw "Missing or truncated CUDA volume targets trace: $targetsRef"
    }
    $sleepRef=Join-Path (Split-Path -Parent $primitiveRef) 'volume-sleep-v2.ref'
    if(!(Test-Path -LiteralPath $sleepRef -PathType Leaf) -or (Get-Item $sleepRef).Length -ne 1253952) {
        throw "Missing or truncated CUDA volume sleep trace: $sleepRef"
    }
    $reportsRef=Join-Path (Split-Path -Parent $primitiveRef) 'volume-reports-v1.ref'
    if(!(Test-Path -LiteralPath $reportsRef -PathType Leaf) -or (Get-Item $reportsRef).Length -ne 24576) {
        throw "Missing or truncated CUDA volume reports: $reportsRef"
    }
    foreach($entry in ($surfaceSelfReferences+$surfacePairReferences+$surfacePinReferences).GetEnumerator()) {
        $file=Join-Path (Split-Path -Parent $primitiveRef) $entry.Key
        if(!(Test-Path -LiteralPath $file -PathType Leaf) -or (Get-Item $file).Length -ne $entry.Value){
            throw "Missing or truncated CUDA surface self collision: $file"
        }
    }
    $surfaceScene=Join-Path (Split-Path -Parent $primitiveRef) 'surface-scene-v1.ref'
    if(!(Test-Path -LiteralPath $surfaceScene -PathType Leaf) -or (Get-Item $surfaceScene).Length -ne 4036608){
        throw "Missing or truncated CUDA surface scene: $surfaceScene"
    }
    foreach($kind in $surfaceBytes.Keys) {
        $name="surface-"+$kind.ToLowerInvariant()+"-v1.ref"
        $path=Join-Path (Split-Path -Parent $primitiveRef) $name
        $bytes=$surfaceBytes[$kind]
        if(!(Test-Path -LiteralPath $path -PathType Leaf) -or (Get-Item $path).Length -ne $bytes){
            throw "Missing or truncated CUDA surface reference $path"
        }
        $shader=spirv-dis "$build/vulkan/Surface$kind.spv"
        if($LASTEXITCODE -or !($shader -match ' Fma ') -or !($shader -match 'OpAtomicOr') -or
           ($shader -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform') -or
           ($kind -eq "Motion" -and !($shader -match 'OpAtomicUMax')) -or
           ($kind -eq "Contact" -and (!($shader -match 'OpAtomicExchange') -or !($shader -match 'OpLoopMerge') -or
                                      !($shader -match 'NoContraction') -or ($shader -match 'OpAtomicCompareExchange'))) -or
           ($kind -eq "Damping" -and !($shader -match 'OpAtomicCompareExchange'))){
            throw "Surface $kind lost portable FP32 operations or validation"
        }
    }
    $motionRef=Join-Path (Split-Path -Parent $primitiveRef) 'volume-motion-v1.ref'
    if(!(Test-Path -LiteralPath $motionRef -PathType Leaf) -or (Get-Item $motionRef).Length -ne 21951078) {
        throw "Missing or truncated CUDA volume motion reference: $motionRef"
    }
    $elasticRef=Join-Path (Split-Path -Parent $primitiveRef) 'volume-elastic-v1.ref'
    if(!(Test-Path -LiteralPath $elasticRef -PathType Leaf) -or (Get-Item $elasticRef).Length -ne 558383) {
        throw "Missing or truncated CUDA elasticity reference: $elasticRef"
    }
    $voxelRef=Join-Path (Split-Path -Parent $primitiveRef) 'volume-voxel-v1.ref'
    if(!(Test-Path -LiteralPath $voxelRef -PathType Leaf) -or (Get-Item $voxelRef).Length -ne 4512013) {
        throw "Missing or truncated CUDA voxel reference: $voxelRef"
    }
    $stressRef=Join-Path (Split-Path -Parent $primitiveRef) 'volume-stress-v1.ref'
    if(!(Test-Path -LiteralPath $stressRef -PathType Leaf) -or (Get-Item $stressRef).Length -ne 1551358) {
        throw "Missing or truncated CUDA volume stress reference: $stressRef"
    }
    $limitRef=Join-Path (Split-Path -Parent $primitiveRef) 'volume-limit-v1.ref'
    if(!(Test-Path -LiteralPath $limitRef -PathType Leaf) -or (Get-Item $limitRef).Length -ne 1551358) {
        throw "Missing or truncated CUDA volume stress endpoint reference: $limitRef"
    }
    $sceneStressRef=Join-Path (Split-Path -Parent $primitiveRef) 'volume-scene-stress-v1.ref'
    if(!(Test-Path -LiteralPath $sceneStressRef -PathType Leaf) -or (Get-Item $sceneStressRef).Length -ne 110592) {
        throw "Missing or truncated CUDA volume scene stress reference: $sceneStressRef"
    }
    $stress = spirv-dis "$build/vulkan/VolumeStress.spv"
    if ($LASTEXITCODE -or !($stress -match 'OpAtomicOr') -or !($stress -match ' Fma ') -or
        !($stress -match 'OpLoopMerge') -or !($stress -match 'NoContraction') -or
        ($stress -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Volume stress lost rotation iteration, validation or FP32 arithmetic'
    }
    $elastic = spirv-dis "$build/vulkan/VolumeElastic.spv"
    if ($LASTEXITCODE -or !($elastic -match 'OpControlBarrier') -or !($elastic -match ' Fma ') -or
        !($elastic -match 'OpAtomicCompareExchange') -or !($elastic -match 'OpAtomicExchange') -or !($elastic -match 'OpLoopMerge') -or
        !($elastic -match 'NoContraction') -or !($elastic -match ' InverseSqrt ') -or !($elastic -match ' Sqrt ') -or
        ($elastic -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Volume elasticity lost partition validation, rotation iteration or FP32 arithmetic'
    }
    $treeRef=Join-Path (Split-Path -Parent $primitiveRef) 'volume-tree-v1.ref'
    if(!(Test-Path -LiteralPath $treeRef -PathType Leaf) -or (Get-Item $treeRef).Length -ne 8582304) {
        throw "Missing or truncated CUDA volume tree reference: $treeRef"
    }
    $gridFiles=@{"volume-filter-v1.ref"=67680;"volume-filter-reports-v1.ref"=4096;
                 "volume-response-v1.ref"=3669726;"volume-self-v1.ref"=67680;"volume-self-reports-v1.ref"=4096;
                 "volume-grid-v1.ref"=3079344;"volume-grid-reports-v1.ref"=2048;"volume-grid-stress-v1.ref"=7077888}
    foreach($entry in $volumePartnerFiles.Values) { $gridFiles[$entry[0]]=$entry[1] }
    $gridFiles["volume-sdf-material-v1.ref"]=147456
    $gridFiles["sdf-texture-v1.ref"]=4456448
    foreach($grid in $gridFiles.Keys) {
        $gridRef=Join-Path (Split-Path -Parent $primitiveRef) $grid
        if(!(Test-Path -LiteralPath $gridRef -PathType Leaf) -or (Get-Item $gridRef).Length -ne $gridFiles[$grid]) {
            throw "Missing or truncated CUDA grid reference: $gridRef"
        }
    }
    $folder=Split-Path -Parent $primitiveRef
    if((Get-FileHash "$folder/volume-anchor-v1.ref").Hash -ne (Get-FileHash "$folder/volume-anchor-retain-v1.ref").Hash) {
        throw "Recheck CUDA world tetrahedron release behavior"
    }
    foreach($name in 'VolumeResponse','VolumeSelf','VolumePair','VolumeRigid','VolumeSphere','VolumeCapsule','VolumeBox','VolumeHull','VolumeTerrain','VolumeSdf','VolumeAnchors','VolumeTetPairs','VolumeSolve') {
        $contact=spirv-dis "$build/vulkan/$name.spv"
        if ($LASTEXITCODE -or !($contact -match ' Fma ') -or !($contact -match 'OpAtomicOr') -or
            ($contact -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform') -or
            ($name -in 'VolumeResponse','VolumeRigid','VolumeCapsule','VolumeBox','VolumeHull','VolumeTerrain','VolumeSdf','VolumeAnchors','VolumeTetPairs','VolumeSolve' -and !($contact -match 'NoContraction')) -or
            ($name -in 'VolumeRigid','VolumeTerrain','VolumeSdf' -and !($contact -match 'OpAtomicIAdd')) -or
            ($name -in 'VolumeResponse','VolumeAnchors','VolumeTetPairs','VolumeSolve' -and !($contact -match 'OpAtomicCompareExchange'))) {
            throw "$name lost portable FP32 geometry or validated contact writes"
        }
    }
    $tree = spirv-dis "$build/vulkan/VolumeTree.spv"
    if ($LASTEXITCODE -or !($tree -match 'OpControlBarrier') -or !($tree -match 'OpAtomicUMin') -or
        !($tree -match 'OpAtomicUMax') -or !($tree -match 'OpAtomicOr') -or
        ($tree -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Volume tree lost portable bounds reductions or validation'
    }
    $motion = spirv-dis "$build/vulkan/VolumeMotion.spv"
    if ($LASTEXITCODE -or !($motion -match 'OpControlBarrier') -or !($motion -match ' Fma ') -or
        !($motion -match 'OpAtomicUMax') -or !($motion -match 'OpAtomicOr') -or !($motion -match 'NoContraction') -or
        ($motion -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Volume motion lost portable reductions, validation or FP32 arithmetic'
    }
    $constraintRef=Join-Path (Split-Path -Parent $primitiveRef) 'particle-constraints.ref'
    if(!(Test-Path -LiteralPath $constraintRef -PathType Leaf)) { throw "Particle constraint reference required next to particles.ref: $constraintRef" }
    $boxRef=Join-Path (Split-Path -Parent $primitiveRef) 'particle-box-v2.ref'
    $filterRef=Join-Path (Split-Path -Parent $primitiveRef) 'particle-pair-modes-v4.ref'
    $hullRef=Join-Path (Split-Path -Parent $primitiveRef) 'particle-hulls-v1.ref'
    foreach($kind in 'stock','propagated') {
        $path=Join-Path (Split-Path -Parent $primitiveRef) "particle-links-$kind-v1.ref"
        if((Get-Item -LiteralPath $path).Length -ne 94208){throw "Invalid CUDA particle link reference $path"}
    }
    $linkCode=spirv-dis "$build/vulkan/ParticleLinks.spv"
    if($LASTEXITCODE -or !($linkCode -match 'OpAtomicOr') -or !($linkCode -match 'OpLoopMerge') -or
       ($linkCode -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Particle link response lost FP32, traversal or error publication'
    }
    $fieldRef=Join-Path (Split-Path -Parent $primitiveRef) 'particle-sdf-v2.ref'
    if(!(Test-Path -LiteralPath $fieldRef -PathType Leaf)) { throw "Missing CUDA particle SDF reference: $fieldRef" }
    $meshRef=Join-Path (Split-Path -Parent $primitiveRef) 'particle-meshes-v1.ref'
    if(!(Test-Path -LiteralPath $meshRef -PathType Leaf)) { throw "Missing CUDA particle mesh reference: $meshRef" }
    $coreRef=Join-Path (Split-Path -Parent $primitiveRef) 'particle-cores-v1.ref'
    if(!(Test-Path -LiteralPath $coreRef -PathType Leaf)) { throw "Missing CUDA particle core reference: $coreRef" }
    if(!(Test-Path -LiteralPath $hullRef -PathType Leaf)) { throw "Missing CUDA particle hull reference: $hullRef" }
    if(!(Test-Path -LiteralPath $filterRef -PathType Leaf)) { throw "Missing CUDA filter reference: $filterRef" }
    if(!(Test-Path -LiteralPath $boxRef -PathType Leaf)) { throw "Missing CUDA box reference: $boxRef" }
    $constraints = spirv-dis "$build/vulkan/ParticleConstraints.spv"
    if ($LASTEXITCODE -or !($constraints -match 'OpControlBarrier') -or !($constraints -match 'OpLoopMerge') -or !($constraints -match ' Fma ') -or
        !($constraints -match 'OpAtomicOr') -or !($constraints -match 'NoContraction') -or
        !($constraints -match ' Sqrt ') -or ($constraints -match ' InverseSqrt ') -or
        ($constraints -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Particle constraints lost validation, FP32 friction normalization or ordered reduction'
    }
    foreach($shader in 'ParticlePrimitives','ParticleCoreContacts','ParticleMeshContacts') {
        $primitives = spirv-dis "$build/vulkan/$shader.spv"
        if ($LASTEXITCODE -or !($primitives -match 'OpControlBarrier') -or !($primitives -match ' Fma ') -or
            !($primitives -match 'OpAtomicOr') -or !($primitives -match 'NoContraction') -or
            ($primitives -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
            throw "$shader lost contact validation, FP32 arithmetic or portable prefix scan"
        }
    }
    $density = spirv-dis "$build/vulkan/ParticleDensity.spv"
    if ($LASTEXITCODE -or !($density -match 'OpLoopMerge') -or !($density -match ' Fma ') -or
        !($density -match 'OpAtomicOr') -or !($density -match 'NoContraction') -or
        ($density -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Particle density lost validation, FP32 arithmetic or ordered traversal'
    }
    $curl = spirv-dis "$build/vulkan/ParticleVorticity.spv"
    if ($LASTEXITCODE -or !($curl -match 'OpLoopMerge') -or !($curl -match ' Fma ') -or
        !($curl -match 'OpAtomicOr') -or !($curl -match 'NoContraction') -or
        ($curl -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Particle vorticity lost ordered traversal, validation or FP32 arithmetic'
    }
    $diffuse = spirv-dis "$build/vulkan/ParticleDiffuse.spv"
    if ($LASTEXITCODE -or !($diffuse -match 'OpControlBarrier') -or !($diffuse -match ' Fma ') -or
        !($diffuse -match 'OpAtomicOr') -or !($diffuse -match 'OpBitCount') -or
        ($diffuse -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Diffuse particles lost validation, portable compaction or FP32 arithmetic'
    }
    $frame = spirv-dis "$build/vulkan/ParticleFrame.spv"
    if ($LASTEXITCODE -or !($frame -match ' Fma ') -or !($frame -match 'OpAtomicOr') -or
        ($frame -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Particle frame lost validation, FP32 arithmetic or subgroup independence'
    }
    $solve = spirv-dis "$build/vulkan/ParticleSolve.spv"
    if ($LASTEXITCODE -or !($solve -match 'OpLoopMerge') -or !($solve -match ' Fma ') -or
        !($solve -match 'OpAtomicOr') -or !($solve -match 'NoContraction') -or
        ($solve -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Particle solve lost validation, FP32 arithmetic or ordered traversal'
    }
    $neighbors = spirv-dis "$build/vulkan/ParticleNeighbors.spv"
    if ($LASTEXITCODE -or !($neighbors -match 'OpLoopMerge') -or !($neighbors -match ' Fma ') -or
        ($neighbors -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform|OpAtomicIAdd')) {
        throw 'Particle neighbors lost FP32 distances or ordered traversal'
    }
    $grid = spirv-dis "$build/vulkan/ParticleOrder.spv"
    if ($LASTEXITCODE -or !($grid -match 'OpControlBarrier') -or !($grid -match 'OpBitCount') -or
        !($grid -match 'OpAtomicOr') -or ($grid -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Particle order lost stable bucket ranking or subgroup independence'
    }
    $bounds = spirv-dis "$build/vulkan/ParticleBounds.spv"
    if ($LASTEXITCODE -or !($bounds -match 'OpControlBarrier') -or !($bounds -match ' Fma ') -or
        !($bounds -match 'OpAtomicOr') -or !($bounds -match 'NoContraction') -or
        ($bounds -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Particle bounds lost FP32 projection, validation or portable workgroup reduction'
    }
    $predict = spirv-dis "$build/vulkan/ParticlePredict.spv"
    if ($LASTEXITCODE -or !($predict -match 'NoContraction') -or !($predict -match ' Fma ') -or
        !($predict -match 'OpAtomicOr') -or ($predict -match 'OpTypeFloat 16|OpTypeInt 64|OpGroupNonUniform')) {
        throw 'Particle prediction lost FP32 projection, validation or subgroup independence'
    }
    cl /nologo /c /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG /DDISABLE_CUDA_PHYSX /DPX_SUPPORT_VULKAN_PHYSX=1 /DPX_PHYSX_CORE_EXPORTS "/I$sdk/include" "/I$env:VULKAN_SDK/Include" "$PSScriptRoot/ParticleBoxReference.cpp" "/Fo$build/particle-box.obj"
    if ($LASTEXITCODE) { throw 'Public particle scene build failed' }
    # This internal regression calls material snapshots which depend on private
    # scene dynamics. Importing PhysX_64.dll as well would give two scene
    # implementations. Link the very same SDK objects in one archive instead.
    $coreObjects=Get-ChildItem "$build/sdk_source_bin/CMakeFiles/PhysX.dir" -Recurse -Filter *.cpp.obj
    if (!$coreObjects) { throw 'Missing PhysX objects for particle regression' }
    $coreObjects | ForEach-Object { '"'+$_.FullName+'"' } | Set-Content "$build/particle-core.rsp" -Encoding unicode
    lib /nologo "/OUT:$build/particle-core.lib" "@$build/particle-core.rsp"
    if ($LASTEXITCODE) { throw 'Particle regression core archive failed' }
    $core=@("$build/particle-core.lib",'LowLevel_static_64.lib','LowLevelAABB_static_64.lib',
            'LowLevelDynamics_static_64.lib','SimulationController_static_64.lib',
            'SceneQuery_static_64.lib','PhysXPvdSDK_static_64.lib','PhysXTask_static_64.lib')
    slangc "$PSScriptRoot/SDFTexture.slang" -I "$sdk/source/vulkan" -entry main -stage compute -target spirv -profile spirv_1_5 -fp-mode precise -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5 -o "$build/SDFTexture.spv"
    if($LASTEXITCODE){throw "SDF texture shader compilation failed"}
    spirv-val --target-env vulkan1.2 "$build/SDFTexture.spv"
    if($LASTEXITCODE){throw "Invalid SDF texture probe"}
    cmake "-DINPUT=$build/SDFTexture.spv" "-DOUTPUT=$build/vulkan/SDFTexture.inl" -P "$sdk/source/vulkan/Embed.cmake"
    if($LASTEXITCODE){throw "SDF texture shader embedding failed"}
    cl /nologo /O2 /MD /EHsc /std:c++17 /W4 /WX /DNDEBUG /DDISABLE_CUDA_PHYSX /DPX_PHYSX_CORE_EXPORTS "/I$build/vulkan" "/I$sdk/include" "/I$sdk/source/vulkan" "/I$sdk/source/lowlevelaabb/include" "/I$sdk/source/common/src" "/I$sdk/source/geomutils/src" "/I$sdk/source/geomutils/include" "/I$sdk/source/geomutils/src/mesh" "/I$sdk/source/geomutils/src/common" "/I$sdk/source/common/include" "/I$env:VULKAN_SDK/Include" "$PSScriptRoot/ParticleRegression.cpp" "/Fo$build/particles.obj" "/Fe$bin/particles.exe" /link "$build/particle-box.obj" PhysXCooking_64.lib PhysXExtensions_static_64.lib @core PhysXCommon_64.lib "/LIBPATH:$bin" PhysXFoundation_64.lib "$env:VULKAN_SDK/Lib/vulkan-1.lib"
    if ($LASTEXITCODE) { throw 'Vulkan particle regression compilation failed' }
    & "$bin/particles.exe" $ParticleReference 2>&1 | Tee-Object -FilePath "$build/particles.log"
    $particleStatus=$LASTEXITCODE
    if ($particleStatus -notin 0,7 -or (Select-String -Path "$build/particles.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) {
        throw "See $build/particles.log"
    }
    # Finish the independent TGS checks before reporting trajectory errors.
    $script:femMismatch=$particleStatus -eq 7
    Test-StockLog particles "$build/particles.log"
}
function New-TgsReference {
    $build = "$OutputRoot/cuda"
    $db = Get-Content "$build/compile_commands.json" -Raw | ConvertFrom-Json
    $unit = $db | Where-Object { $_.file.EndsWith('solverMultiBlockTGS.cu') } | Select-Object -First 1
    if (!$unit) { throw 'CUDA solver compile information missing' }
    # Use the upstream descriptor types and build defines, and link its actual kernel.
    $flags = [regex]::Matches($unit.command,'(?:-I|-D)(?:"[^"]+"|[^ ]+)') | ForEach-Object { $_.Value.Replace('"','') }
    $direct = (Get-ChildItem $build -Recurse -Filter 'updateBodiesAndShapes.cu.obj').FullName
    $pgsSolver = (Get-ChildItem $build -Recurse -Filter 'solverMultiBlock.cu.obj').FullName
    $solver = (Get-ChildItem $build -Recurse -Filter 'solverMultiBlockTGS.cu.obj').FullName
    $prep = (Get-ChildItem $build -Recurse -Filter 'constraintBlockPrepTGS.cu.obj').FullName
    $d6 = (Get-ChildItem $build -Recurse -Filter 'constraintBlockPrePrep.cu.obj').FullName
    $pre = (Get-ChildItem $build -Recurse -Filter 'preIntegrationTGS.cu.obj').FullName
    $initStatic = (Get-ChildItem $build -Recurse -Filter 'preIntegration.cu.obj').FullName
    $post = (Get-ChildItem $build -Recurse -Filter 'integrationTGS.cu.obj').FullName
    $box = (Get-ChildItem $build -Recurse -Filter 'cudaBox.cu.obj').FullName
    $primitive = (Get-ChildItem $build -Recurse -Filter 'cudaSphere.cu.obj').FullName
    $changeKernels = (Get-ChildItem $build -Recurse -Filter 'cudaGJKEPA.cu.obj').FullName
    $finishMeshKernels = (Get-ChildItem $build -Recurse -Filter 'convexMeshOutput.cu.obj').FullName
    $mergeMeshKernels = (Get-ChildItem $build -Recurse -Filter 'convexMeshCorrelate.cu.obj').FullName
    $postMeshKernels = (Get-ChildItem $build -Recurse -Filter 'convexMeshPostProcess.cu.obj').FullName
    $narrowKernels = (Get-ChildItem $build -Recurse -Filter 'convexMesh.cu.obj').FullName
    $hfMid = (Get-ChildItem $build -Recurse -Filter 'convexHFMidphase.cu.obj').FullName
    $hfNarrow = (Get-ChildItem $build -Recurse -Filter 'convexHeightfield.cu.obj').FullName
    $meshKernels = (Get-ChildItem $build -Recurse -Filter 'convexMeshMidphase.cu.obj').FullName
    $bin = (Get-ChildItem "$build/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
    $root = "$Workspace/upstream/PhysX/physx/source"
    $flags += @("-I$root/gpunarrowphase/src/CUDA","-I$root/geomutils/src/mesh","-I$root/geomutils/src","-I$root/geomutils/include")
    # Compile the pinned SDK's private box and convex packing routines unchanged.
    $geometry = Get-Content "$Workspace/upstream/PhysX/physx/source/gpunarrowphase/src/PxgGeometryManager.cpp" -Raw
    $hull = [regex]::Matches($geometry,'(?ms)^static (?:PxU64 compute(?:Box)?HullByteSize\([^;]*?\)|void layOut(?:Box)?Hull\([^;]*?\))\s*\{.*?^\}')
    if ($hull.Count -ne 4) { throw 'Cannot extract reference hull packing functions' }
    $hull.Value | Set-Content "$build/ReferenceBoxHull.inl" -Encoding utf8NoBOM
    nvcc "-I$build" -std=c++17 "-arch=sm_$CudaArch" -Xcompiler=-MD @flags "-I$Workspace/upstream/PhysX/physx/source/gpusolver/src/CUDA" -c "$PSScriptRoot/TgsReference.cu" -o "$build/tgs-driver.obj"
    if ($LASTEXITCODE) { throw 'TGS reference driver compilation failed' }
    $mid = $db | Where-Object { $_.file.EndsWith('convexMeshMidphase.cu') } | Select-Object -First 1
    if (!$mid) { throw 'CUDA SDF compile information missing' }
    $sdfFlags = [regex]::Matches($mid.command,'(?:-I|-D)(?:"[^"]+"|[^ ]+)') | ForEach-Object { $_.Value.Replace('"','') }
    nvcc -std=c++17 "-arch=sm_$CudaArch" -use_fast_math -Xcompiler=-MD @sdfFlags "-I$root/gpunarrowphase/src/CUDA" -c "$PSScriptRoot/SDFReference.cu" -o "$build/sdf-driver.obj"
    if ($LASTEXITCODE) { throw 'SDF reference driver compilation failed' }
    $art = $db | Where-Object { $_.file.EndsWith('forwardDynamic2.cu') } | Select-Object -First 1
    if (!$art) { throw 'CUDA articulation compile information missing' }
    $artKernel = (Get-ChildItem $build -Recurse -Filter 'forwardDynamic2.cu.obj').FullName
    $artFlags = [regex]::Matches($art.command,'(?:-I|-D)(?:"[^"]+"|[^ ]+)') | ForEach-Object { $_.Value.Replace('"','') }
    nvcc -std=c++17 "-arch=sm_$CudaArch" -Xcompiler=-MD @artFlags -use_fast_math "-I$root/gpuarticulation/src/CUDA" "-I$root/gpusolver/src/CUDA" -c "$PSScriptRoot/ArticulationReference.cu" -o "$build/art-driver.obj"
    if ($LASTEXITCODE) { throw 'Articulation reference driver compilation failed' }
    # Keep the shipped fast-math kernel. Compile a second copy of the pinned
    # source with a correctly rounded friction-cone sqrt for mixed joint graphs.
    # Only solveBlockUnified is invoked from this copy, never integration.
    $rename = [regex]::Matches((Get-Content $unit.file -Raw),'extern "C"\s+__(?:host|global)__[^;{]*?void\s+(\w+)\(') |
        ForEach-Object { "-D"+$_.Groups[1].Value+"=accurate_"+$_.Groups[1].Value }
    $rename += '-DartiSolveBlockPartitionTGSInternal=accurate_artiSolveBlockPartitionTGSInternal',
               '-DsolveBlockPartitionTGSInternal=accurate_solveBlockPartitionTGSInternal'
    nvcc "-arch=sm_$CudaArch" -use_fast_math -ftz=true -prec-div=false -prec-sqrt=true -std=c++14 -Xcompiler=-MD @flags @rename -c $unit.file -o "$build/cone-control.obj"
    if ($LASTEXITCODE) { throw 'Friction cone control compilation failed' }
    link /nologo "$build/tgs-driver.obj" "$build/sdf-driver.obj" "$build/art-driver.obj" $artKernel "$build/cone-control.obj" $solver $pgsSolver $direct $prep $d6 $pre $initStatic $post $primitive $box $changeKernels $meshKernels $narrowKernels $hfMid $hfNarrow $postMeshKernels $mergeMeshKernels $finishMeshKernels "$env:CUDA_PATH/lib/x64/cudart.lib" "/LIBPATH:$bin" PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib "/out:$bin/tgs-reference.exe"
    if ($LASTEXITCODE) { throw 'TGS reference link failed' }
    # A concurrent replay must never see a truncated or partially written file.
    $pending = Join-Path $build ("tgs-" + [Guid]::NewGuid().ToString('N') + ".partial")
    try {
        & "$bin/tgs-reference.exe" $pending
        if ($LASTEXITCODE) { throw 'TGS reference execution failed' }
        [System.IO.File]::Move($pending, "$build/tgs.ref", $true)
    } finally {
        if (Test-Path -LiteralPath $pending) { Remove-Item -LiteralPath $pending }
    }
}
function Invoke-TgsRegression([string]$Reference) {
    $build = "$OutputRoot/vk"
    $sdk = "$Workspace/engine/physx"
    $bin = (Get-ChildItem "$build/lib/bin/*/release/PhysX_64.dll").DirectoryName
    $objects = "$build/sdk_source_bin/CMakeFiles/PhysX.dir/__/__/vulkan"

    cl /nologo /O2 /MD /EHsc /std:c++17 /W4 /WX /DNDEBUG /DDISABLE_CUDA_PHYSX /DPX_PHYSX_CORE_EXPORTS "/I$sdk/include" "/I$sdk/source/vulkan" "/I$build/vulkan" "/I$env:VULKAN_SDK/Include" "$PSScriptRoot/ResourceRegression.cpp" "/Fo$build/resources.obj" "/Fe$bin/resources.exe" /link "/LIBPATH:$bin" PhysXFoundation_64.lib "$env:VULKAN_SDK/Lib/vulkan-1.lib"
    if ($LASTEXITCODE) { throw 'Vulkan resource regression compilation failed' }
    & "$bin/resources.exe" 2>&1 | Tee-Object -FilePath "$build/resources.log"
    if ($LASTEXITCODE -or (Select-String -Path "$build/resources.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) {
        throw "See $build/resources.log"
    }
    $module = spirv-dis "$build/vulkan/TgsAverage.spv"
    if ($LASTEXITCODE -or !($module -match 'NoContraction')) {
        throw 'TGS shader lost NoContraction decorations'
    }
    $rigidBridge = spirv-dis "$build/vulkan/ArticulationRigid.spv"
    if ($LASTEXITCODE -or !($rigidBridge -match 'OpAtomicExchange') -or !($rigidBridge -match 'OpAtomicOr') -or
        !($rigidBridge -match 'OpLoopMerge') -or ($rigidBridge -match 'OpGroupNonUniform|OpTypeFloat 16|OpTypeInt 64')) {
        throw 'Extended rigid endpoints lost chain ownership, remapping or status checks'
    }
    $advance = spirv-dis "$build/vulkan/ArticulationAdvance.spv"
    if ($LASTEXITCODE -or !($advance -match 'OpAtomicOr') -or !($advance -match 'OpLoopMerge') -or
        ($advance -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Articulation frame transition lost validation or DOF traversal'
    }
    foreach ($shader in 'ArticulationContactPrep','ArticulationContactSolve','ArticulationImpulses','ArticulationTendon','ArticulationMimic','ArticulationSolve','ArticulationStatic','ArticulationSelfContacts','ArticulationVelocity','ArticulationStep','ArticulationFrame','ArticulationPublish') {
        $jointSolve = spirv-dis "$build/vulkan/$shader.spv"
        if ($LASTEXITCODE -or !($jointSolve -match 'NoContraction') -or !($jointSolve -match ' Fma ') -or
            !($jointSolve -match 'OpLoopMerge') -or !($jointSolve -match 'OpAtomicOr') -or
            ($jointSolve -match 'OpGroupNonUniform|OpTypeFloat 16|OpTypeInt 64')) {
            throw "$shader lost FP32 arithmetic, traversal or validation"
        }
        if ($shader -eq 'ArticulationContactSolve' -and
            (!($jointSolve -match 'OpBitCount') -or !($jointSolve -match 'OpAtomicCompareExchange'))) {
            throw 'Extended contact solver lost slab counting or exclusive slot ownership'
        }
    }
    $jointSetup = spirv-dis "$build/vulkan/ArticulationJoints.spv"
    if ($LASTEXITCODE -or !($jointSetup -match 'NoContraction') -or !($jointSetup -match ' Fma ') -or
        !($jointSetup -match ' Sin ') -or !($jointSetup -match ' Cos ') -or !($jointSetup -match 'OpAtomicOr') -or
        ($jointSetup -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Articulation joint setup lost angular drives, FP32 arithmetic or validation'
    }
    $selfResponse = spirv-dis "$build/vulkan/ArticulationSelfResponse.spv"
    if ($LASTEXITCODE -or !($selfResponse -match 'NoContraction') -or !($selfResponse -match ' Fma ') -or
        !($selfResponse -match 'ArrayStride 80\z') -or !($selfResponse -match 'OpAtomicOr') -or
        ($selfResponse -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Articulation self response lost FP32 arithmetic, pair layout or validation'
    }
    $response = spirv-dis "$build/vulkan/ArticulationResponse.spv"
    if ($LASTEXITCODE -or !($response -match 'NoContraction') -or !($response -match ' Fma ') -or
        !($response -match 'LocalSize 6 1 1') -or !($response -match 'Coherent') -or
        !($response -match 'OpControlBarrier') -or !($response -match 'OpAtomicOr') -or
        ($response -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Articulation response lost six-axis group synchronization or FP32 arithmetic'
    }
    $acceleration = spirv-dis "$build/vulkan/ArticulationAcceleration.spv"
    if ($LASTEXITCODE -or !($acceleration -match 'NoContraction') -or !($acceleration -match ' Fma ') -or
        !($acceleration -match 'OpAtomicOr') -or ($acceleration -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Articulation acceleration lost FP32 arithmetic, validation or subgroup independence'
    }
    $propagation = spirv-dis "$build/vulkan/ArticulationPropagation.spv"
    if ($LASTEXITCODE -or !($propagation -match 'NoContraction') -or !($propagation -match ' Fma ') -or
        !($propagation -match 'ArrayStride 48\z') -or !($propagation -match 'OpAtomicOr') -or
        ($propagation -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Articulated inertia propagation lost FP32 arithmetic, joint layout or validation'
    }
    $inertia = spirv-dis "$build/vulkan/ArticulationInertia.spv"
    if ($LASTEXITCODE -or !($inertia -match 'NoContraction') -or !($inertia -match ' Fma ') -or
        !($inertia -match 'ArrayStride 176$') -or !($inertia -match 'ArrayStride 48$') -or
        !($inertia -match 'OpAtomicOr') -or ($inertia -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Articulation link layout, FP32 arithmetic, status or subgroup independence lost'
    }
    $bodyModule = spirv-dis "$build/vulkan/TgsBodies.spv"
    if ($LASTEXITCODE -or !($bodyModule -match 'NoContraction') -or !($bodyModule -match ' Fma ') -or
        !($bodyModule -match 'ArrayStride 192$')) {
        throw 'TGS body shader lost FP32 arithmetic or storage layout requirements'
    }
    $exchange = spirv-dis "$build/vulkan/SceneBodies.spv"
    if ($LASTEXITCODE -or !($exchange -match 'FindILsb') -or ($exchange -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Resident rigid body updates lost their per-row mask or subgroup independence'
    }
    $shapes = spirv-dis "$build/vulkan/RigidShapes.spv"
    if ($LASTEXITCODE -or !($shapes -match 'OpAtomicOr') -or !($shapes -match ' Fma ') -or
        !($shapes -match 'NoContraction') -or ($shapes -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Rigid shape validation, FP32 arithmetic or subgroup independence lost'
    }
    $meshQueries = spirv-dis "$build/vulkan/SceneMeshQueries.spv"
    if ($LASTEXITCODE -or !($meshQueries -match ' Fma ') -or !($meshQueries -match 'NoContraction') -or
        ($meshQueries -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Scene mesh query assembly lost precise FP32 arithmetic or subgroup independence'
    }
    $sceneShapes = spirv-dis "$build/vulkan/SceneShapes.spv"
    if ($LASTEXITCODE -or !($sceneShapes -match 'OpAtomicOr') -or !($sceneShapes -match ' Fma ') -or
        !($sceneShapes -match 'NoContraction') -or ($sceneShapes -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Integrated scene shape validation, FP32 arithmetic or subgroup independence lost'
    }
    $direct = spirv-dis "$build/vulkan/DirectRigid.spv"
    if ($LASTEXITCODE -or !($direct -match 'OpAtomicOr') -or !($direct -match ' Fma ') -or
        !($direct -match 'NoContraction') -or ($direct -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Direct rigid validation, FP32 arithmetic or subgroup independence lost'
    }
    $read = spirv-dis "$build/vulkan/SceneRead.spv"
    if ($LASTEXITCODE -or !($read -match 'OpAtomicOr') -or !($read -match ' Fma ') -or
        !($read -match 'NoContraction') -or ($read -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Public rigid read validation, FP32 arithmetic or subgroup independence lost'
    }
    $motion = spirv-dis "$build/vulkan/SceneMotion.spv"
    if ($LASTEXITCODE -or !($motion -match 'OpAtomicOr') -or !($motion -match ' Fma ') -or
        !($motion -match 'NoContraction') -or !($motion -match 'LocalSize 128 1 1') -or
        ($motion -match 'OpGroupNonUniform|OpTypeFloat (16|64)|OpTypeInt 64')) {
        throw 'Resident rigid transfer lost atomic claims, FP32 math or portable addressing'
    }
    $contactRead = spirv-dis "$build/vulkan/SceneContactRead.spv"
    if ($LASTEXITCODE -or !($contactRead -match 'OpControlBarrier') -or
        !($contactRead -match 'LocalSize 128 1 1') -or ($contactRead -match 'OpGroupNonUniform|OpTypeInt 64|OpTypeFloat')) {
        throw 'Contact scan lost workgroup ordering or integer payload copies'
    }
    $sdf = spirv-dis "$build/vulkan/SceneSDF.spv"
    if ($LASTEXITCODE -or !($sdf -match 'OpAtomicOr') -or !($sdf -match 'OpLoopMerge') -or
        !($sdf -match 'NoContraction') -or !($sdf -match ' Fma ') -or !($sdf -match 'LocalSize 128 1 1') -or
        ($sdf -match 'OpGroupNonUniform|OpTypeInt 64|OpTypeFloat 16')) {
        throw 'SDF query lost batch validation, explicit FP32 filtering or portable addressing'
    }
    $edit = spirv-dis "$build/vulkan/SDFEditTriangles.spv"
    if ($LASTEXITCODE -or !($edit -match 'OpAtomicOr') -or !($edit -match 'OpLoopMerge') -or
        !($edit -match 'NoContraction') -or !($edit -match 'LocalSize 128 1 1') -or
        ($edit -match 'OpGroupNonUniform|OpTypeInt 64|OpTypeFloat (16|64)')) {
        throw 'Modifiable SDF collision lost validation, FP32 arithmetic or portable addressing'
    }
    $triangles = spirv-dis "$build/vulkan/SDFTriangles.spv"
    if ($LASTEXITCODE -or !($triangles -match 'OpAtomicOr') -or !($triangles -match 'OpLoopMerge') -or
        !($triangles -match 'NoContraction') -or !($triangles -match ' Fma ') -or !($triangles -match 'LocalSize 128 1 1') -or
        ($triangles -match 'OpGroupNonUniform|OpTypeInt 64|OpTypeFloat (16|64)')) {
        throw 'Triangle SDF collision lost validation, FP32 arithmetic or portable addressing'
    }
    foreach ($kernel in 'SDFMeshPairs','SDFMeshRoots') {
        $assembly = spirv-dis "$build/vulkan/$kernel.spv"
        if ($LASTEXITCODE -or !($assembly -match 'OpAtomicOr') -or !($assembly -match ' Fma ') -or
            !($assembly -match 'LocalSize 128 1 1') -or ($assembly -match 'OpGroupNonUniform|OpTypeInt 64|OpTypeFloat (16|64)')) {
            throw "$kernel lost SDF mesh validation, FP32 arithmetic or portable addressing"
        }
    }
    foreach ($kernel in 'SDFOverlap','SDFMeshScan') {
        $filterCode = spirv-dis "$build/vulkan/$kernel.spv"
        if ($LASTEXITCODE -or !($filterCode -match 'OpControlBarrier') -or !($filterCode -match 'LocalSize 128 1 1') -or
            ($filterCode -match 'OpGroupNonUniform|OpTypeInt 64|OpTypeFloat (16|64)|OpAtomic') -or
            ($kernel -eq 'SDFOverlap' -and (!($filterCode -match ' Fma ') -or !($filterCode -match 'NoContraction')))) {
            throw "$kernel lost portable GJK arithmetic or stable workgroup placement"
        }
    }
    $sdfPatches = spirv-dis "$build/vulkan/SDFPatches.spv"
    if ($LASTEXITCODE -or !($sdfPatches -match 'OpControlBarrier') -or !($sdfPatches -match 'LocalSize 32 1 1') -or
        !($sdfPatches -match ' Fma ') -or !($sdfPatches -match 'OpAtomicOr') -or
        ($sdfPatches -match 'OpGroupNonUniform|OpTypeInt 64|OpTypeFloat (16|64)')) {
        throw 'SDF patch reduction lost logical slot order, shared votes or portable arithmetic'
    }
    $sdfContacts = spirv-dis "$build/vulkan/SDFContacts.spv"
    if ($LASTEXITCODE -or !($sdfContacts -match 'OpControlBarrier') -or !($sdfContacts -match 'LocalSize 128 1 1') -or
        !($sdfContacts -match ' Fma ') -or !($sdfContacts -match 'OpAtomicOr') -or
        ($sdfContacts -match 'OpGroupNonUniform|OpTypeInt 64|OpTypeFloat (16|64)')) {
        throw 'SDF contact writer lost portable scan, checked publication or FP32 transforms'
    }
    $queue = spirv-dis "$build/vulkan/SDFQueue.spv"
    if ($LASTEXITCODE -or !($queue -match 'OpControlBarrier') -or !($queue -match 'LocalSize 128 1 1') -or
        ($queue -match 'OpGroupNonUniform|OpTypeInt 64|OpTypeFloat|OpAtomic')) {
        throw 'SDF queue lost portable prefix scan or deterministic integer placement'
    }
    $state = spirv-dis "$build/vulkan/SceneArticulationState.spv"
    if ($LASTEXITCODE -or !($state -match ' Fma ') -or !($state -match 'NoContraction') -or
        ($state -match 'OpGroupNonUniform|OpTypeFloat 16|OpTypeInt 64')) {
        throw 'Articulation state lost portable FP32 mass-frame transforms'
    }
    $artRead = spirv-dis "$build/vulkan/SceneArticulationRead.spv"
    if ($LASTEXITCODE -or !($artRead -match 'OpAtomicOr') -or !($artRead -match ' Fma ') -or
        !($artRead -match 'NoContraction') -or !($artRead -match 'OpIsNan') -or !($artRead -match 'OpIsInf') -or
        ($artRead -match 'OpGroupNonUniform|OpTypeFloat 16|OpTypeInt 64')) {
        throw 'Articulation read lost validation, FP32 transforms or portable addressing'
    }
    foreach ($name in 'SceneArticulationWrite','SceneArticulationUpdate') {
        $ir = spirv-dis "$build/vulkan/$name.spv"
        if ($LASTEXITCODE -or !($ir -match 'OpAtomicCompareExchange') -or !($ir -match 'OpAtomicOr') -or
            !($ir -match 'NoContraction') -or !($ir -match ' Fma ') -or !($ir -match 'OpIsNan') -or
            !($ir -match 'OpIsInf') -or ($ir -match 'OpGroupNonUniform|OpTypeFloat 16|OpTypeInt 64')) {
            throw "$name lost exclusive ID checks, finite FP32 validation or portable addressing"
        }
        if ($name -eq 'SceneArticulationUpdate' -and
            (!($ir -match 'OpControlBarrier') -or ($ir -match 'OpAtomicFAddEXT'))) {
            throw 'Articulation center of mass lost its portable workgroup reduction'
        }
    }
    $jointRead = spirv-dis "$build/vulkan/SceneD6Read.spv"
    if ($LASTEXITCODE -or !($jointRead -match 'OpAtomicCompareExchange') -or !($jointRead -match 'OpAtomicOr') -or
        !($jointRead -match 'OpVectorTimesScalar|OpFMul') -or ($jointRead -match 'OpGroupNonUniform|OpTypeFloat 16|OpTypeInt 64')) {
        throw 'D6 read lost ID validation, FP32 conversion or portable addressing'
    }
    $write = spirv-dis "$build/vulkan/SceneWrite.spv"
    if ($LASTEXITCODE -or !($write -match 'OpAtomicCompareExchange') -or !($write -match 'OpAtomicOr') -or
        !($write -match ' Fma ') -or !($write -match 'NoContraction') -or
        ($write -match 'OpGroupNonUniform|OpTypeFloat 16')) {
        throw 'Public rigid write validation, FP32 arithmetic or subgroup independence lost'
    }
    $pre = spirv-dis "$build/vulkan/TgsPre.spv"
    if ($LASTEXITCODE -or !($pre -match 'OpAtomicCompareExchange') -or !($pre -match 'OpAtomicOr') -or
        !($pre -match ' Fma ') -or !($pre -match 'NoContraction')) {
        throw 'TGS pre-integration lost node validation or FP32 operations'
    }
    $post = spirv-dis "$build/vulkan/TgsPost.spv"
    if ($LASTEXITCODE -or !($post -match ' Fma ') -or !($post -match 'NoContraction')) {
        throw 'TGS post-integration lost FP32 operations'
    }
    $contacts = spirv-dis "$build/vulkan/TgsContacts.spv"
    if ($LASTEXITCODE -or !($contacts -match 'NoContraction') -or !($contacts -match ' Fma ') -or
        !($contacts -match 'OpAtomicCompareExchange') -or !($contacts -match 'OpAtomicOr')) {
        throw 'TGS contact shader lost arithmetic or ownership checks'
    }
    $joint = spirv-dis "$build/vulkan/TgsJointSolve.spv"
    if ($LASTEXITCODE -or !($joint -match 'NoContraction') -or !($joint -match ' Fma ') -or
        !($joint -match 'OpAtomicCompareExchange') -or !($joint -match 'OpAtomicOr') -or
        ($joint -match 'OpGroupNonUniform') -or ($joint -match ' Binding [4-9]')) {
        throw 'TGS joint shader lost arithmetic, ownership checks or portable binding layout'
    }
    $d6 = spirv-dis "$build/vulkan/TgsD6.spv"
    if ($LASTEXITCODE -or !($d6 -match 'LocalSize 64 1 1') -or !($d6 -match 'NoContraction') -or
        !($d6 -match ' Fma ') -or !($d6 -match 'OpAtomicOr') -or ($d6 -match 'OpGroupNonUniform') -or
        ($d6 -match ' Binding ([3-9]|[1-9][0-9]+)\b')) { throw 'D6 row generation lost guards or portable layout' }
    $linkD6 = spirv-dis "$build/vulkan/LinkD6.spv"
    if ($LASTEXITCODE -or !($linkD6 -match 'LocalSize 64 1 1') -or !($linkD6 -match 'NoContraction') -or
        !($linkD6 -match ' Fma ') -or !($linkD6 -match 'OpAtomicOr') -or !($linkD6 -match ' Binding 3\b') -or
        ($linkD6 -match 'OpGroupNonUniform|OpTypeFloat 16|OpTypeInt 64| Binding ([4-9]|[1-9][0-9]+)\b')) {
        throw 'Link D6 row generation lost guards, link poses or portable layout'
    }
    $jointPrep = spirv-dis "$build/vulkan/TgsJointPrep.spv"
    if ($LASTEXITCODE -or !($jointPrep -match 'LocalSize 32 1 1') -or !($jointPrep -match 'NoContraction') -or
        !($jointPrep -match ' Fma ') -or !($jointPrep -match 'OpAtomicOr') -or !($jointPrep -match 'OpIsNan') -or
        !($jointPrep -match 'OpIsInf') -or ($jointPrep -match 'OpGroupNonUniform') -or
        ($jointPrep -match ' Binding ([4-9]|[1-9][0-9]+)\b')) {
        throw 'TGS joint preparation lost input guards, FP32 arithmetic or portable workgroup layout'
    }
    $linkModule = spirv-dis "$build/vulkan/LinkFriction.spv"
    if ($LASTEXITCODE -or !($linkModule -match ' Fma ') -or !($linkModule -match 'OpAtomicExchange') -or
        !($linkModule -match 'OpAtomicOr') -or ($linkModule -match 'OpGroupNonUniform')) {
        throw 'Link friction shader lost correlation or report ownership checks'
    }
    $prepModule = spirv-dis "$build/vulkan/TgsPrep.spv"
    if ($LASTEXITCODE -or !($prepModule -match ' Fma ') -or !($prepModule -match 'OpAtomicExchange') -or
        !($prepModule -match 'OpAtomicOr')) {
        throw 'TGS preparation shader lost arithmetic or writeback operations'
    }
    foreach ($kernel in 'CoreNphase','CoreMesh','CoreField','SurfaceCore','VolumeCore') {
        $module = spirv-dis "$build/vulkan/$kernel.spv"
        if ($LASTEXITCODE -or !($module -match 'NoContraction') -or !($module -match ' Fma ') -or
            !($module -match 'OpAtomicOr') -or ($module -match 'OpGroupNonUniform|OpTypeFloat (16|64)')) {
            throw "$kernel lost ordered FP32 math, device status or workgroup portability"
        }
        # Direct SPIR-V generation can confuse the two conditional operands
        # of the cap complement. A valid module can still have this defect.
        if ($module -match ' Fma (%[0-9]+) %float_1_253333[0-9]* \1$') {
            throw "$kernel reused its cap factor as an angle"
        }
    }
    $primitive = spirv-dis "$build/vulkan/PrimitiveNphase.spv"
    if ($LASTEXITCODE -or !($primitive -match 'OpAtomicOr') -or !($primitive -match ' Fma ') -or
        !($primitive -match 'OpIsNan') -or !($primitive -match 'OpIsInf')) {
        throw 'Primitive narrowphase lost arithmetic or input validation'
    }
    $boxModule = spirv-dis "$build/vulkan/BoxNphase.spv"
    if ($LASTEXITCODE -or !($boxModule -match 'NoContraction') -or !($boxModule -match ' Fma ') -or
        ($boxModule -match 'OpGroupNonUniform')) {
        throw 'Box contact arithmetic or subgroup independence changed'
    }
    $pcm = spirv-dis "$build/vulkan/BoxPcmNphase.spv"
    if ($LASTEXITCODE -or !($pcm -match 'NoContraction') -or !($pcm -match ' Fma ') -or
        ($pcm -match 'OpGroupNonUniform')) {
        throw 'Box PCM arithmetic or subgroup independence changed'
    }
    foreach ($shader in 'HullPcmNphase','PolyNphase') {
        $hulls = spirv-dis "$build/vulkan/$shader.spv"
        if ($LASTEXITCODE -or !($hulls -match 'OpControlBarrier') -or !($hulls -match 'LocalSize 64 1 1') -or
            !($hulls -match 'NoContraction') -or !($hulls -match ' Fma ') -or ($hulls -match 'OpGroupNonUniform')) {
            throw "$shader arithmetic, group size, synchronization or subgroup independence changed"
        }
    }
    $polyMesh = spirv-dis "$build/vulkan/PolyMesh.spv"
    if ($LASTEXITCODE -or !($polyMesh -match 'NoContraction') -or !($polyMesh -match ' Fma ') -or
        !($polyMesh -match 'OpControlBarrier') -or !($polyMesh -match 'OpAtomicExchange') -or
        !($polyMesh -match 'LocalSize 32 1 1') -or ($polyMesh -match 'OpGroupNonUniform')) {
        throw 'Convex triangle arithmetic, dispatch size or subgroup independence changed'
    }
    $sphere = spirv-dis "$build/vulkan/SphereMesh.spv"
    if ($LASTEXITCODE -or !($sphere -match 'NoContraction') -or !($sphere -match ' Fma ') -or
        !($sphere -match 'OpAtomicExchange') -or !($sphere -match 'LocalSize 128 1 1') -or ($sphere -match 'OpGroupNonUniform')) {
        throw 'Sphere triangle arithmetic, dispatch size or subgroup independence changed'
    }
    $finish = spirv-dis "$build/vulkan/SphereFinish.spv"
    if ($LASTEXITCODE -or !($finish -match 'LocalSize 32 1 1') -or !($finish -match 'OpAtomicOr') -or
        !($finish -match ' Fma ') -or ($finish -match 'OpGroupNonUniform')) {
        throw 'Mesh contact output lost validation, arithmetic or subgroup independence'
    }
    $refresh = spirv-dis "$build/vulkan/SphereRefresh.spv"
    if ($LASTEXITCODE -or !($refresh -match 'LocalSize 32 1 1') -or !($refresh -match 'OpControlBarrier') -or
        !($refresh -match ' Fma ') -or ($refresh -match 'OpGroupNonUniform')) {
        throw 'Sphere history arithmetic, workgroup synchronization or subgroup independence changed'
    }
    $merge = spirv-dis "$build/vulkan/SphereMerge.spv"
    if ($LASTEXITCODE -or !($merge -match 'LocalSize 32 1 1') -or !($merge -match 'OpControlBarrier') -or
        !($merge -match ' Fma ') -or ($merge -match 'OpGroupNonUniform')) {
        throw 'Sphere patch arithmetic, workgroup synchronization or subgroup independence changed'
    }
    $meshForces = spirv-dis "$build/vulkan/MeshImpulses.spv"
    if ($LASTEXITCODE -or !($meshForces -match 'LocalSize 128 1 1') -or ($meshForces -match 'OpGroupNonUniform')) {
        throw 'Mesh force writeback dispatch size or subgroup independence changed'
    }
    $meshPost = spirv-dis "$build/vulkan/MeshPost.spv"
    if ($LASTEXITCODE -or !($meshPost -match 'LocalSize 128 1 1') -or ($meshPost -match 'OpGroupNonUniform')) {
        throw 'Mesh postprocessing dispatch size or subgroup independence changed'
    }
    $mesh = spirv-dis "$build/vulkan/MeshMidphase.spv"
    if ($LASTEXITCODE -or !($mesh -match 'OpControlBarrier') -or !($mesh -match 'LocalSize 32 1 1') -or
        !($mesh -match 'OpAtomicOr') -or ($mesh -match 'OpGroupNonUniform')) {
        throw 'Mesh traversal requires workgroup synchronization independent of subgroup width'
    }
    $sdfGather = spirv-dis "$build/vulkan/TgsSDF.spv"
    if ($LASTEXITCODE -or !($sdfGather -match 'OpAtomicOr') -or !($sdfGather -match 'LocalSize 128 1 1') -or
        ($sdfGather -match 'OpGroupNonUniform|OpTypeInt 64|OpTypeFloat')) {
        throw 'SDF solver gather lost ownership validation or bit-preserving transfer'
    }
    $gather = spirv-dis "$build/vulkan/TgsPrimitive.spv"
    if ($LASTEXITCODE -or !($gather -match 'OpAtomicOr')) {
        throw 'TGS primitive input lost ownership validation'
    }
    $routing = spirv-dis "$build/vulkan/TgsRouting.spv"
    if ($LASTEXITCODE -or !($routing -match 'OpAtomicCompareExchange') -or !($routing -match 'OpAtomicExchange') -or
        !($routing -match 'OpControlBarrier') -or !($routing -match 'OpAtomicIAdd')) {
        throw 'TGS routing shader lost lane ownership checks or scan barriers'
    }
    $threshold = spirv-dis "$build/vulkan/ForceThreshold.spv"
    if ($LASTEXITCODE -or !($threshold -match 'LocalSize 128 1 1') -or !($threshold -match 'OpControlBarrier') -or
        !($threshold -match 'NoContraction') -or ($threshold -match 'OpGroupNonUniform')) {
        throw 'Threshold accumulation lost precise arithmetic or workgroup synchronization'
    }
    $modify = spirv-dis "$build/vulkan/ContactModify.spv"
    if ($LASTEXITCODE -or !($modify -match 'LocalSize 128 1 1') -or !($modify -match 'OpIsNan') -or
        !($modify -match 'OpIsInf') -or ($modify -match 'OpGroupNonUniform')) {
        throw 'Contact modification lost validation or requires a specific subgroup width'
    }
    $changes = spirv-dis "$build/vulkan/ContactChanges.spv"
    if ($LASTEXITCODE -or !($changes -match 'OpControlBarrier') -or ($changes -match 'OpAtomicIAdd')) {
        throw 'Contact compaction lost workgroup barriers or stable indexing'
    }
    $kernels = 'Context','ComputePass','ArticulationInertia','SDFTriangles','SDFQueue','SDFMeshes','SDFPatches','SDFContacts','SceneBodies','ScenePoses','SceneMeshQueries','SceneMeshes','BroadPhase','DirectRigid','TgsAverage','TgsBodies','TgsContacts','TgsPrep','TgsRouting','TgsFrame','ForceThreshold','PrimitiveNphase','MeshMidphase','PrimitiveManagers','RigidPartition','ContactChanges','ContactEvents' | ForEach-Object { "$objects/$_.cpp.obj" }
    $kernels += "$build/sdk_source_bin/CMakeFiles/LowLevel.dir/__/__/lowlevel/software/src/PxsContactManager.cpp.obj"
    $kernels += "$build/sdk_source_bin/CMakeFiles/LowLevel.dir/__/__/lowlevel/software/src/PxsIslandSim.cpp.obj"
    $kernels += "$build/sdk_source_bin/CMakeFiles/LowLevel.dir/__/__/lowlevel/software/src/PxsSimpleIslandManager.cpp.obj"
    $kernels += "$build/sdk_source_bin/CMakeFiles/PhysXTask.dir/__/__/task/src/TaskManager.cpp.obj"
    $kernels += "$build/sdk_source_bin/CMakeFiles/LowLevelAABB.dir/__/__/lowlevelaabb/src/BpFiltering.cpp.obj"
    $internal = 'lowlevelaabb/include','lowlevel/software/include','lowlevel/common/include/pipeline','lowlevel/api/include','lowleveldynamics/include','common/src','geomutils/src','geomutils/src/mesh','geomutils/include' | ForEach-Object { "/I$sdk/source/$_" }
    cl /nologo /O2 /MD /EHsc /std:c++17 /W4 /WX /DNDEBUG /DDISABLE_CUDA_PHYSX /DPX_PHYSX_CORE_EXPORTS "/I$sdk/include" "/I$sdk/source/vulkan" @internal "/I$env:VULKAN_SDK/Include" "$PSScriptRoot/TgsRegression.cpp" "/Fo$build/tgs.obj" "/Fe$bin/tgs.exe" /link @kernels "/LIBPATH:$bin" PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib "$env:VULKAN_SDK/Lib/vulkan-1.lib"
    if ($LASTEXITCODE) { throw 'Vulkan TGS test compilation failed' }
    & "$bin/tgs.exe" $Reference 2>&1 | Tee-Object -FilePath "$build/tgs.log"
    if ($LASTEXITCODE -or (Select-String -Path "$build/tgs.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error')) {
        throw "See $build/tgs.log"
    }
    Test-StockLog tgs "$build/tgs.log"
}
if (!$VulkanOnly) {
    $head = git -C "$Workspace/upstream/PhysX" rev-parse HEAD
    if ($head -ne '4f5f47733d72bc0966af6b1e469eb76acbae7d69') { throw 'Wrong PhysX reference revision' }
    Invoke-BroadPhaseTest cuda upstream/PhysX
}
Invoke-BroadPhaseTest vk engine
if (!$VulkanOnly -or $OfflineReference) {
    $baseline = if ($OfflineReference) { $OfflineReference } else { "$OutputRoot/cuda" }
    if (!$OfflineReference -or (Test-Path "$baseline/particle-scene-v4.trace")) {
        if ((Get-FileHash "$baseline/particle-scene-v4.trace").Hash -ne (Get-FileHash "$OutputRoot/vk/particle-scene-v4.trace").Hash) {
            throw 'Public particle scene traces differ'
        }
        Write-Host 'Particle scenes, callbacks and diffuse: 1831100 words identical'
    } elseif (Test-Path "$baseline/particle-scene-v3.trace") {
        $bytes = [IO.File]::ReadAllBytes("$OutputRoot/vk/particle-scene-v4.trace")
        $prefix = [IO.MemoryStream]::new($bytes, 0, 7009440, $false)
        try {
            if ((Get-FileHash "$baseline/particle-scene-v3.trace").Hash -ne (Get-FileHash -InputStream $prefix).Hash) {
                throw 'Public particle scene and callback traces differ'
            }
        } finally { $prefix.Dispose() }
        Write-Warning 'V3 particle trace verified. No diffuse reference available.'
    } elseif (Test-Path "$baseline/particle-scene-v2.trace") {
        $bytes = [IO.File]::ReadAllBytes("$OutputRoot/vk/particle-scene-v4.trace")
        $prefix = [IO.MemoryStream]::new($bytes, 0, 5898240, $false)
        try {
            if ((Get-FileHash "$baseline/particle-scene-v2.trace").Hash -ne (Get-FileHash -InputStream $prefix).Hash) {
                throw 'Public particle scene traces differ'
            }
        } finally { $prefix.Dispose() }
        Write-Warning 'V2 particle trace verified. No callback reference available.'
    } elseif (Test-Path "$baseline/particle-scene.trace") {
        $bytes = [IO.File]::ReadAllBytes("$OutputRoot/vk/particle-scene-v4.trace")
        $prefix = [IO.MemoryStream]::new($bytes, 0, 1179648, $false)
        try {
            if ((Get-FileHash "$baseline/particle-scene.trace").Hash -ne (Get-FileHash -InputStream $prefix).Hash) {
                throw 'Legacy public particle scene traces differ'
            }
        } finally { $prefix.Dispose() }
        Write-Warning 'Legacy particle trace verified. No fluid reference available.'
    } else { Write-Warning 'Legacy offline input without public particle reference. Scene binary comparison unavailable.' }
    python "$PSScriptRoot/CompareTraces.py" "$baseline/bp.trace" "$OutputRoot/vk/bp.trace" --scenes "$baseline/scene.trace" "$OutputRoot/vk/scene.trace" --resident "$OutputRoot/vk/scene.trace.direct" 2>&1 | Tee-Object -FilePath "$OutputRoot/vk/compare.log"
    if ($LASTEXITCODE) { throw 'Broadphase or scene traces differ' }
    Test-StockLog compare "$OutputRoot/vk/compare.log"
}
if (!$VulkanOnly) {
    New-ParticleReference
    New-SurfaceSceneReference
    New-SurfaceSelfReference
    New-SurfacePairReference
    New-SurfacePinReference
    foreach($kind in $surfaceBytes.Keys) { New-SurfaceReference $kind }
    New-VolumeReference Motion
    New-VolumeReference Elastic
    New-VolumeReference Voxel
    New-VolumeReference Stress
    New-VolumeReference Tree
    New-VolumeReference Response
    New-VolumeSceneReference
    New-ParticlePrimitiveReference
    New-ParticleConstraintReference
    New-ParticleBoxReference
    $ParticleReference = "$OutputRoot/cuda/particles.ref"
    New-TgsReference
    $TgsReference = "$OutputRoot/cuda/tgs.ref"
}
$script:femMismatch=$false
if ($ParticleReference) { Invoke-ParticleRegression }
if ($TgsReference) { Invoke-TgsRegression $TgsReference }
if ($script:femMismatch) { $script:utilityMismatch+='particles' }
if ($script:utilityMismatch.Count) {
    throw "CUDA trajectory mismatch in $($script:utilityMismatch -join ', '). See the respective logs in $OutputRoot/vk."
}
