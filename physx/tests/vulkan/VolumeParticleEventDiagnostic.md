# Isolating the PGS volume and particle stream dependency

Use a Windows release build of the original CUDA SDK generated with Ninja and compile_commands.json. Keep the source, object files, PhysXGpu.dll, original references and client executables intact. Build VolumeParticleLinkClient.cpp twice with TEST_CUDA for the stock SDK and the Vulkan SDK definitions for the candidate. Keep each executable beside its own SDK DLLs. Run from the x64 MSVC developer shell using a new output directory.

```powershell
python VolumeParticleEventDiagnostic.py D:/physx/out/cuda C:/baseline/triple.exe C:/candidate/triple.exe C:/captures/triple-01
python VolumeParticleEventDiagnostic.py D:/physx/out/cuda C:/baseline/volume.exe C:/candidate/volume.exe C:/captures/volume-01 --volume-only
python VolumeParticleEventDiagnostic.py D:/physx/out/cuda C:/baseline/multitet.exe C:/candidate/multitet.exe C:/captures/multitet-01 --multi-tet
python VolumeParticleEventDiagnostic.py D:/physx/out/cuda C:/baseline/ring.exe C:/candidate/ring.exe C:/captures/ring-01 --ring
```

Build VolumeParticleClient.cpp for the last three commands. Define TEST_PARTICLE_MULTITET for both executables of the third command only. This fixture covers a pair of tetrahedra sharing a face, with 24 modes of 16 frames and 43,008 components in each capture. Define TEST_PARTICLE_RING for the fourth command only. It closes the ring of four tetrahedra around their common edge and adds four modes near the exposed faces, giving 28 modes and 57,344 components. The default is two runs per configuration. Increase it using `--runs N`. The script requires an unused output directory and keeps all traces and logs. It returns 2 if any Vulkan comparison fails. The original absolute tolerance of 1e-6 applies to all comparisons. Read each Vulkan log for the mode, first mismatch and full count. The JSON file contains hashes, exit codes and all pairwise differences between reference captures.

- `stock` uses the stock executable and DLL without CUDA_LAUNCH_BLOCKING.
- `blocking` uses the same executable and DLL with CUDA_LAUNCH_BLOCKING=1 only in that process.
- `one-wait` runs an isolated diagnostic without launch blocking. It compiles one private copy of PxgSoftBodyCore.cpp and links the original GPU object list with just that object replaced. The copied PGS path adds the same reverse wait used by TGS immediately after the soft body stream waits on mSolveSoftBodyParticleEvent.

The PGS path in PxgSoftBodyCore.cpp solves the two projections on different streams. The soft body read of mSortedDeltaP in softBody.cu can overlap the next particle update from PxgCudaSolverCore.cpp. The latter schedules updateSortedVelocity, which can write the same element in particlesystem.cu. The reverse wait orders the consumer after both projections. Compare all three captures to isolate this dependency. A match against either diagnostic does not change the ordinary stock result.

For the triple fixture, the script also reports the first frame total linear momentum along z in mode 2. Each of the four volume vertices and both particles has unit mass. The root has mass 2 and the child mass 1. Only the second particle starts with z velocity 0.25. Gravity acts along y, so the expected total is 0.25 up to solver and floating point error. This independent check does not replace the component comparisons.
