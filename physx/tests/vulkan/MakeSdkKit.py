# SPDX-License-Identifier: Apache-2.0
"""Install, relocate and smoke-test the Windows Vulkan SDK before publishing a zip."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

from MakeValidationKit import BASE, ENGINE, TESTS, WORK, revision
from Validate import digest

TARGETS = ("PhysX", "PhysXCommon", "PhysXFoundation", "PhysXCooking",
           "PhysXExtensions", "PhysXPvdSDK", "PhysXCharacterKinematic", "PhysXVehicle")


def verify_build(build):
    values = {}
    for line in (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"(\w+):\w+=(.*)", line)
        if match:
            values[match[1]] = match[2]
    if (Path(values["CMAKE_HOME_DIRECTORY"]).resolve() != ENGINE / "physx"
            or values["CMAKE_BUILD_TYPE"].lower() != "release"
            or values["PX_GENERATE_GPU_PROJECTS"] != "OFF"
            or values["PX_GENERATE_VULKAN_PROJECTS"] != "ON"):
        raise SystemExit("Expected the current engine's CUDA-free Vulkan Release build")
    subprocess.run(["cmake", "--build", build, "--target", *TARGETS, "--parallel", "6"], check=True)


def smoke(root, build):
    # Build against the extracted distribution and restrict DLL resolution
    # to the staged DLLs and Windows system directories while testing.
    subprocess.run(["cmake", "-S", root / "example", "-B", build, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", f"-DPhysX_DIR={root}/lib/cmake/PhysX"], check=True)
    subprocess.run(["cmake", "--build", build], check=True)
    deps = subprocess.check_output(["ninja", "-C", build, "-t", "deps"])
    for header in (b"SurfaceActorRegression.h", b"PxVulkanDeformableSurface.h", b"VolumeActorRegression.h", b"PxVulkanDeformableVolume.h", b"ParticleCallbacks.h"):
        if header not in deps:
            raise SystemExit(f"Example header dependency not tracked: {header!r}")
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("CUDA") and k.upper() not in ("PATH", "VULKAN_SDK")}
    win = Path(os.environ["SystemRoot"])
    env["PATH"] = os.pathsep.join(map(str, [root / "bin", win / "System32", win]))
    for target in ("ParticleClient.exe", "DeformableClient.exe"):
        subprocess.run([build / target], cwd=build, env=env, check=True, timeout=120)


def pack(build, output, scratch, candidate):
    dest = scratch / "installed"
    subprocess.run(["cmake", "--install", build, "--config", "release",
                    "--prefix", dest], check=True)
    files = {p.relative_to(dest).as_posix(): p for p in dest.rglob("*") if p.is_file()}
    for name in ("CMakeLists.txt", "main.cpp", "RendererDevice.h", "Deformable.cpp", "ParticleIO.h", "ParticleCallbacks.h", "ParticleDiffuse.h"):
        files["example/" + name] = TESTS / "InstalledClient" / name
    for name in ("WindowsCompiler.cmake", "DeformableMaterialRegression.h", "DeformableShapeRegression.h", "SurfaceActorRegression.h", "VolumeActorRegression.h"):
        files["example/" + name] = TESTS / name
    files["README.zh-CN.md"] = TESTS / "InstalledClient" / "README.zh-CN.md"
    files["LICENSE.md"] = ENGINE / "physx" / "LICENSE.md"
    files["LICENSE-Repository.md"] = ENGINE / "LICENSE.md"
    # Keep the runtime file set identical to the application suite.
    dlls = {f"bin/{name}_64.dll" for name in TARGETS[:4]}
    if {n for n in files if n.lower().endswith(".dll")} != dlls:
        raise SystemExit("Unexpected SDK runtime files")
    for name in dlls:
        original = build / "lib/bin/win.x86_64.vc143.md/release" / Path(name).name
        if digest(files[name]) != digest(original):
            raise SystemExit(f"Installation mismatch: {name}")
        imports = subprocess.check_output(["dumpbin", "/dependents", files[name]])
        if re.search(rb"nvcuda|cudart|PhysXGpu", imports, re.I):
            raise SystemExit(f"Unexpected CUDA dependency: {name}")
    manifest = {"candidate": candidate, "base": BASE, "platform": "Windows x64", "mode": "Release",
                "cuda": False, "sha256": {k: digest(v) for k, v in sorted(files.items())}}
    archive = scratch / "candidate.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for name, path in sorted(files.items()):
            z.write(path, name)
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    extracted = scratch / "relocated SDK"
    with zipfile.ZipFile(archive) as z:
        z.extractall(extracted)
    for name, expected in manifest["sha256"].items():
        if digest(extracted / name) != expected:
            raise SystemExit(f"Extracted file mismatch: {name}")
    smoke(extracted, scratch / "client")
    if revision(ENGINE) != candidate:
        raise SystemExit("Source changed during packaging")
    # Temporary directory is on the destination volume. On Windows, rename
    # fails if another run created the output file in the meantime.
    archive.rename(output)
    print(digest(output), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--build", type=Path, default=WORK / "out/vk")
    args = parser.parse_args()
    if os.name != "nt" or args.archive.exists():
        raise SystemExit("Use a new output filename under Windows")
    if revision(WORK / "upstream/PhysX") != BASE:
        raise SystemExit("Unexpected PhysX baseline")
    candidate = revision(ENGINE)
    verify_build(args.build.resolve())
    with tempfile.TemporaryDirectory(prefix="pvs-", dir=args.archive.resolve().parent) as temp:
        pack(args.build.resolve(), args.archive.resolve(), Path(temp), candidate)


if __name__ == "__main__":
    main()
