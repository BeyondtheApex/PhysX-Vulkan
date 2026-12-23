# SPDX-License-Identifier: Apache-2.0
"""Run a trusted, extracted PhysX validation archive on a Windows Vulkan GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import struct
import tempfile
import time

ROOT = Path(__file__).resolve().parent
PROGRAMS = ("particle_client.exe", "bp.exe", "tgs.exe", "resources.exe", "particles.exe", "PhysX_64.dll", "PhysXCommon_64.dll",
            "PhysXFoundation_64.dll", "PhysXCooking_64.dll")
REFERENCES = ("particle-scene-v2.trace", "bp.trace", "scene.trace", "tgs.ref", "particles.ref")
PARTICLE_CHECKS = ("Particle actors:", "Particle calibration:", "Resident twin systems:", "Particle SDK:", "Particle residency:",
                   "Particle transfers:", "Particle bounds:", "Particle broad phase:", "Particle scene materials:",
                   "Particle chain:", "Particle vorticity:")
BASE = "4f5f47733d72bc0966af6b1e469eb76acbae7d69"
FILES = ({f"bin/{name}" for name in PROGRAMS} | {f"ref/{name}" for name in REFERENCES} |
         {"Validate.py", "CompareTraces.py", "LICENSE.md", "LICENSE-repo.md", "README.md"})


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def particle_difference(reference, candidate):
    """The client writes four 8-frame solid cases then four 32-frame fluid cases."""
    count = 1024
    frame_bytes = count * 9 * 4
    expected = 160 * frame_bytes
    for path in (reference, candidate):
        if not path.is_file() or path.stat().st_size != expected:
            return {"invalid_size": str(path), "expected_bytes": expected}
    a, b = reference.read_bytes(), candidate.read_bytes()
    if a == b:
        return None
    offset = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y) & ~3
    frame, byte = divmod(offset, frame_bytes)
    case, local = divmod(frame, 8) if frame < 32 else divmod(frame - 32, 32)
    if frame >= 32:
        case += 4
    bank, word = divmod(byte // 4, 4 * count)
    particle, axis = divmod(word, 4) if bank < 2 else (word, 0)
    field = (("x", "y", "z", "inverse_mass"), ("vx", "vy", "vz", "vw"), ("phase",))[bank][axis]
    return {"solver": ("PGS", "TGS")[case % 2],
            "scene": ("free", "pairs", "sparse fluid", "dense fluid")[case // 2],
            "frame": local + 1, "particle": particle, "field": field,
            "cuda": hex(struct.unpack_from("<I", a, offset)[0]),
            "vulkan": hex(struct.unpack_from("<I", b, offset)[0])}


def verify():
    data = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    if data["base"] != BASE or data["format"] != 4 or set(data["sha256"]) != FILES:
        raise SystemExit("Unexpected SDK revision or incomplete manifest")
    for name, expected in data["sha256"].items():
        if digest(ROOT / name) != expected:
            raise SystemExit(f"SHA-256 mismatch for {name}")
    if {p.name for p in (ROOT / "bin").iterdir()} != set(PROGRAMS):
        raise SystemExit("Unexpected files in bin")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, help="Index from Vulkan physical device enumeration")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.device is not None and not 0 <= args.device < 0xffffffff:
        parser.error("invalid physical device index")
    meta = verify()
    print("Validated package hashes for", meta["candidate"], flush=True)
    if args.verify_only:
        return 0
    out = Path(tempfile.mkdtemp(prefix="results-", dir=ROOT))
    print("Results", out, flush=True)
    # Pass relative ASCII trace paths to the C++ tests even on non-ASCII installs.
    device = [] if args.device is None else ["--device", str(args.device)]
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("CUDA")}
    env["VK_LAYER_VALIDATE_SYNC"] = "1"
    steps = [
        ("bp", [ROOT / "bin/bp.exe", "bp.trace", "scene.trace", *device]),
        ("compare", [sys.executable, "-I", ROOT / "CompareTraces.py", "../ref/bp.trace",
                     "bp.trace", "--scenes", "../ref/scene.trace", "scene.trace"]),
        ("resources", [ROOT / "bin/resources.exe", *device]),
        ("particle_client", [ROOT / "bin/particle_client.exe", "particle-scene-v2.trace", *device]),
        ("particles", [ROOT / "bin/particles.exe", "../ref/particles.ref", *device]),
        ("tgs", [ROOT / "bin/tgs.exe", "../ref/tgs.ref", *device]),
    ]
    report = {"package": digest(ROOT / "manifest.json"), "candidate": meta["candidate"],
              "base": BASE, "requested_device": args.device, "steps": {}}
    gpus = []
    for label, cmd in steps:
        print("Running", label, flush=True)
        start = time.monotonic()
        log = out / (label + ".log")
        with log.open("wb") as f:
            try:
                status = subprocess.run(cmd, cwd=out, stdout=f, stderr=subprocess.STDOUT,
                                        env=env, timeout=1800).returncode
            except (OSError, subprocess.TimeoutExpired) as exc:
                f.write(str(exc).encode("utf-8"))
                status = -1
        text = log.read_text(encoding="utf-8", errors="replace")
        issues = len(re.findall(r"VUID-|SYNC-HAZARD|Validation Error", text, re.I))
        gpu = re.findall(r"^Regression GPU .+$", text, re.M)
        passed = status == 0 and not issues
        if label == "particle_client":
            trace = out / "particle-scene-v2.trace"
            diff = particle_difference(ROOT / "ref/particle-scene-v2.trace", trace)
            if diff:
                report["first_particle_difference"] = diff
                print("Particle trace mismatch", diff, flush=True)
                passed = False
        if label == "particles":
            passed &= all(marker in text for marker in PARTICLE_CHECKS)
        if label != "compare":
            passed &= len(gpu) == 1
            gpus.extend(gpu)
        report["steps"][label] = {"exit": status, "validation_markers": issues,
                                  "seconds": round(time.monotonic() - start, 3),
                                  "devices": gpu, "passed": passed}
        print(label, "passed" if passed else "FAILED", *gpu, flush=True)
    report["same_device"] = len(gpus) == len(steps) - 1 and len(set(gpus)) == 1
    ok = report["same_device"] and all(s["passed"] for s in report["steps"].values())
    report["regression_passed"] = ok
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Regression passed with existing tolerances and known gaps" if ok else "Regression FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
