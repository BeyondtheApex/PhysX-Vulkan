# SPDX-License-Identifier: Apache-2.0
"""Package a tested Windows Release tree and its pinned CUDA references."""
import argparse
from pathlib import Path
import json
import re
import subprocess
import zipfile

from Validate import BASE, FILES, PROGRAMS, REFERENCES, REQUIRED_OUTPUT, digest, missing_output

TESTS = Path(__file__).resolve().parent
ENGINE = TESTS.parents[2]
WORK = ENGINE.parent


def revision(path):
    def git(*args):
        return subprocess.check_output(["git", "-C", path, *args], text=True).strip()
    if git("status", "--porcelain"):
        raise SystemExit(f"Uncommitted changes in {path}")
    return git("rev-parse", "HEAD")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--build", type=Path, default=WORK / "out/standalone/vk")
    parser.add_argument("--reference", type=Path, default=WORK / "out/cuda")
    args = parser.parse_args()
    if revision(WORK / "upstream/PhysX") != BASE:
        raise SystemExit("Unexpected upstream checkout")
    candidate = revision(ENGINE)
    binaries = args.build / "lib/bin/win.x86_64.vc143.md/release"
    files = {f"bin/{name}": binaries / name for name in PROGRAMS}
    files.update({f"ref/{name}": args.reference / name for name in REFERENCES})
    files.update({"Validate.py": TESTS / "Validate.py", "CompareTraces.py": TESTS / "CompareTraces.py",
                  "README.md": TESTS / "ValidationKit.md", "LICENSE.md": ENGINE / "physx/LICENSE.md",
                  "LICENSE-repo.md": ENGINE / "LICENSE.md"})
    if files.keys() != FILES:
        raise SystemExit("Validation kit file list mismatch")
    trace = args.build / "particle-scene-v4.trace"
    if trace.stat().st_size != 7324400 or digest(trace) != digest(files["ref/particle-scene-v4.trace"]):
        raise SystemExit("Public particle scene trace mismatch")
    if files["ref/array-converter-v1.ref"].stat().st_size != 1606776:
        raise SystemExit("Unexpected array converter reference size")
    if files["ref/smoothing-v1.ref"].stat().st_size != 222336:
        raise SystemExit("Unexpected smoothing reference size")
    if files["ref/anisotropy-v1.ref"].stat().st_size != 667008:
        raise SystemExit("Unexpected anisotropy reference size")
    if files["ref/deformable-skinning-v1.ref"].stat().st_size != 1588620:
        raise SystemExit("Unexpected skinning reference size")
    if files["ref/sdf-builder-v1.ref"].stat().st_size != 2012672:
        raise SystemExit("Unexpected sdf_builder reference size")
    if files["ref/surface-kinematic-v1.ref"].stat().st_size != 466944:
        raise SystemExit("Unexpected surface_kinematic reference size")
    if files["ref/surface-kinematic-attachment-v1.ref"].stat().st_size != 475136:
        raise SystemExit("Unexpected surface_kinematic_attachment reference size")
    if files["ref/isosurface-v1.ref"].stat().st_size != 800696:
        raise SystemExit("Unexpected isosurface reference size")
    if files["ref/sparse-isosurface-v2.ref"].stat().st_size != 874084:
        raise SystemExit("Unexpected sparse_isosurface reference size")
    if files["ref/surface-dynamic-v1.ref"].stat().st_size != 453632:
        raise SystemExit("Unexpected surface_dynamic reference size")
    if files["ref/surface-volume-v2.ref"].stat().st_size != 74240:
        raise SystemExit("Unexpected surface_volume reference size")
    if files["ref/surface-dynamic-attachment-v1.ref"].stat().st_size != 475136:
        raise SystemExit("Unexpected surface_dynamic_attachment reference size")
    if files["ref/surface-volume-dynamic-v1.ref"].stat().st_size != 84480:
        raise SystemExit("Unexpected surface_volume_dynamic reference size")
    if files["ref/surface-flags-v1.ref"].stat().st_size != 356352:
        raise SystemExit("Unexpected surface_flags reference size")
    if files["ref/surface-volume-contacts-v1.ref"].stat().st_size != 103936:
        raise SystemExit("Unexpected surface_volume_contacts reference size")
    if files["ref/surface-volume-filter-v1.ref"].stat().st_size != 148480:
        raise SystemExit("Unexpected surface_volume_filter reference size")
    if files["ref/surface-particle-v1.ref"].stat().st_size != 122880:
        raise SystemExit("Unexpected surface_particle reference size")
    if files["ref/surface-particle-dynamic-v1.ref"].stat().st_size != 155648:
        raise SystemExit("Unexpected surface_particle_dynamic reference size")
    if files["ref/surface-particle-many-v1.ref"].stat().st_size != 3162624:
        raise SystemExit("Unexpected surface_particle_many reference size")
    if files["ref/volume-particle-v1.ref"].stat().st_size != 61440:
        raise SystemExit("Unexpected volume_particle reference size")
    if files["ref/volume-particle-disable-v1.ref"].stat().st_size != 36864:
        raise SystemExit("Unexpected volume_particle_disable reference size")
    if files["ref/surface-rigid-filter-v1.ref"].stat().st_size != 196992:
        raise SystemExit("Unexpected surface_rigid_filter reference size")
    if files["ref/volume-link-v1.ref"].stat().st_size != 81920:
        raise SystemExit("Unexpected volume_link reference size")
    if files["ref/volume-link-contact-v1.ref"].stat().st_size != 194560:
        raise SystemExit("Unexpected volume_link_contact reference size")
    if files["ref/surface-link-v1.ref"].stat().st_size != 60416:
        raise SystemExit("Unexpected surface_link reference size")
    if files["ref/surface-link-contact-v1.ref"].stat().st_size != 181248:
        raise SystemExit("Unexpected surface_link_contact reference size")
    if files["ref/aggregate-v1.ref"].stat().st_size != 12288:
        raise SystemExit("Unexpected aggregate reference size")
    if files["ref/volume-particle-link-v1.ref"].stat().st_size != 133120:
        raise SystemExit("Unexpected volume_particle_link reference size")
    if files["ref/surface-particle-link-v1.ref"].stat().st_size != 179200:
        raise SystemExit("Unexpected surface_particle_link reference size")
    if files["ref/surface-link-multi-v1.ref"].stat().st_size != 122368:
        raise SystemExit("Unexpected surface_link_multi reference size")
    if files["ref/surface-link-upload-v1.ref"].stat().st_size != 122368:
        raise SystemExit("Unexpected surface_link_upload reference size")
    if files["ref/volume-link-filter-v1.ref"].stat().st_size != 154624:
        raise SystemExit("Unexpected volume_link_filter reference size")
    if files["ref/volume-link-multi-hit-v1.ref"].stat().st_size != 53248:
        raise SystemExit("Unexpected volume_link_multi_hit reference size")
    if files["ref/surface-link-multi-hit-v1.ref"].stat().st_size != 38912:
        raise SystemExit("Unexpected surface_link_multi_hit reference size")
    if files["ref/ccd-extended-v1.ref"].stat().st_size != 27648:
        raise SystemExit("Unexpected ccd_extended reference size")
    if files["ref/ccd-v1.ref"].stat().st_size != 29952:
        raise SystemExit("Unexpected ccd reference size")
    if files["ref/ccd-resident-v1.ref"].stat().st_size != 15360:
        raise SystemExit("Unexpected ccd_resident reference size")
    if files["ref/fem-filter-callback-v1.ref"].stat().st_size != 27520:
        raise SystemExit("Unexpected fem_filter_callback reference size")
    if files["ref/fem-filter-updates-v1.ref"].stat().st_size != 19712:
        raise SystemExit("Unexpected fem_filter_updates reference size")
    if files["ref/mesh-plane-v1.ref"].stat().st_size != 65280:
        raise SystemExit("Unexpected mesh_plane reference size")
    if files["ref/mesh-plane-batch-v1.ref"].stat().st_size != 26112:
        raise SystemExit("Unexpected mesh_plane_batch reference size")
    if files["ref/mesh-plane-contacts-v1.ref"].stat().st_size != 26112:
        raise SystemExit("Unexpected mesh_plane_contacts reference size")
    if files["ref/mesh-plane-average-v1.ref"].stat().st_size != 65280:
        raise SystemExit("Unexpected mesh_plane_average reference size")
    if files["ref/mesh-field-v1.ref"].stat().st_size != 6144:
        raise SystemExit("Unexpected mesh_field reference size")
    if files["ref/convex-core-plane-v1.ref"].stat().st_size != 65536:
        raise SystemExit("Unexpected convex_core_plane reference size")
    if files["ref/convex-core-contact-v1.ref"].stat().st_size != 98304:
        raise SystemExit("Unexpected convex_core_contact reference size")
    if files["ref/convex-core-hull-v1.ref"].stat().st_size != 49152:
        raise SystemExit("Unexpected convex_core_hull reference size")
    if files["ref/convex-core-driven-v1.ref"].stat().st_size != 98304:
        raise SystemExit("Unexpected convex_core_driven reference size")
    if files["ref/convex-core-batch-v1.ref"].stat().st_size != 532480:
        raise SystemExit("Unexpected convex_core_batch reference size")
    if files["ref/convex-core-mesh-v1.ref"].stat().st_size != 301056:
        raise SystemExit("Unexpected convex_core_mesh reference size")
    if files["ref/convex-core-mesh-contacts-v1.ref"].stat().st_size != 301056:
        raise SystemExit("Unexpected convex_core_mesh_contacts reference size")
    if files["ref/convex-core-mesh-mixed-v1.ref"].stat().st_size != 51712:
        raise SystemExit("Unexpected convex_core_mesh_mixed reference size")
    if files["ref/surface-core-v1.ref"].stat().st_size != 184320:
        raise SystemExit("Unexpected surface_core reference size")
    if files["ref/surface-core-grid-v1.ref"].stat().st_size != 995328:
        raise SystemExit("Unexpected surface_core_grid reference size")
    if files["ref/volume-core-v1.ref"].stat().st_size != 61440:
        raise SystemExit("Unexpected volume_core reference size")
    if files["ref/volume-core-deep-v1.ref"].stat().st_size != 61440:
        raise SystemExit("Unexpected volume_core_deep reference size")
    if files["ref/volume-core-filter-v1.ref"].stat().st_size != 61440:
        raise SystemExit("Unexpected volume_core_filter reference size")
    if files["ref/surface-core-filter-v1.ref"].stat().st_size != 184320:
        raise SystemExit("Unexpected surface_core_filter reference size")
    if files["ref/convex-core-heightfield-v1.ref"].stat().st_size != 301056:
        raise SystemExit("Unexpected convex_core_heightfield reference size")
    if files["ref/convex-core-heightfield-mixed-v1.ref"].stat().st_size != 51712:
        raise SystemExit("Unexpected convex_core_heightfield_mixed reference size")
    if files["ref/fem-pair-flags-v1.ref"].stat().st_size != 80640:
        raise SystemExit("Unexpected fem_pair_flags reference size")
    if files["ref/fem-coupled-flags-v1.ref"].stat().st_size != 125568:
        raise SystemExit("Unexpected fem_coupled_flags reference size")
    if files["ref/fem-trigger-v1.ref"].stat().st_size != 35712:
        raise SystemExit("Unexpected fem_trigger reference size")
    if files["ref/rigid-pair-flags-v1.ref"].stat().st_size != 11520:
        raise SystemExit("Unexpected rigid_pair_flags reference size")
    if files["ref/convex-core-heightfield-relief-v1.ref"].stat().st_size != 301056:
        raise SystemExit("Unexpected convex_core_heightfield_relief reference size")
    if files["ref/direct-kinematic-v1.ref"].stat().st_size != 57600:
        raise SystemExit("Unexpected direct_kinematic reference size")
    if files["ref/direct-kinematic-rebind-case-v1.ref"].stat().st_size != 23040:
        raise SystemExit("Unexpected direct_kinematic_rebind_case reference size")
    if files["ref/direct-kinematic-target-v1.ref"].stat().st_size != 11520:
        raise SystemExit("Unexpected direct_kinematic_target reference size")
    if files["ref/particle-terrain-v1.ref"].stat().st_size != 297216:
        raise SystemExit("Unexpected particle_terrain reference size")
    if files["ref/particle-mixed-field-v1.ref"].stat().st_size != 99072:
        raise SystemExit("Unexpected particle_mixed_field reference size")
    if files["ref/particle-mixed-quad-v1.ref"].stat().st_size != 99072:
        raise SystemExit("Unexpected particle_mixed_quad reference size")
    if files["ref/sparse-capacity-v1.ref"].stat().st_size != 332664:
        raise SystemExit("Unexpected sparse_capacity reference size")
    if files["ref/direct-kinematic-loads-v1.ref"].stat().st_size != 276480:
        raise SystemExit("Unexpected direct_kinematic_loads reference size")
    if files["ref/articulation-properties-v1.ref"].stat().st_size != 15360:
        raise SystemExit("Unexpected articulation_properties reference size")
    if files["ref/particle-terrain-motion-v1.ref"].stat().st_size != 659456:
        raise SystemExit("Unexpected particle_terrain_motion reference size")
    if files["ref/link-contact-access-v1.ref"].stat().st_size != 6144:
        raise SystemExit("Unexpected link_contact_access reference size")
    if files["ref/link-contact-host-v1.ref"].stat().st_size != 3072:
        raise SystemExit("Unexpected link_contact_host reference size")
    if files["ref/particle-terrain-stress-v1.ref"].stat().st_size != 5528064:
        raise SystemExit("Unexpected particle_terrain_stress reference size")
    if files["ref/surface-particle-routing-v1.ref"].stat().st_size != 1054208:
        raise SystemExit("Unexpected surface_particle_routing reference size")
    if files["ref/particle-mixed-overflow-v1.ref"].stat().st_size != 99072:
        raise SystemExit("Unexpected particle_mixed_overflow reference size")
    if files["ref/direct-mass-frame-v1.ref"].stat().st_size != 110592:
        raise SystemExit("Unexpected direct_mass_frame reference size")
    if files["ref/particle-joint-feedback-v1.ref"].stat().st_size != 86016:
        raise SystemExit("Unexpected particle_joint_feedback reference size")
    if files["ref/particle-joint-child-v1.ref"].stat().st_size != 32768:
        raise SystemExit("Unexpected particle_joint_child reference size")
    if files["ref/particle-phases-v1.ref"].stat().st_size != 155520:
        raise SystemExit("Unexpected particle_phases reference size")
    if files["ref/particle-phase-switch-v1.ref"].stat().st_size != 27648:
        raise SystemExit("Unexpected particle_phase_switch reference size")
    if files["ref/contact-mask-v1.ref"].stat().st_size != 768:
        raise SystemExit("Unexpected contact_mask reference size")
    if files["ref/particle-callback-chain-v1.ref"].stat().st_size != 117600:
        raise SystemExit("Unexpected particle_callback_chain reference size")
    if files["ref/particle-callback-change-v1.ref"].stat().st_size != 84000:
        raise SystemExit("Unexpected particle_callback_change reference size")
    if files["ref/scene-lifecycle-v1.ref"].stat().st_size != 10880:
        raise SystemExit("Unexpected scene_lifecycle reference size")
    if files["ref/volume-sdf-mirror-v1.ref"].stat().st_size != 177280:
        raise SystemExit("Unexpected volume_sdf_mirror reference size")
    if files["ref/articulation-mass-frames-v1.ref"].stat().st_size != 128000:
        raise SystemExit("Unexpected articulation_mass_frames reference size")
    if files["ref/articulation-joint-frames-v1.ref"].stat().st_size != 64000:
        raise SystemExit("Unexpected articulation_joint_frames reference size")
    if files["ref/articulation-joint-limits-v1.ref"].stat().st_size != 67840:
        raise SystemExit("Unexpected articulation_joint_limits reference size")
    if files["ref/articulation-gravity-v1.ref"].stat().st_size != 16000:
        raise SystemExit("Unexpected articulation_gravity reference size")
    if files["ref/articulation-state-v1.ref"].stat().st_size != 56960:
        raise SystemExit("Unexpected articulation_state reference size")
    if files["ref/particle-callback-grid-v1.ref"].stat().st_size != 117600:
        raise SystemExit("Unexpected particle_callback_grid reference size")
    if files["ref/surface-particle-link-grid-v1.ref"].stat().st_size != 55296:
        raise SystemExit("Unexpected surface_particle_link_grid reference size")
    if files["ref/surface-particle-routing-grid-v1.ref"].stat().st_size != 1054208:
        raise SystemExit("Unexpected surface_particle_routing_grid reference size")
    if files["ref/articulation-matrices-v1.ref"].stat().st_size != 75264:
        raise SystemExit("Unexpected articulation_matrices reference size")
    if files["ref/particle-joint-modify-v1.ref"].stat().st_size != 36864:
        raise SystemExit("Unexpected particle_joint_modify reference size")
    if files["ref/fem-batch-attachments-v1.ref"].stat().st_size != 45560:
        raise SystemExit("Unexpected fem_batch_attachments reference size")
    if files["ref/particle-diffuse-contacts-v1.ref"].stat().st_size != 3456:
        raise SystemExit("Unexpected particle_diffuse_contacts reference size")
    if files["ref/articulation-residence-v1.ref"].stat().st_size != 18944:
        raise SystemExit("Unexpected articulation_residence reference size")
    if files["ref/particle-diffuse-prior-v1.ref"].stat().st_size != 4224:
        raise SystemExit("Unexpected particle_diffuse_prior reference size")
    if files["ref/particle-diffuse-terrain-v1.ref"].stat().st_size != 1920:
        raise SystemExit("Unexpected particle_diffuse_terrain reference size")
    if files["ref/articulation-residence-contact-v1.ref"].stat().st_size != 18432:
        raise SystemExit("Unexpected articulation_residence_contact reference size")
    if files["ref/articulation-drive-motion-v1.ref"].stat().st_size != 37632:
        raise SystemExit("Unexpected articulation_drive_motion reference size")
    if files["ref/fem-sleep-v1.ref"].stat().st_size != 196096:
        raise SystemExit("Unexpected fem_sleep reference size")
    if files["ref/articulation-tendon-array-v1.ref"].stat().st_size != 1280:
        raise SystemExit("Unexpected articulation_tendon_array reference size")
    if files["ref/fem-anchor-sleep-v1.ref"].stat().st_size != 98304:
        raise SystemExit("Unexpected fem_anchor_sleep reference size")
    if files["ref/surface-particle-sleep-v1.ref"].stat().st_size != 30720:
        raise SystemExit("Unexpected surface_particle_sleep reference size")
    if files["ref/particle-diffuse-order-v1.ref"].stat().st_size != 11520:
        raise SystemExit("Unexpected particle_diffuse_order reference size")
    if files["ref/fem-detached-sleep-v1.ref"].stat().st_size != 63488:
        raise SystemExit("Unexpected fem_detached_sleep reference size")
    if files["ref/particle-boundary-v1.ref"].stat().st_size != 40960:
        raise SystemExit("Unexpected particle_boundary reference size")
    if files["ref/fem-late-sleep-v1.ref"].stat().st_size != 37888:
        raise SystemExit("Unexpected fem_late_sleep reference size")
    if files["ref/volume-particle-multitet-v1.ref"].stat().st_size != 172032:
        raise SystemExit("Unexpected volume_particle_multitet reference size")
    if files["ref/direct-shape-v1.ref"].stat().st_size != 1792:
        raise SystemExit("Unexpected direct_shape reference size")
    if files["ref/volume-particle-ring-v1.ref"].stat().st_size != 229376:
        raise SystemExit("Unexpected volume_particle_ring reference size")
    if files["ref/fem-transition-sleep-v1.ref"].stat().st_size != 146624:
        raise SystemExit("Unexpected fem_transition_sleep reference size")
    if files["ref/fem-transition-self-v1.ref"].stat().st_size != 101120:
        raise SystemExit("Unexpected fem_transition_self reference size")
    if files["ref/direct-ccd-v1.ref"].stat().st_size != 2880:
        raise SystemExit("Unexpected direct_ccd reference size")
    if files["ref/direct-ccd-lifetime-v1.ref"].stat().st_size != 3456:
        raise SystemExit("Unexpected direct_ccd_lifetime reference size")
    if files["ref/particle-buffer-callback-v1.ref"].stat().st_size != 8192:
        raise SystemExit("Unexpected particle_buffer_callback reference size")
    if files["ref/particle-buffer-peer-v1.ref"].stat().st_size != 11264:
        raise SystemExit("Unexpected particle_buffer_peer reference size")
    if files["ref/fem-filter-lifetime-v1.ref"].stat().st_size != 266240:
        raise SystemExit("Unexpected fem_filter_lifetime reference size")
    if files["ref/broad-phase-selection-v1.ref"].stat().st_size != 61440:
        raise SystemExit("Unexpected broad_phase_selection reference size")
    if files["ref/fem-driver-sleep-v1.ref"].stat().st_size != 129024:
        raise SystemExit("Unexpected fem_driver_sleep reference size")
    if files["ref/fem-driver-shape-v1.ref"].stat().st_size != 129024:
        raise SystemExit("Unexpected fem_driver_shape reference size")
    if files["ref/fem-driver-stretch-v1.ref"].stat().st_size != 64512:
        raise SystemExit("Unexpected fem_driver_stretch reference size")
    if files["ref/fem-every-v1.ref"].stat().st_size != 64512:
        raise SystemExit("Unexpected fem_driver_every reference size")
    if files["ref/articulation-events-v1.ref"].stat().st_size != 36864:
        raise SystemExit("Unexpected articulation_events reference size")
    if files["ref/particle-broad-phase-v1.ref"].stat().st_size != 5760:
        raise SystemExit("Unexpected particle_broad_phase reference size")
    if files["ref/volume-sdk-broad-phase-v1.ref"].stat().st_size != 76800:
        raise SystemExit("Unexpected volume_sdk_broad_phase reference size")
    devices = set()
    for program in REQUIRED_OUTPUT:
        if program == "compare":
            continue
        log = args.build / f"{program}.log"
        text = log.read_text(encoding="utf-8", errors="replace")
        gpu = re.findall(r"^Regression GPU .+$", text, re.M)
        # The three volume retry cases run their trajectory executables
        # with --capacity. sparse_capacity has its own executable.
        binary = program.removesuffix("_capacity") if program in (
            "volume_particle_capacity", "volume_particle_multitet_capacity", "volume_particle_ring_capacity"
        ) else program
        if (log.stat().st_mtime_ns < files[f"bin/{binary}.exe"].stat().st_mtime_ns or
                len(gpu) != 1 or missing_output(program, text) or
                re.search(r"VUID-|SYNC-HAZARD|Validation Error", text, re.I)):
            raise SystemExit(f"Missing or invalid {program} run. Run Run-Windows.ps1 first.")
        devices.add(gpu[0])
    if len(devices) != 1:
        raise SystemExit("Regression logs report different adapters")
    with files["ref/tgs.ref"].open("rb") as f:
        if not f.read(32).startswith(b"PhysX-4f5f4773/TGS/68\0"):
            raise SystemExit("Unexpected TGS reference format")
    with files["ref/particles.ref"].open("rb") as f:
        if not f.read(32).startswith(b"PhysX-4f5f4773/Particles/11\0"):
            raise SystemExit("Unexpected particle reference format")
    primitive = files["ref/particle-primitives.ref"]
    with primitive.open("rb") as f:
        if primitive.stat().st_size != 8556652 or f.read(28) != b"PhysX-4f5f4773/Primitives/2\0":
            raise SystemExit("Unexpected particle primitive reference format")
    constraints = files["ref/particle-constraints.ref"]
    with constraints.open("rb") as f:
        if constraints.stat().st_size != 10533885 or f.read(29) != b"PhysX-4f5f4773/Constraints/2\0":
            raise SystemExit("Unexpected particle constraint reference format")
    box = files["ref/particle-box-v2.ref"]
    with box.open("rb") as f:
        if box.stat().st_size != 4693 or f.read(21) != b"PhysX-4f5f4773/Box/2\0":
            raise SystemExit("Unexpected particle box reference format")
    pairs = files["ref/particle-pair-modes-v4.ref"]
    with pairs.open("rb") as f:
        if pairs.stat().st_size != 17051 or f.read(27) != b"PhysX-4f5f4773/PairFlags/4\0":
            raise SystemExit("Unexpected particle filter reference format")
    hulls = files["ref/particle-hulls-v1.ref"]
    with hulls.open("rb") as f:
        if hulls.stat().st_size != 68119 or f.read(23) != b"PhysX-4f5f4773/Hulls/1\0":
            raise SystemExit("Unexpected particle hull reference format")
    cores = files["ref/particle-cores-v1.ref"]
    with cores.open("rb") as f:
        if cores.stat().st_size != 255383 or f.read(23) != b"PhysX-4f5f4773/Cores/1\0":
            raise SystemExit("Unexpected particle core reference format")
    meshes = files["ref/particle-meshes-v1.ref"]
    with meshes.open("rb") as f:
        if meshes.stat().st_size != 121622 or f.read(22) != b"PhysX-4f5f4773/Mesh/1\0":
            raise SystemExit("Unexpected particle mesh reference format")
    fields = files["ref/particle-sdf-v2.ref"]
    with fields.open("rb") as f:
        if fields.stat().st_size != 213269 or f.read(21) != b"PhysX-4f5f4773/SDF/2\0":
            raise SystemExit("Unexpected particle SDF reference format")
    for kind in ("stock", "propagated"):
        if files[f"ref/particle-links-{kind}-v1.ref"].stat().st_size != 94208:
            raise SystemExit(f"Incomplete {kind} link trace")
    for name, size in (("motion", 49446480), ("damping", 6087904), ("membrane", 10703328), ("shell", 10213328), ("scene", 4036608), ("contact", 12193192)):
        if files[f"ref/surface-{name}-v1.ref"].stat().st_size != size:
            raise SystemExit(f"Unexpected CUDA surface {name} reference")
    for name in ("ground", "groundmirror", "tiles", "tilesnet", "height", "heightnet", "masktiles", "maskheight",
                 "masktilesnet", "maskheightnet", "tilesnet-repeat", "heightnet-repeat", "fieldsurface", "fieldnet",
                 "maskfieldsurface", "maskfieldnet", "fieldnet-repeat", "maskfieldnet-repeat"):
        if files[f"ref/surface-{name}-v1.ref"].stat().st_size != (2523136 if "net" in name else 360448):
            raise SystemExit(f"Unexpected CUDA surface {name} reference")
    motion = files["ref/volume-motion-v1.ref"]
    with motion.open("rb") as f:
        if motion.stat().st_size != 21951078 or f.read(30) != b"PhysX-4f5f4773/VolumeMotion/1\0":
            raise SystemExit("Unexpected CUDA volume motion reference")
    elastic = files["ref/volume-elastic-v1.ref"]
    with elastic.open("rb") as f:
        if elastic.stat().st_size != 558383 or f.read(31) != b"PhysX-4f5f4773/VolumeElastic/1\0":
            raise SystemExit("Unexpected CUDA volume elasticity reference")
    voxel = files["ref/volume-voxel-v1.ref"]
    with voxel.open("rb") as f:
        if voxel.stat().st_size != 4512013 or f.read(29) != b"PhysX-4f5f4773/VolumeVoxel/1\0":
            raise SystemExit("Unexpected CUDA volume voxel reference")
    if files["ref/volume-v2.ref"].stat().st_size != 3882432:
        raise SystemExit("Incomplete CUDA volume scene trace")
    if files["ref/volume-reports-v1.ref"].stat().st_size != 24576:
        raise SystemExit("Incomplete CUDA volume reports")
    if files["ref/volume-sleep-v2.ref"].stat().st_size != 1253952:
        raise SystemExit("Incomplete CUDA volume sleep trace")
    if files["ref/volume-targets-v1.ref"].stat().st_size != 426560:
        raise SystemExit("Incomplete CUDA volume targets trace")
    if files["ref/volume-stress-v1.ref"].stat().st_size != 1551358:
        raise SystemExit("Incomplete CUDA volume stress trace")
    if files["ref/volume-limit-v1.ref"].stat().st_size != 1551358:
        raise SystemExit("Incomplete CUDA volume stress endpoint trace")
    if files["ref/volume-scene-stress-v1.ref"].stat().st_size != 110592:
        raise SystemExit("Incomplete CUDA scene stress trace")
    if files["ref/volume-response-v1.ref"].stat().st_size != 3669726:
        raise SystemExit("Invalid CUDA self contact reference")
    if files["ref/volume-tree-v1.ref"].stat().st_size != 8582304:
        raise SystemExit("Incomplete CUDA volume BV32 trace")
    for key, size in (("volume-pair-v2.ref", 442368), ("volume-floor-v1.ref", 294912),
                      ("volume-sphere-v1.ref", 331776), ("volume-blend-v1.ref", 442368),
                      ("volume-static-filter-v1.ref", 147456), ("volume-capsule-v1.ref", 442368),
                      ("volume-box-v1.ref", 442368), ("volume-hull-v1.ref", 589824),
                      ("volume-hull-pair-v1.ref", 147456),
                      ("volume-mesh-v1.ref", 442368), ("volume-field-v1.ref", 442368),
                      ("volume-kinematic-v1.ref", 1474560),
                      ("volume-dynamic-v1.ref", 1441792), ("volume-compound-v1.ref", 1802240),
                      ("volume-tet-pair-v1.ref", 2359296), ("volume-tet-pair-repeat-v1.ref", 2359296),
                      ("volume-moving-v1.ref", 2162688),
                      ("volume-anchor-pair-v1.ref", 589824),
                      ("volume-anchor-v1.ref", 589824), ("volume-anchor-identity-v1.ref", 589824), ("volume-anchor-retain-v1.ref", 589824),
                      ("volume-driver-filter-v1.ref", 589824), ("volume-driver-field-mask-v1.ref", 36864),
                      ("volume-interior-v1.ref", 1867520), ("volume-sdf-v1.ref", 589824),
                      ("volume-sdf-pair-v1.ref", 147456), ("volume-sdf-material-v1.ref", 147456),
                      ("sdf-texture-v1.ref", 4456448),
                      ("volume-filter-v1.ref", 67680), ("volume-filter-reports-v1.ref", 4096),
                      ("volume-self-v1.ref", 67680), ("volume-self-reports-v1.ref", 4096),
                      ("volume-grid-v1.ref", 3079344), ("volume-grid-reports-v1.ref", 2048),
                      ("volume-grid-stress-v1.ref", 7077888)):
        if files["ref/" + key].stat().st_size != size:
            raise SystemExit("Incomplete CUDA grid trace: " + key)
    manifest = {"format": 209, "base": BASE, "candidate": candidate,
                "sha256": {k: digest(v) for k, v in sorted(files.items())}}
    with zipfile.ZipFile(args.archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, path in sorted(files.items()):
            z.write(path, name)
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    print(digest(args.archive), args.archive)


if __name__ == "__main__":
    main()
