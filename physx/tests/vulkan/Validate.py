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
PROGRAMS = ("volume_sdk_broad_phase.exe", "particle_broad_phase.exe", "articulation_events.exe", "fem_driver_every.exe", "fem_driver_stretch.exe", "fem_driver_shape.exe", "fem_driver_sleep.exe", "broad_phase_selection.exe", "fem_filter_lifetime.exe", "particle_buffer_peer_reject.exe", "particle_buffer_peer.exe", "particle_buffer_callback_reject.exe", "particle_buffer_callback.exe", "direct_ccd_lifetime_queued.exe", "direct_ccd_lifetime.exe", "direct_ccd_queued.exe", "direct_ccd.exe", "fem_transition_self.exe", "fem_transition_sleep.exe", "volume_particle_ring.exe", "direct_shape_queued.exe", "direct_shape.exe", "volume_particle_multitet.exe", "direct_kinematic_target_queued.exe", "direct_kinematic_rebind_case_queued.exe", "direct_mass_frame_queued.exe", "direct_kinematic_loads_queued.exe", "direct_kinematic_queued.exe", "articulation_mass_frames_queued.exe", "articulation_residence_contact_queued.exe", "articulation_residence_queued.exe", "fem_late_sleep.exe", "particle_boundary.exe", "fem_detached_sleep.exe", "articulation_properties_queued.exe", "articulation_state_queued.exe", "articulation_matrices_queued.exe", "particle_diffuse_order.exe", "surface_particle_sleep.exe", "fem_anchor_sleep.exe", "articulation_state_device.exe", "articulation_drive_motion_device.exe", "articulation_matrices_device.exe", "direct_kinematic_target_device.exe", "direct_kinematic_rebind_case_device.exe", "direct_mass_frame_device.exe", "direct_kinematic_loads_device.exe", "direct_kinematic_device.exe", "articulation_residence_contact_device.exe", "articulation_residence_device.exe", "articulation_tendon_array.exe", "fem_sleep.exe", "articulation_drive_motion.exe", "articulation_residence_contact.exe", "particle_diffuse_terrain.exe", "particle_diffuse_prior.exe", "articulation_residence.exe", "particle_diffuse_contacts.exe", "fem_batch_attachments.exe", "particle_joint_modify.exe", "particle_callback_fem_retry.exe", "articulation_matrices.exe", "surface_particle_routing_grid.exe", "surface_particle_link_grid.exe", "particle_callback_grid.exe", "articulation_state.exe", "articulation_gravity.exe", "articulation_joint_limits.exe", "particle_callback_failure.exe", "articulation_joint_frames.exe", "articulation_mass_frames.exe", "volume_sdf_mirror.exe", "scene_lifecycle.exe", "particle_callback_change.exe", "particle_callback_retry.exe", "particle_callback_chain.exe", "contact_mask.exe", "particle_phase_switch.exe", "particle_phases.exe", "particle_joint_child.exe", "particle_joint_feedback.exe", "direct_mass_frame.exe", "particle_mixed_overflow.exe", "surface_particle_routing.exe", "particle_terrain_stress.exe", "link_contact_host.exe", "link_contact_access.exe", "particle_terrain_motion.exe", "articulation_properties.exe", "direct_kinematic_loads.exe", "sparse_capacity.exe", "particle_terrain_rebind.exe", "particle_mixed_quad.exe", "particle_mixed_field.exe", "particle_terrain.exe", "direct_kinematic_target.exe", "direct_kinematic_rebind_case.exe", "direct_kinematic.exe", "convex_core_heightfield_relief.exe", "rigid_pair_flags.exe", "fem_trigger.exe", "fem_coupled_flags.exe", "fem_pair_flags.exe", "convex_core_heightfield_mixed.exe", "convex_core_heightfield.exe", "surface_core_filter.exe", "volume_core_filter.exe", "volume_core_deep.exe", "volume_core.exe", "surface_core_grid.exe", "surface_core.exe", "convex_core_mesh_mixed.exe", "convex_core_mesh_contacts.exe", "convex_core_mesh.exe", "convex_core_batch.exe", "convex_core_driven.exe", "convex_core_hull.exe", "convex_core_contact.exe", "convex_core_plane.exe", "fem_post_solve.exe", "articulation_submit.exe", "particle_callback_guard.exe", "mesh_field.exe", "mesh_plane_average.exe", "mesh_plane_contacts.exe", "mesh_plane_batch.exe", "mesh_plane.exe", "fem_filter_updates.exe", "fem_filter_callback.exe", "ccd_resident.exe", "ccd.exe", "ccd_extended.exe", "surface_link_multi_hit.exe", "volume_link_multi_hit.exe", "surface_link_contact_rebind.exe", "volume_link_filter_rebind.exe", "volume_link_filter.exe", "surface_link_rebind.exe", "surface_link_upload.exe", "surface_link_multi.exe", "surface_particle_link.exe", "volume_particle_link.exe", "aggregate.exe", "surface_link_contact.exe", "surface_link.exe", "volume_link_rebind.exe", "volume_link_contact.exe", "volume_link.exe", "surface_rigid_filter.exe", "volume_particle_disable.exe", "volume_particle.exe", "surface_particle_many.exe", "surface_particle_dynamic.exe", "surface_particle.exe", "surface_volume_filter.exe", "surface_volume_contacts.exe", "surface_flags.exe", "surface_volume_dynamic.exe", "surface_dynamic_attachment.exe", "surface_volume.exe", "surface_dynamic.exe", "sparse_isosurface.exe", "isosurface.exe", "surface_kinematic_attachment.exe", "surface_kinematic.exe", "sdf_builder.exe", "skinning.exe", "anisotropy.exe", "smoothing.exe", "array_converter.exe", "particle_client.exe", "bp.exe", "tgs.exe", "resources.exe", "particles.exe", "PhysX_64.dll", "PhysXCommon_64.dll",
            "PhysXFoundation_64.dll", "PhysXCooking_64.dll")
REFERENCES = ("volume-sdk-broad-phase-v1.ref", "particle-broad-phase-v1.ref", "articulation-events-v1.ref", "fem-every-v1.ref", "fem-driver-stretch-v1.ref", "fem-driver-shape-v1.ref", "fem-driver-sleep-v1.ref", "broad-phase-selection-v1.ref", "fem-filter-lifetime-v1.ref", "particle-buffer-peer-v1.ref", "particle-buffer-callback-v1.ref", "direct-ccd-lifetime-v1.ref", "direct-ccd-v1.ref", "fem-transition-self-v1.ref", "fem-transition-sleep-v1.ref", "volume-particle-ring-v1.ref", "direct-shape-v1.ref", "volume-particle-multitet-v1.ref", "fem-late-sleep-v1.ref", "particle-boundary-v1.ref", "fem-detached-sleep-v1.ref", "particle-diffuse-order-v1.ref", "surface-particle-sleep-v1.ref", "fem-anchor-sleep-v1.ref", "articulation-tendon-array-v1.ref", "fem-sleep-v1.ref", "articulation-drive-motion-v1.ref", "articulation-residence-contact-v1.ref", "particle-diffuse-terrain-v1.ref", "particle-diffuse-prior-v1.ref", "articulation-residence-v1.ref", "particle-diffuse-contacts-v1.ref", "fem-batch-attachments-v1.ref", "particle-joint-modify-v1.ref", "articulation-matrices-v1.ref", "surface-particle-routing-grid-v1.ref", "surface-particle-link-grid-v1.ref", "particle-callback-grid-v1.ref", "articulation-state-v1.ref", "articulation-gravity-v1.ref", "articulation-joint-limits-v1.ref", "articulation-joint-frames-v1.ref", "articulation-mass-frames-v1.ref", "volume-sdf-mirror-v1.ref", "scene-lifecycle-v1.ref", "particle-callback-change-v1.ref", "particle-callback-chain-v1.ref", "contact-mask-v1.ref", "particle-phase-switch-v1.ref", "particle-phases-v1.ref", "particle-joint-child-v1.ref", "particle-joint-feedback-v1.ref", "direct-mass-frame-v1.ref", "particle-mixed-overflow-v1.ref", "surface-particle-routing-v1.ref", "particle-terrain-stress-v1.ref", "link-contact-host-v1.ref", "link-contact-access-v1.ref", "particle-terrain-motion-v1.ref", "articulation-properties-v1.ref", "direct-kinematic-loads-v1.ref", "sparse-capacity-v1.ref", "particle-mixed-quad-v1.ref", "particle-mixed-field-v1.ref", "particle-terrain-v1.ref", "direct-kinematic-target-v1.ref", "direct-kinematic-rebind-case-v1.ref", "direct-kinematic-v1.ref", "convex-core-heightfield-relief-v1.ref", "rigid-pair-flags-v1.ref", "fem-trigger-v1.ref", "fem-coupled-flags-v1.ref", "fem-pair-flags-v1.ref", "convex-core-heightfield-mixed-v1.ref", "convex-core-heightfield-v1.ref", "surface-core-filter-v1.ref", "volume-core-filter-v1.ref", "volume-core-deep-v1.ref", "volume-core-v1.ref", "surface-core-grid-v1.ref", "surface-core-v1.ref", "convex-core-mesh-mixed-v1.ref", "convex-core-mesh-contacts-v1.ref", "convex-core-mesh-v1.ref", "convex-core-batch-v1.ref", "convex-core-driven-v1.ref", "convex-core-hull-v1.ref", "convex-core-contact-v1.ref", "convex-core-plane-v1.ref", "mesh-field-v1.ref", "mesh-plane-average-v1.ref", "mesh-plane-contacts-v1.ref", "mesh-plane-batch-v1.ref", "mesh-plane-v1.ref", "fem-filter-updates-v1.ref", "fem-filter-callback-v1.ref", "ccd-resident-v1.ref", "ccd-v1.ref", "ccd-extended-v1.ref", "surface-link-multi-hit-v1.ref", "volume-link-multi-hit-v1.ref", "volume-link-filter-v1.ref", "surface-link-upload-v1.ref", "surface-link-multi-v1.ref", "surface-particle-link-v1.ref", "volume-particle-link-v1.ref", "aggregate-v1.ref", "surface-link-contact-v1.ref", "surface-link-v1.ref", "volume-link-contact-v1.ref", "volume-link-v1.ref", "surface-rigid-filter-v1.ref", "volume-particle-disable-v1.ref", "volume-particle-v1.ref", "surface-particle-many-v1.ref", "surface-particle-dynamic-v1.ref", "surface-particle-v1.ref", "surface-volume-filter-v1.ref", "surface-volume-contacts-v1.ref", "surface-flags-v1.ref", "surface-volume-dynamic-v1.ref", "surface-dynamic-attachment-v1.ref", "surface-volume-v2.ref", "surface-dynamic-v1.ref", "sparse-isosurface-v2.ref", "isosurface-v1.ref", "surface-kinematic-attachment-v1.ref", "surface-kinematic-v1.ref", "sdf-builder-v1.ref", "deformable-skinning-v1.ref", "anisotropy-v1.ref", "smoothing-v1.ref", "array-converter-v1.ref", "particle-scene-v4.trace", "bp.trace", "scene.trace", "tgs.ref", "particles.ref", "particle-primitives.ref", "particle-constraints.ref", "particle-box-v2.ref", "particle-pair-modes-v4.ref", "particle-hulls-v1.ref", "particle-cores-v1.ref", "particle-meshes-v1.ref", "particle-sdf-v2.ref", "particle-links-stock-v1.ref", "particle-links-propagated-v1.ref", "surface-membrane-v1.ref", "surface-shell-v1.ref", "surface-scene-v1.ref", "surface-contact-v1.ref", "surface-self-v1.ref", "surface-pair-v1.ref", "surface-pair-near-v1.ref", "surface-stitch-v1.ref", "surface-patch-v1.ref", "surface-world-v1.ref", "surface-static-v1.ref", "surface-offset-v1.ref", "surface-floor-v1.ref", "surface-corner-v1.ref", "surface-corner-repeat-v1.ref", "surface-ball-v1.ref", "surface-net-v1.ref", "surface-net-repeat-v1.ref", "surface-far-v1.ref", "surface-capsule-v1.ref",
    "surface-maskplane-v1.ref", "surface-maskball-v1.ref", "surface-maskcapsule-v1.ref", "surface-masknet-v1.ref",
    "surface-box-v1.ref", "surface-tilt-v1.ref", "surface-boxnet-v1.ref", "surface-maskbox-v1.ref", "surface-maskboxnet-v1.ref", "surface-boxnet-repeat-v1.ref", "surface-maskboxnet-repeat-v1.ref",
    "surface-hull-v1.ref", "surface-prism-v1.ref", "surface-cap-v1.ref", "surface-hullnet-v1.ref", "surface-maskprism-v1.ref", "surface-maskhullnet-v1.ref", "surface-hullnet-repeat-v1.ref", "surface-maskhullnet-repeat-v1.ref", "surface-cap-repeat-v1.ref",
    "surface-ground-v1.ref", "surface-groundmirror-v1.ref", "surface-tiles-v1.ref", "surface-tilesnet-v1.ref", "surface-height-v1.ref", "surface-heightnet-v1.ref", "surface-masktiles-v1.ref", "surface-maskheight-v1.ref", "surface-masktilesnet-v1.ref", "surface-maskheightnet-v1.ref", "surface-tilesnet-repeat-v1.ref", "surface-heightnet-repeat-v1.ref", "surface-fieldsurface-v1.ref", "surface-fieldnet-v1.ref", "surface-maskfieldsurface-v1.ref", "surface-maskfieldnet-v1.ref", "surface-fieldnet-repeat-v1.ref", "surface-maskfieldnet-repeat-v1.ref",
    "surface-maskduo-v1.ref", "surface-masktrio-v1.ref", "surface-maskself-v1.ref", "surface-maskreset-v1.ref", "surface-maskcontrol-v1.ref", "surface-grid-v1.ref", "surface-grid-repeat-v1.ref", "surface-layers-v1.ref", "surface-layers-repeat-v1.ref", "surface-motion-v1.ref", "surface-damping-v1.ref", "volume-motion-v1.ref", "volume-elastic-v1.ref", "volume-voxel-v1.ref", "volume-v2.ref", "volume-reports-v1.ref", "volume-sleep-v2.ref", "volume-targets-v1.ref", "volume-stress-v1.ref", "volume-scene-stress-v1.ref", "volume-limit-v1.ref", "volume-tree-v1.ref", "volume-pair-v2.ref", "volume-floor-v1.ref", "volume-sphere-v1.ref", "volume-blend-v1.ref", "volume-static-filter-v1.ref", "volume-capsule-v1.ref", "volume-box-v1.ref", "volume-hull-v1.ref", "volume-hull-pair-v1.ref", "volume-mesh-v1.ref", "volume-field-v1.ref", "volume-interior-v1.ref", "volume-sdf-v1.ref", "volume-sdf-pair-v1.ref", "volume-kinematic-v1.ref", "volume-compound-v1.ref", "volume-dynamic-v1.ref", "volume-moving-v1.ref", "volume-tet-pair-v1.ref", "volume-tet-pair-repeat-v1.ref", "volume-anchor-pair-v1.ref", "volume-anchor-v1.ref", "volume-anchor-identity-v1.ref", "volume-anchor-retain-v1.ref", "volume-driver-filter-v1.ref", "volume-driver-field-mask-v1.ref", "volume-sdf-material-v1.ref", "sdf-texture-v1.ref", "volume-response-v1.ref", "volume-filter-v1.ref", "volume-filter-reports-v1.ref", "volume-self-v1.ref", "volume-self-reports-v1.ref", "volume-grid-v1.ref", "volume-grid-reports-v1.ref", "volume-grid-stress-v1.ref")
PARTICLE_CHECKS = ("Public rigid element groups: 8 wildcard descriptors and 12 invalid descriptors verified",
                   "Surface plane rollback: 16 overflows, public buffers and retry verified",
                   "Surface ground reflections: 90112 values identical under eight sign masks",
                   "Surface shared dynamic capsule: exact capacity, unpublished pose and retry passed",
                   "Surface rigid scene capacity: PGS and TGS shared limits, rollback and retry passed",
                   "Surface terrain pairs: 14 exact fits, 14 overflows and retries verified",
                   "Surface height rollback: 16 exact fits, 16 overflows and retries verified",
                   "Surface tiles rollback: 16 exact fits, 16 overflows and retries verified",
                   "Surface grid Vulkan repeat: 229376 words identical",
                   "Surface layers Vulkan repeat: 1581056 words identical",
                   "Surface filter reset: 81920 values exact,",
                   "Surface filter scope: 135168 three-actor values exact",
                   "Surface cap rollback: 16 exact fits, 16 overflows and retries verified",
                   "Surface hull rollback: 16 exact fits, 16 overflows and retries verified",
                   "Surface box rollback: 16 exact fits, 16 overflows and retries verified",
                   "Surface duo 0: 0/180224 above 1e-5,",
                   "Surface duo 1: 0/180224 above 1e-5,",
                   "Surface contacts: 2081218 words, VT 10332 EE 9370,",
                   "Surface topology: 6 meshes, 1901 constraints, 3282 terminal copies",
                   "Public surface scenes: 2304 frames, 1009152 values, 0 over tolerance,",
                   "Surface membrane: 2280928 words,", "Surface shell: 1812528 words,",
                   "Surface motion: 1040 CUDA stages, 10710880 words,", "Surface damping: 811584 words,",
                   "Volume motion: 480 bodies, 22 CUDA snapshots, 11 device faults and rollback passed",
                   "Volume elastic: 12 CUDA iterations, 111456 components, 15 GPU faults and retry passed",
                   "Volume voxel: 24 CUDA iterations, 900936 components, 30 GPU faults and retry passed",
                   "FEM scene materials: independent volume and surface snapshots passed",
                   "Volume scene stress: 768 frames, 27648 CUDA tensor components passed",
                   "Volume grid: 64 frames, 559872 dynamic and 1769472 stress components passed",
                   "Volume public self: 128 CUDA frames, 12288 dynamic components, 1024 reports and rest filtering passed",
                   "Volume filters: 128 CUDA frames, pairs, wildcard, duplicate and release passed",
                   "Volume impulses: 44 exact mixed reductions, 1 to 4096 slots, 1 to 64 bodies passed",
                   "Volume signed field 18432 values,",
                   "Volume dynamic capacity: two contacts, exact fit and overflow without partial publication passed",
                   "Volume plane capacity: exact fit, overflow, publication and reversible preflight passed",
                   "SDF linear texture: 0/1114112 differences, max 0",
                   "Volume interior: 3072 tetrahedra, 40 CUDA frames, 466880 components passed",
                   "Volume SDF: 2048 CUDA frames, 147456 components, dense and sparse 8/16/32 passed",
                   "Volume driver filters: 1920 CUDA frames, 128 shape mask diagnostic frames and actor release passed",
                   "Volume tetrahedron attachments: strided endpoints, three volumes, reinsertion and destruction passed",
                   "Volume moving attachments: 6144 CUDA frames, 540672 components, two-way impulses, wakeup and reinsertion passed",
                   "Volume attachment capacity: two-way overflow isolation, mode switch and endpoint destruction passed",
                   "Volume anchor pairs: 1024 CUDA frames, 147456 components, shared contacts and endpoint lifetime passed",
                   "Volume anchors: 2048 CUDA identity frames, 147456 components, both endpoint orders and release passed",
                   "Volume compound: 5120 CUDA frames, 450560 components, two shapes, filters and reinsertion passed",
                   "Volume dynamic: 4096 CUDA frames, 360448 components, two-way impulses, sleep and active iteration counts passed",
                   "Volume kinematic: 5120 CUDA frames, 368640 components, 8 geometries, rotation, locks and settling passed",
                   "Volume SDF instances: 512 CUDA material diagnostic frames, 36864 components passed",
                   "Volume SDF capacity: 2 contacts, exact fit, overflow and publication passed",
                   "Volume mesh sparse: 512 CUDA frames, 36864 components passed",
                   "Volume field sparse: 512 CUDA frames, 36864 components passed",
                   "Volume mesh and field capacity: 4 and 34 contacts, exact fit, overflow and publication passed",
                   "Volume convex hulls: 2048 CUDA frames, 147456 components, rotated scales and 64 vertices passed",
                   "Volume hull instances: 512 CUDA frames, 36864 components, shared meshes and reinsertion passed",
                   "Volume boxes: 1536 CUDA frames, 110592 components, rotated faces and penetrating boxes passed",
                   "Volume capsules: 1536 CUDA frames, 110592 components, tilted axes and penetrating cores passed",
                   "Volume static filters: 512 CUDA frames, 36864 components, duplicate filters, reinsertion and release passed",
                   "Volume mixed contacts: 768 CUDA frames, 110592 components, two volumes, plane and sphere passed",
                   "Volume spheres: 1152 CUDA frames, 82944 components, face, edge and interior contacts passed",
                   "Volume planes: 1024 CUDA frames, 73728 components, rotated planes and four friction modes passed",
                   "Volume partners: 768 CUDA frames, 110592 components, PGS and TGS with unequal iterations passed",
                   "Volume isolation: scene filtering, third volume removal, reinsertion and filter lifetime passed",
                   "Volume response: 2410 CUDA contacts, remap, PGS, TGS and capacity retry passed",
                   "Volume tree: 12 CUDA frames, 43 packed nodes, 685 slots, CCD margins and retry passed",
                   "Volume stress limit: 73872 classified CUDA tensor entries and 41040 finite components passed",
                   "Volume stress: 16 CUDA frames, 114912 components and four device faults passed",
                   "Volume targets: 256 full and partial kinematic frames, unbind and rebind passed",
                   "Volume sleep: 768 frames, resting and drifting bodies, sleep and wake cycles passed",
                   "Volume public scenes: 768 frames, 925696 CUDA components, 6144 report values and scene lifetimes passed",
                   "Volume initialization: 24 public Vulkan actors, 29408 CUDA initial components passed",
                   "Volume streams: 24 device rollbacks, independent attachment lifetimes, 15360 rest words preserved",
                   "Volume cooked: 768 direct and voxel frames, 925696 CUDA scene components passed",
                   "Volume motion: 65537 bodies, two dispatch rows, late rejection and retry passed",
                   "Particle links standalone and impact: 512 propagation diagnostic frames matched",
                   "Particle links bystander: 256 propagation diagnostic frames matched",
                   "Particle public SDF: 3136 CUDA frames, 53312 components",
                   "Particle SDF: mixed BV32, static spill, dynamic, heightfield, diffuse and recovery passed",
                   "Particle public meshes: 960 CUDA frames, 640 heightfield frames, 320 reinsert frames",
                   "Particle meshes: BV32, six contacts, mixed packets, diffuse, overflow and retry passed",
                   "Particle cores: penetration, lower dimensions, mixed tags, diffuse and recovery passed",
                   "Particle public cores: 3360 CUDA frames",
                   "Hull integration: shared primary and diffuse packet, both overflows and retry passed",
                   "Particle hulls: shared topology, mixed shapes, CCD, diffuse, rejection and retry passed",
                   "Particle public hulls: 896 CUDA frames",
                   "Particle public primitives: 256 CUDA frames",
                   "Particle lifecycle: 64 CUDA frames, 64 reinsert continuity checks",
                   "Particle public scene: 112 CUDA frames", "Particle filters: 352 CUDA frames, 32 disable-before-add checks",
                   "Particle box: 64 frames", "Particle island: 64 frames", "Particle island rollback: 24 GPU faults",
                   "Particle island rotation: 48 frames", "Shared particle body:", "Constraint tile boundaries:", "Constraint stable grouping,", "Constraint wall:", "Particle rigid density:", "Particle primitives:", "Primitive integration:", "Diffuse prefix:", "Diffuse buffers:", "Diffuse rollback:", "Particle callbacks:", "Particle actors:", "Particle calibration:", "Resident twin systems:", "Particle SDK:", "Particle residency:",
                   "Particle transfers:", "Particle bounds:", "Particle broad phase:", "Particle scene materials:",
                   "Particle chain:", "Particle vorticity:") + tuple(
    f"{prefix} link={link} tgs={tgs} iter={iteration} " for prefix in ("Constraint", "CUDA grouped")
    for link in range(2) for tgs in range(2) for iteration in range(2))
REQUIRED_OUTPUT = {
    "anisotropy": ('Anisotropy cloud: 86832 components', 'Anisotropy full: 166752 components,', ' 0 outliers,'),
    "skinning": ('Skinning CUDA comparison: 0 vectors above 1e-5,', 'Deformable skinning: 1047 normals and 131338 embedded vertices passed'),
    "sdf_builder": ('SDF builder 483248 samples 0 failed checks',),
    "surface_kinematic": ("Kinematic surface ", "Heightfield cloth first "),
    "surface_kinematic_attachment": ('surface-kinematic-attachment values=118784 over=0 max=',),
    "isosurface": ('Isosurface stable device metadata after growth and input alias rejection', 'Dense clipped spheres 26/26 valid', 'Isosurface translated octahedra normal peak ', 'Isosurface high-z diagnostic Vulkan 54 vertices 104 triangles', 'Isosurface cloud: 74528 components', 'Isosurface full:', 'Isosurface topology errors '),
    "sparse_isosurface": ('SparseIsosurface stable device metadata after growth and input alias rejection', 'SparseIsosurface translated octahedra normal peak ', 'SparseIsosurface high-z diagnostic Vulkan 54 vertices 104 triangles', 'Sparse non-cubic subgrids 16 sphere vertices 50 triangles 96', 'SparseIsosurface full:', 'SparseIsosurface topology errors '),
    "surface_dynamic": ('Dynamic surface 0/113408 above 1e-5', 'Dynamic shape 106 0/14592', 'Dynamic shape 110 0/25856'),
    "surface_volume": ('SurfaceVolume full: 18560 components, 0 outliers,', 'Mode 15 complete 1856 components'),
    "surface_dynamic_attachment": ('surface-dynamic-attachment values=118784 over=0 max=',),
    "surface_volume_dynamic": ('SurfaceVolume full: 21120 components, 0 outliers,', 'Mode 15 complete 2112 components'),
    "surface_flags": ('surface-flags values=89088 over=0 max=',),
    "surface_volume_contacts": ('SurfaceVolumeContacts full: 25984 components,', 'Mode 3 complete 1856 components'),
    "surface_volume_filter": ('SurfaceVolumeFilter full: 37120 components,', 'Mode 3329 complete 1856 components'),
    "surface_particle": ('surface-particles values=30720 over=0 max=',),
    "surface_particle_dynamic": ('surface-particles values=38912 over=0 max=',),
    "surface_particle_many": ('surface-particles-many values=790656 over=', 'surface-particles disable control values=65888 max=', 'surface-particles rollback values=65888 max=', 'surface-particles kinematic rollback values=65888 max=', 'surface-particles report rollback values=65888 max=', 'surface-particles device rollback values=131776 max='),
    "volume_particle_capacity": ("Mode 10 overflow status=20 unchanged=1", "Mode 11 overflow status=20 unchanged=1",
                                 "VolumeParticle retry 3072 components and all phases matched fresh scenes exactly",
                                 "VolumeParticle capacity passed, 3072 finite components at exact capacity"),
    "volume_particle_multitet_capacity": ("Mode 74 overflow status=20 unchanged=1", "Mode 75 overflow status=20 unchanged=1",
                                 "VolumeParticle retry 3584 components and all phases matched fresh scenes exactly",
                                 "VolumeParticle capacity passed, 3584 finite components at exact capacity"),
    "volume_particle_ring_capacity": ("Mode 586 overflow status=20 unchanged=1", "Mode 587 overflow status=20 unchanged=1",
                                 "VolumeParticle retry 4096 components and all phases matched fresh scenes exactly",
                                 "VolumeParticle capacity passed, 4096 finite components at exact capacity"),
    "volume_particle": ('VolumeParticle full: 15360 components,', 'Mode 15 complete 1536 components'),
    "volume_particle_disable": ('VolumeParticleDisable full: 9216 components,', 'Mode 35 complete 1536 components'),
    "surface_rigid_filter": ('heightfield shape suppression values=1824 over=', 'surface-rigid-filter values=47424 over='),
    "volume_link_rebind": ("VolumeLink full: 20480 components,", "Mode 47 complete 1664 components"),
    "volume_link": ('VolumeLink full: 20480 components,', 'Mode 47 complete 1664 components'),
    "volume_link_contact": ('VolumeLinkContact full: 48640 components,', 'Mode 1167 complete 1664 components'),
    "surface_link": ('SurfaceLink full: 15104 components,', 'Mode 47 complete 1216 components'),
    "surface_link_contact": ('SurfaceLinkContact full: 45312 components,', 'Mode 6151 complete 1216 components'),
    "aggregate": ('Aggregate full: 3072 components,', 'Mode 7 complete 384 components'),
    "volume_particle_link": ('VolumeParticleLink full: 33280 components,', 'Mode 151 complete 2176 components'),
    "surface_particle_link": ('SurfaceParticleLink full: 44800 components,', 'Mode 6487 complete 1984 components'),
    "surface_link_multi": ('SurfaceLinkMulti full: 30592 components,', 'Mode 32899 complete 1472 components'),
    "surface_link_upload": ('SurfaceLinkMulti full: 30592 components,', 'Mode 32899 complete 1472 components'),
    "surface_link_rebind": ('SurfaceLink full: 15104 components,', 'Mode 47 complete 1216 components'),
    "volume_link_filter": ('VolumeLinkFilter full: 38656 components,', 'Mode 28951 complete 1920 components'),
    "volume_link_filter_rebind": ('VolumeLinkFilter full: 38656 components,', 'Mode 28951 complete 1920 components'),
    "surface_link_contact_rebind": ('SurfaceLinkContact full: 45312 components,', 'Mode 6151 complete 1216 components'),
    "volume_link_multi_hit": ('VolumeLinkMultiHit full: 13312 components,', 'Mode 4103 complete 1664 components'),
    "surface_link_multi_hit": ('SurfaceLinkMultiHit full: 9728 components,', 'Mode 2055 complete 1216 components'),
    "ccd_extended": ('CCDExtended full: 6912 components,', 'Mode 8201 complete 288 components'),
    "ccd": ('CCD full: 7488 components,', 'Mode 129 complete 288 components'),
    "ccd_resident": ('CCDResident full: 3840 components,', 'Mode 49481 complete 320 components', 'CCD stopped sweep lifetime passed'),
    "fem_filter_callback": ('FemFilterCallback full: 6880 components,', 'Mode 23 complete 196 components'),
    "fem_filter_updates": ('FemFilterCallback full: 4928 components,', 'Mode 107 complete 308 components'),
    "mesh_plane": ('MeshPlane full: 16320 components,', 'Mode 33 complete 816 components'),
    "mesh_plane_batch": ('MeshPlaneBatch full: 6528 components,', 'Mode 69 complete 816 components'),
    "mesh_plane_contacts": ('MeshPlaneContacts full: 6528 components,', 'Mode 69 complete 816 components'),
    "mesh_plane_average": ('MeshPlaneAverage full: 16320 components,', 'Mode 33 complete 816 components'),
    "mesh_field": ('Mesh heightfield full: 1536 components,', 'Mode 3 complete 384 components'),
    "particle_callback_guard": ("Split 0, retained 1, refused 1, accepted 0, calls 6, x 0.046875",
                                "Split 1, retained 1, refused 1, accepted 0, calls 6, x 0.046875",
                                "Callback errors running 24, unsupported 2, buffers 4, other 0",
                                "Particle callback registration passed"),
    "fem_post_solve": ('FEM post-solve PGS surface 2 volume 2, 224 bytes identical', 'FEM post-solve TGS surface 2 volume 2, 224 bytes identical', 'FEM post-solve callbacks passed'),
    "articulation_submit": ("Articulation submit initial, 8 jobs, 10112 output bytes identical",
                            "Articulation submit after edit, 8 jobs, 10112 output bytes identical",
                            "Rigid submit round 0, 8 snapshots, 10112 output bytes identical",
                            "Rigid submit round 1, 8 snapshots, 10112 output bytes identical",
                            "Contact and D6 submit round 0, 8 snapshots, 10112 output bytes identical",
                            "Contact and D6 submit round 1, 8 snapshots, 10112 output bytes identical",
                            "Articulation read round 0, 8 snapshots, 10112 output bytes identical",
                            "Articulation read round 1, 8 snapshots, 10112 output bytes identical",
                            "SDF read round 0, 8 snapshots, 10112 output bytes identical",
                            "SDF read round 1, 8 snapshots, 10112 output bytes identical",
                            "Articulation command round 0, 8 jobs in queue order",
                            "Articulation command round 1, 8 jobs in queue order",
                            "Articulation command round 2, 8 jobs in queue order",
                            "Articulation edit commands and independent propagation passed",
                            "Resident compute round 0 passed with ordered writes and atomic validation",
                            "Resident compute round 1 passed with ordered writes and atomic validation",
                            "Resident compute round 2 passed with ordered writes and atomic validation",
                            "Resident compute round 3 passed with ordered writes and atomic validation",
                            "Resident propagation round 0 passed with ordered writes and atomic validation",
                            "Resident propagation round 1 passed with ordered writes and atomic validation",
                            "Resident propagation round 2 passed with ordered writes and atomic validation",
                            "Resident propagation round 3 passed with ordered writes and atomic validation",
                            "Rigid command round 0, 8 jobs in queue order",
                            "Rigid command round 1, 8 jobs in queue order",
                            "Rigid command round 2, 8 jobs in queue order",
                            "Rigid pose round 0, 8 jobs in queue order",
                            "Rigid pose round 1, 8 jobs in queue order",
                            "Rigid pose round 2, 8 jobs in queue order",
                            "Rigid pose reuse: body ", "Rigid pose recycled node ",
                            "Resident Coriolis round 0 passed with validation and velocity publication",
                            "Resident Coriolis round 1 passed with validation and velocity publication",
                            "Resident Coriolis round 2 passed with validation and velocity publication",
                            "Articulation submit passed"),
    "convex_core_plane": ('Convex core vs plane full: 16384 components,', 'Mode 31 complete 512 components'),
    "convex_core_contact": ('Convex core contacts full: 24576 components,', 'Mode 47 complete 512 components'),
    "convex_core_hull": ('Convex core hull contacts full: 12288 components,', 'Mode 23 complete 512 components'),
    "convex_core_driven": ('Convex core driven full: 24576 components,', 'Mode 47 complete 512 components'),
    "convex_core_batch": ('Convex core batch full: 133120 components,', 'Mode 1 complete 66560 components'),
    "convex_core_mesh": ('Convex core vs mesh full: 75264 components,', 'Mode 27 complete 3136 components'),
    "convex_core_mesh_contacts": ('Convex core vs mesh full: 75264 components,', 'Mode 27 complete 3136 components'),
    "convex_core_mesh_mixed": ('Convex core vs mesh full: 12928 components,', 'Mode 24 complete 3232 components'),
    "surface_core": ('Surface convex core full: 46080 components,', 'Mode 47 complete 960 components'),
    "surface_core_grid": ('Surface convex core grid full: 248832 components,', 'Mode 47 complete 5184 components'),
    "volume_core": ('Volume core full: 15360 components,', 'Mode 23 complete 704 components'),
    "volume_core_deep": ('Volume core deep full: 15360 components,', 'Mode 23 complete 704 components'),
    "volume_core_filter": ('Volume core filter full: 15360 components,', 'Mode 23 complete 704 components'),
    "surface_core_filter": ('Surface convex core filter full: 46080 components,', 'Mode 47 complete 960 components'),
    "convex_core_heightfield": ('Convex core vs heightfield full: 75264 components,', 'Mode 27 complete 3136 components'),
    "convex_core_heightfield_mixed": ('Convex core vs heightfield full: 12928 components,', 'Mode 24 complete 3232 components'),
    "fem_pair_flags": ('FEM pair flags full: 20160 components,', 'Mode 95 complete 168 components'),
    "fem_coupled_flags": ('FEM coupled flags full: 31392 components,', 'Mode 119 complete 144 components'),
    "fem_trigger": ('FEM trigger full: 8928 components,', 'Mode 23 complete 288 components'),
    "rigid_pair_flags": ('Rigid pair flags full: 2880 components,', 'Mode 23 complete 120 components'),
    "convex_core_heightfield_relief": ('Convex core vs heightfield full: 75264 components,', 'Mode 27 complete 3136 components'),
    "direct_kinematic": ('Direct kinematic full: 14400 components,', 'Mode 83 complete 720 components'),
    "direct_kinematic_rebind_case": ('Direct kinematic full: 5760 components,', 'Mode 11 complete 720 components'),
    "direct_kinematic_target": ('Direct kinematic full: 2880 components,', 'Mode 7 complete 720 components'),
    "particle_terrain": ('Particle terrain full: 74304 components,', 'Mode 0 complete 24768 components,', 'Mode 1 complete 24768 components,', 'Mode 2 complete 24768 components,'),
    "particle_mixed_field": ('Particle mixed field full: 24768 components,', 'Mode 3 complete 24768 components,'),
    "particle_mixed_quad": ('Particle mixed quad full: 24768 components,', 'Mode 4 complete 24768 components,'),
    "particle_terrain_rebind": ('Particle terrain reinsert full: 74304 components,', 'Mode 0 complete 24768 components,', 'Mode 1 complete 24768 components,', 'Mode 2 complete 24768 components,'),
    "sparse_capacity": ('Mesh 0 vertices 384 triangles 512', 'Mesh 1 vertices 6 triangles 8', 'Mesh 2 vertices 378 triangles 504', 'Mesh 3 vertices 384 triangles 512', 'Sparse capacity cloud: 9216 components', 'Sparse capacity full: 48864 components,', 'SparseIsosurface topology errors '),
    "direct_kinematic_loads": ('Mode 132 complete 1152 components,', 'Mode 3215 complete 1152 components,', 'Direct kinematic full: 69120 components,'),
    "articulation_properties": ('Articulation properties full: 3840 components,', 'Mode 0 complete 460 components,', 'Mode 15 complete 180 components,'),
    "particle_terrain_motion": ('Particle terrain motion full: 164864 components,', 'Mode 0 complete 2240 components,', 'Mode 135 complete 6336 components,'),
    "link_contact_access": ('Mode 0 complete 64 components,', 'Mode 27 complete 64 components,', 'Link contact access full: 1536 components,'),
    "link_contact_host": ('Mode 8 complete 64 components,', 'Mode 27 complete 64 components,', 'Link contact access full: 768 components,'),
    "particle_terrain_stress": ('Particle terrain load full: 1382016 components,', 'Mode 8134 complete 262336 components,'),
    "surface_particle_routing": ('surface-particle-routing values=263552 over=0 max=',),
    "particle_mixed_overflow": ('Particle mixed overflow full: 24768 components,', 'Mode 5 complete 24768 components,'),
    "direct_mass_frame": ('Direct kinematic full: 27648 components,', 'Mode 28815 complete 1152 components,'),
    "particle_joint_feedback": ('Joint particle response full: 21504 components,', 'Mode 20616 complete 896 components,'),
    "particle_joint_child": ('Joint particle response full: 8192 components,', 'Mode 18824 complete 896 components,'),
    "particle_phases": ('Particle phases full: 38880 components,', 'Mode 2359299 complete 864 components'),
    "particle_phase_switch": ('Particle phases full: 6912 components,', 'Mode 262149 complete 864 components'),
    "contact_mask": ('Contact mask full: 192 components,', 'Mode 11 complete 16 components'),
    "particle_callback_chain": ('Particle callback chain full: 29400 components,', 'Mode 105 complete 2100 components'),
    "particle_callback_retry": ('Particle callback chain full: 29400 components,', 'Mode 105 complete 2100 components'),
    "particle_callback_change": ('Particle callback chain full: 21000 components,', 'Mode 113 complete 2100 components'),
    "scene_lifecycle": ('Scene lifecycle full: 2720 components,', 'Mode 17 complete 80 components'),
    "volume_sdf_mirror": ('Mirror SDF full: 44320 components,', 'Mirror geometry 320 checks, 0 failures'),
    "articulation_mass_frames": ('Articulation mass frames full: 32000 components,', 'Mode 63 complete 360 components'),
    "articulation_joint_frames": ('Articulation joint frames full: 16000 components,', 'Mode 47 complete 360 components'),
    "particle_callback_failure": ('Particle callback chain full: 29400 components,', 'Mode 105 complete 2100 components', 'Vulkan scene failed at particle solve (status 4)', 'Scene state is corrupted.'),
    "articulation_joint_limits": ('Articulation joint limits full: 16960 components,', 'Mode 31 complete 380 components'),
    "articulation_gravity": ('Articulation gravity full: 4000 components,', 'Mode 7 complete 360 components'),
    "articulation_state": ('Articulation state full: 14240 components,', 'Mode 19 complete 820 components'),
    "particle_callback_grid": ('Particle callback chain full: 29400 components,', 'Mode 105 complete 2100 components'),
    "surface_particle_link_grid": ('SurfaceParticleLink full: 13824 components,', 'Mode 339 complete 1984 components'),
    "surface_particle_routing_grid": ('surface-particle-routing values=263552 over=',),
    "articulation_matrices": ('Articulation matrices and drives full: 18816 components,', 'Mode 31 complete 588 components'),
    "particle_callback_fem_retry": ('Particle callback chain full: 29400 components,', 'Mode 105 complete 2100 components'),
    "particle_joint_modify": ('Joint particle response full: 9216 components,', 'Mode 327817 complete 768 components'),
    "fem_batch_attachments": ('Batch stock ', '/2010 above 1e-5 max ', 'FEM batch controls 0/18760 above 1e-5'),
    "particle_diffuse_contacts": ('Diffuse contacts full: 864 components,', 'Mode 131 complete 48 components'),
    "articulation_residence": ('Articulation residence full: 4736 components,', 'Mode 7 complete 608 components'),
    "particle_diffuse_prior": ('Diffuse contacts full: 1056 components,', 'Mode 141 complete 48 components'),
    "particle_diffuse_terrain": ('Diffuse contacts full: 480 components,', 'Mode 155 complete 48 components'),
    "articulation_residence_contact": ('Articulation residence full: 4608 components,', 'Mode 7 complete 576 components'),
    "articulation_drive_motion": ('Articulation drives full: 9408 components,', 'Mode 47 complete 588 components'),
    "fem_sleep": ('FEM sleep and bounds 0/49024 above 1e-5 max ',),
    "articulation_tendon_array": ('Tendon motion full: 320 components,', 'Mode 19 complete 16 components'),
    "articulation_residence_device": ('Articulation residence full: 4736 components,', 'Mode 7 complete 608 components'),
    "articulation_residence_contact_device": ('Articulation residence full: 4608 components,', 'Mode 7 complete 576 components'),
    "direct_kinematic_device": ('Direct kinematic full: 14400 components,', 'Mode 83 complete 720 components', 'Direct ownership: warm-up, disabled sleep, SDK edits, CUDA transfer and acceleration warning passed'),
    "direct_kinematic_loads_device": ('Mode 132 complete 1152 components,', 'Mode 3215 complete 1152 components,', 'Direct kinematic full: 69120 components,'),
    "direct_mass_frame_device": ('Direct kinematic full: 27648 components,', 'Mode 28815 complete 1152 components,'),
    "direct_kinematic_rebind_case_device": ('Direct kinematic full: 5760 components,', 'Mode 11 complete 720 components'),
    "direct_kinematic_target_device": ('Direct kinematic full: 2880 components,', 'Mode 7 complete 720 components'),
    "articulation_matrices_device": ('Articulation matrices and drives full: 18816 components,', 'Mode 31 complete 588 components'),
    "articulation_drive_motion_device": ('Articulation drives full: 9408 components,', 'Mode 47 complete 588 components'),
    "articulation_state_device": ('Articulation state full: 14240 components,', 'Mode 19 complete 820 components'),
    "fem_anchor_sleep": ('FEM sleep and bounds 0/24576 above 1e-5 max ',),
    "surface_particle_sleep": ('surface-particles values=7680 over=0 max=',),
    "particle_diffuse_order": ('Diffuse contacts full: 2880 components,', 'Mode 182 complete 144 components'),
    "articulation_matrices_queued": ('Articulation matrices and drives full: 18816 components,', 'Mode 31 complete 588 components'),
    "articulation_state_queued": ('Articulation state full: 14240 components,', 'Mode 19 complete 820 components'),
    "articulation_properties_queued": ('Articulation properties full: 3840 components,', 'Mode 15 complete 180 components'),
    "fem_detached_sleep": ('FEM sleep and bounds 0/15872 above 1e-5 max ',),
    "particle_boundary": ('Particle boundary density full: 10240 components,', 'Mode 127 complete 320 components'),
    "fem_late_sleep": ('FEM sleep and bounds 0/9472 above 1e-5 max ',),
    "articulation_residence_queued": ('Articulation residence full: 4736 components,', 'Mode 7 complete 608 components'),
    "articulation_residence_contact_queued": ('Articulation residence full: 4608 components,', 'Mode 7 complete 576 components'),
    "articulation_mass_frames_queued": ('Articulation mass frames full: 32000 components,', 'Mode 63 complete 360 components'),
    "direct_kinematic_queued": ('Direct kinematic full: 14400 components,', 'Mode 83 complete 720 components', 'Direct ownership: warm-up, disabled sleep, SDK edits, CUDA transfer and acceleration warning passed'),
    "direct_kinematic_loads_queued": ('Mode 132 complete 1152 components,', 'Mode 3215 complete 1152 components,', 'Direct kinematic full: 69120 components,'),
    "direct_mass_frame_queued": ('Direct kinematic full: 27648 components,', 'Mode 28815 complete 1152 components,'),
    "direct_kinematic_rebind_case_queued": ('Direct kinematic full: 5760 components,', 'Mode 11 complete 720 components'),
    "direct_kinematic_target_queued": ('Direct kinematic full: 2880 components,', 'Mode 7 complete 720 components'),
    "volume_particle_multitet": ('Mode 335 complete 1792 components', 'VolumeParticleMultiTet full: 43008 components,'),
    "direct_shape": ('Mode 27 complete 16 components', 'Direct shape full: 448 components,', 'Direct shape preloaded controls matched all 20 edit and motion cases'),
    "direct_shape_queued": ('Mode 27 complete 16 components', 'Direct shape full: 448 components,', 'Direct shape preloaded controls matched all 20 edit and motion cases'),
    "volume_particle_ring": ('Mode 591 complete 2048 components', 'VolumeParticleRing full: 57344 components,'),
    "fem_transition_sleep": ('FEM sleep and bounds 0/36656 above 1e-5 max ',),
    "fem_transition_self": ('FEM sleep and bounds 0/25280 above 1e-5 max ',),
    "direct_ccd": ('Mode 75 complete 24 components', 'Direct speculative CCD full: 720 components,', 'Speculative CCD matched all 26 ordinary GPU controls'),
    "direct_ccd_queued": ('Mode 75 complete 24 components', 'Direct speculative CCD full: 720 components,', 'Speculative CCD matched all 26 ordinary GPU controls'),
    "direct_ccd_lifetime": ('Mode 667 complete 12 components', 'Speculative lifetime full: 864 components,', 'Speculative CCD matched all 32 lifecycle controls'),
    "direct_ccd_lifetime_queued": ('Mode 667 complete 12 components', 'Speculative lifetime full: 864 components,', 'Speculative CCD matched all 32 lifecycle controls'),
    "particle_buffer_callback": ('Mode 3 complete 512 components', 'Particle buffer callbacks full: 2048 components,'),
    "particle_buffer_callback_reject": ('Mode 3 complete 512 components', 'Particle buffer callbacks full: 2048 components,', 'Mode 0 rejected callback 2, committed offsets retained', 'Mode 1 rejected callback 1, committed offsets retained', 'Mode 2 rejected callback 2, committed offsets retained', 'Mode 3 rejected callback 1, committed offsets retained'),
    "particle_buffer_peer": ('Mode 3 complete 704 components', 'Particle peer callbacks full: 2816 components,'),
    "particle_buffer_peer_reject": ('Mode 3 complete 704 components', 'Particle peer callbacks full: 2816 components,', 'Mode 0 rejected callback 2, committed offsets retained', 'Mode 1 rejected callback 1, committed offsets retained', 'Mode 2 rejected callback 2, committed offsets retained', 'Mode 3 rejected callback 1, committed offsets retained'),
    "fem_filter_lifetime": ('FEM sleep and bounds 0/66560 above 1e-5 max ',),
    "broad_phase_selection": ('Broad phase selection full: 15360 components,', 'Mode 19 complete 768 components'),
    "fem_driver_sleep": ('/32256 above 1e-5 max ',),
    "fem_driver_shape": ('/32256 above 1e-5 max ',),
    "fem_driver_stretch": ('/16128 above 1e-5 max ',),
    "fem_driver_every": ('/16128 above 1e-5 max ',),
    "articulation_events": ('Articulation events full: 9216 components,', 'Mode 7 complete 1152 components'),
    "particle_broad_phase": ('Particle broad phase full: 1440 components,', 'Mode 9 complete 144 components'),
    "volume_sdk_broad_phase": ('Volume SDK broad phase full: 19200 components,', 'Mode 9 complete 1920 components', 'Bounds outside frames raw '),
    "smoothing": ("Smoothing fine grid diagnostic Vulkan", "Smoothing cloud: 28944 components", "Smoothing full: 55584 components,", " 0 outliers,"),
    "array_converter": ("Array converter: 6 packed streams, guards and bit patterns passed",),
    "particle_client": ("Renderer device: shared particle buffers and queue lifetime passed", "Diffuse full advection TGS:", "Installed PhysX Vulkan particle client passed"),
    "bp": ("Contact scan:", "Public PBD materials: 257 entries", "Public FEM materials: 257 volumes, 257 surfaces",
           "Public FEM shapes: cooked volume and surface, 17 replacements", "Vulkan particle buffers:",
           "Public Vulkan volume scene: 8 TGS steps, material replacement and velocity upload passed",
           "Public volume filter lifetime: strided groups, wildcard, live edits and actor release passed",
           "Public Vulkan surface scene: 8 TGS steps, material replacement and velocity upload passed",
           "Public Vulkan surface: 8 dirty masks, three device views, exclusive shape and material lifetime passed",
           "Public Vulkan volume: 16 dirty masks, four device views, child mesh and shape lifetime passed",
           "Particle memory release events: 2"),
    "particles": PARTICLE_CHECKS,
    "resources": ("Vulkan pipeline reuse: concurrent publication, private descriptors, byte identity and 5 dispatches",
                  "Vulkan shared device: 7 rejections, 129 concurrent queue submissions,", "Vulkan resource recovery: 34 injected failures, 31 verified GPU dispatches, 6 volume round trips",),
    "compare": ("SDF reflection:",),
    "tgs": ("Articulation publication:", "Device motion: 5 frames, shared rows, migration and node recycling passed",
            "Resident scene: 10 frames, 257 bodies, unchanged 0 rows, edit 1 row, recycled 14 rows, migration and sparse reports passed"),
}


def volume_results(text):
    results = {}
    for kind, total in (("mesh", 110592), ("field", 110592), ("sdfpair", 36864), ("driverfilter", 147456), ("anchor", 147456),
                        ("tetpair", 589824), ("tetrepeat", 589824),
                        ("self", 81920), ("grid", 229376), ("gridrepeat", 229376),
                        ("layers", 1581056), ("layersrepeat", 1581056),
                        ("stitch", 360448), ("patch", 2523136),
                        ("worldpin", 90112), ("staticpin", 90112), ("offsetpin", 90112),
                        ("floor", 90112), ("corner", 90112), ("cornerrepeat", 90112),
                        ("ball", 90112), ("net", 630784), ("netrepeat", 630784), ("far", 630784), ("capsule", 90112),
                        ("maskplane", 90112), ("maskball", 90112), ("maskcapsule", 90112), ("masknet", 630784),
                        ("maskduo", 180224), ("maskself", 81920),
                        ("box", 90112), ("tilt", 90112), ("boxnet", 630784), ("maskbox", 90112), ("maskboxnet", 630784), ("boxnetrepeat", 630784), ("maskboxnetrepeat", 630784),
                        ("hull", 90112), ("prism", 90112), ("cap", 90112), ("hullnet", 630784), ("maskprism", 90112), ("maskhullnet", 630784), ("hullnetrepeat", 630784), ("maskhullnetrepeat", 630784), ("caprepeat", 90112),
                        ("ground", 90112), ("groundmirror", 90112), ("tiles", 90112), ("tilesnet", 630784), ("height", 90112), ("heightnet", 630784), ("masktiles", 90112), ("maskheight", 90112), ("masktilesnet", 630784), ("maskheightnet", 630784), ("tilesnetrepeat", 630784), ("heightnetrepeat", 630784), ("fieldsurface", 90112), ("fieldnet", 630784), ("maskfieldsurface", 90112), ("maskfieldnet", 630784), ("fieldnetrepeat", 630784), ("maskfieldnetrepeat", 630784)):
        family = "Surface" if kind in ("self", "grid", "gridrepeat", "layers", "layersrepeat", "stitch", "patch",
                                       "worldpin", "staticpin", "offsetpin", "floor", "corner", "cornerrepeat",
                                       "ball", "net", "netrepeat", "far", "capsule",
                                       "maskplane", "maskball", "maskcapsule", "masknet", "maskduo", "maskself",
                                       "box", "tilt", "boxnet", "maskbox", "maskboxnet", "boxnetrepeat", "maskboxnetrepeat",
                                       "hull", "prism", "cap", "hullnet", "maskprism", "maskhullnet", "hullnetrepeat", "maskhullnetrepeat", "caprepeat",
                                       "ground", "groundmirror", "tiles", "tilesnet", "height", "heightnet", "masktiles", "maskheight", "masktilesnet", "maskheightnet", "tilesnetrepeat", "heightnetrepeat", "fieldsurface", "fieldnet", "maskfieldsurface", "maskfieldnet", "fieldnetrepeat", "maskfieldnetrepeat") else "Volume"
        rows = re.findall(rf"^{family} {kind} full: (\d+)/{total} above 1e-5, max ([\d.eE+-]+), parity (passed|FAILED)\r?$", text, re.M)
        if len(rows) != 1:
            continue
        count, maximum, outcome = rows[0]
        try:
            peak = float(maximum)
        except ValueError:
            continue
        if not 0 <= peak <= 3.403e38 or int(count) > total or ((int(count) == 0) != (outcome == "passed")):
            continue
        results[kind] = {"components": total, "above_1e_5": int(count), "max_abs": peak, "passed": not int(count)}
    return results


def isosurface_result(label, text):
    sparse = label == "sparse_isosurface"
    name = "SparseIsosurface" if sparse else "Isosurface"
    mesh = re.findall(r"^Mesh (\d+) (?:vertices |count mismatch )", text, re.M)
    if sorted(map(int, mesh)) != list(range(15 if sparse else 14)):
        return {}
    data = re.findall(rf"^{name} full: (\d+) components, \d+ changed, (\d+) outliers, peak ([0-9.eE+-]+), \d+ bit differences", text, re.M)
    errors = re.findall(rf"^{name} topology errors (\d+)\r?$", text, re.M)
    if len(data) != 1 or len(errors) != 1:
        return {}
    samples, outliers, peak = data[0]
    try:
        peak = float(peak)
    except ValueError:
        return {}
    if not 0 <= peak < float("inf") or int(outliers) > int(samples):
        return {}
    return dict(components=int(samples), outliers=int(outliers), max_abs=peak, topology_errors=int(errors[0]),
                passed=int(errors[0]) == 0 and int(outliers) == 0 and int(samples) == (124528 if sparse else 114176))


def kinematic_results(text):
    rows = {}
    for label, count, peak in re.findall(
            r"^(Kinematic shape [0-9]+|Heightfield cloth first) (\d+)/14592 above 1e-5 max ([.eE+0-9-]+)\r?$", text, re.M):
        if label in rows or not 0 <= int(count) <= 14592:
            return {}
        try:
            value = float(peak)
        except ValueError:
            return {}
        if not 0 <= value < float("inf") or (value > 1.e-5) != bool(int(count)):
            return {}
        rows[label] = dict(above_1e_5=int(count), max_abs=value, passed=int(count) == 0)
    if set(rows) != {"Heightfield cloth first", *(f"Kinematic shape {k}" for k in (3, 6, 10, 15, 22, 31, 34, 42))}:
        return {}
    total = sum(row["above_1e_5"] for row in rows.values())
    if re.findall(r"^Kinematic surface (\d+)/131328 above 1e-5\r?$", text, re.M) != [str(total)]:
        return {}
    return rows


def stock_results(label, text):
    """Independent controls never replace a failed stock comparison."""
    counts = {}

    def capture(pattern, keys, expected=1):
        rows = re.findall(pattern, text, re.M)
        if len(rows) != expected:
            raise ValueError(f"{label}: expected {expected} records for {keys}, got {len(rows)}")
        for row in rows:
            for key, value in zip(keys, (row,) if isinstance(row, str) else row):
                counts[key] = counts.get(key, 0) + int(value)

    if label == "compare":
        if text.count("All 28733 Direct GPU rows checked") != 2 or text.count("Checking device-owned Direct scene") != 1:
            raise ValueError("Both native and device-owned Direct comparisons are required")
        capture(r"^120 frames match, \d+ events, (\d+) repeated CUDA records, (\d+) repeated Vulkan records",
                ("repeated_cuda_records", "repeated_vulkan_records"))
        capture(r"^2630 threshold samples, (\d+) CUDA flag anomalies,", ("threshold_flags",), 2)
        capture(r"^SDF callback in motion: (\d+)/271 ordered points above 2e-6,", ("sdf_callback_points",))
        for name, frames, prefix in (("regular GPU", 22, "regular"), ("after CUDA zero normal", 14, "zero_normal"),
                                     ("modified", 36, "modified")):
            capture(rf"^SDF scene {name}: {frames} frames, (\d+) manifold count differences, (\d+) frames above 2e-6,",
                    (prefix + "_manifolds", prefix + "_frames"))
        capture(r"^SDF reflection: 32 pairs, (\d+) CUDA misses,", ("sdf_reflections",))
    elif label == "particles":
        for name, frames, prefix in (("standalone and impact", 512, "link"), ("bystander", 256, "bystander")):
            capture(rf"^Particle links {name}: {frames} propagation diagnostic frames matched, max [^,]+, "
                    r"stock CUDA differs in (\d+) frames \((\d+) components\)", (prefix + "_frames", prefix + "_components"))
        capture(r"^Particle disable before insertion: (\d+)/128 above 1e-5 vs stock,", ("disable_before_add",))
    elif label == "tgs":
        capture(r"^Coupled raw SDK: (\d+)/1100488 differences, max [^,]+, (\d+) broken changes, \d+ pre-gap equal",
                ("coupled_unequal", "coupled_broken"))
    else:
        raise ValueError(f"No stock comparison for {label}")
    return counts


def missing_output(label, text):
    missing = [marker for marker in REQUIRED_OUTPUT[label] if marker not in text]
    if label in ("particles", "compare", "tgs"):
        try:
            stock_results(label, text)
        except ValueError as exc:
            missing.append(str(exc))
    if label in ("isosurface", "sparse_isosurface") and not isosurface_result(label, text):
        missing.append("all mesh frames, component and topology comparisons")
    if label == "surface_kinematic" and not kinematic_results(text):
        missing.append("complete kinematic surface comparisons including both heightfield orders")
    if label == "particles" and len(volume_results(text)) != 65:
        missing.append("complete FEM terrain, SDF, hull and box contacts, self, pair and static surface element filters, spheres, capsules, planes, pins, attachments, self collision, both captures of both surface grids, mesh, heightfield, SDF, anchor, both tetrahedron runs and element filter trajectory comparisons")
    if not text.endswith("\n"):
        missing.append("final newline")
    return missing


BASE = "4f5f47733d72bc0966af6b1e469eb76acbae7d69"
FILES = ({f"bin/{name}" for name in PROGRAMS} | {f"ref/{name}" for name in REFERENCES} |
         {"Validate.py", "CompareTraces.py", "LICENSE.md", "LICENSE-repo.md", "README.md"})


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def callback_difference(a, b, word):
    # Walk only the trusted reference. Candidate headers and counts may be corrupt.
    fields = (("position", 4), ("velocity", 4), ("phase", 1), ("sorted_position", 4),
              ("sorted_velocity", 4), ("sorted_phase", 1), ("unsorted_to_sorted", 1),
              ("sorted_to_unsorted", 1), ("neighbor_count", 1))
    result = {"cuda": hex(a[word]), "vulkan": hex(b[word]), "callback_word": word}
    start = 0
    for solver in ("PGS", "TGS"):
        for _ in range(14):
            frame, stage, live = a[start:start+3]
            result.update(solver=solver, frame=frame, stage=("begin", "advance", "post_solve")[stage])
            if word < start + 6:
                return dict(result, field=("frame", "stage", "live", "capacity",
                                           "max_neighbors", "buffers")[word-start])
            start += 6
            if not live or (frame == 1 and stage == 0):
                continue
            for field, width in fields:
                if word < start + live * width:
                    particle, component = divmod(word-start, width)
                    return dict(result, field=field, particle=particle, component=component)
                start += live * width
            for particle, neighbors in enumerate(a[start-live:start]):
                if word < start + neighbors:
                    return dict(result, field="neighbor", particle=particle, neighbor=word-start)
                start += neighbors
    raise ValueError("Unexpected callback trace layout")


def diffuse_difference(a, b, word):
    # Only the reference count defines the record boundaries. Sorted slots
    # are positions in the canonical record sequence, not persistent IDs.
    result = {"cuda": hex(a[word]), "vulkan": hex(b[word]), "diffuse_word": word}
    start = 0
    fields = ("x", "y", "z", "lifetime", "vx", "vy", "vz", "vw")
    for mode in ("spray", "local_advection", "full_advection"):
        for solver in ("PGS", "TGS"):
            for frame in range(1, 15):
                result.update(scene=mode, solver=solver, frame=frame)
                live = a[start]
                if word == start:
                    return dict(result, field="live")
                start += 1
                if word < start + live * 8:
                    index, field = divmod(word - start, 8)
                    return dict(result, sorted_slot=index, field=fields[field])
                start += live * 8
                if word < start + 256:
                    bank, local = divmod(word - start, 128)
                    index, axis = divmod(local, 4)
                    return dict(result, particle=index, field=("position_inv_mass", "velocity")[bank], component=axis)
                start += 256
    raise ValueError("Unexpected diffuse trace layout")


def particle_difference(reference, candidate):
    """The client writes four 8-frame solid cases then four 32-frame fluid cases."""
    count = 1024
    frame_bytes = count * 9 * 4
    scenes = 160 * frame_bytes
    diffuse = scenes + 277800 * 4
    expected = diffuse + 314960
    for path in (reference, candidate):
        if not path.is_file() or path.stat().st_size != expected:
            return {"invalid_size": str(path), "expected_bytes": expected}
    a, b = reference.read_bytes(), candidate.read_bytes()
    if a == b:
        return None
    offset = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y) & ~3
    if offset >= diffuse:
        return diffuse_difference(memoryview(a)[diffuse:].cast("I"), memoryview(b)[diffuse:].cast("I"),
                                  (offset - diffuse) // 4)
    if offset >= scenes:
        return callback_difference(memoryview(a)[scenes:].cast("I"), memoryview(b)[scenes:].cast("I"),
                                   (offset - scenes) // 4)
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
    if data["base"] != BASE or data["format"] != 209 or set(data["sha256"]) != FILES:
        raise SystemExit("Unexpected SDK revision or incomplete manifest")
    if data["sha256"]["ref/volume-anchor-v1.ref"] != data["sha256"]["ref/volume-anchor-retain-v1.ref"]:
        raise SystemExit("Recheck CUDA world tetrahedron release behavior")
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
                     "bp.trace", "--scenes", "../ref/scene.trace", "scene.trace", "--resident", "scene.trace.direct"]),
        ("resources", [ROOT / "bin/resources.exe", *device]),
        ("anisotropy", [ROOT / "bin/anisotropy.exe", "../ref/anisotropy-v1.ref", *device]),
        ("skinning", [ROOT / "bin/skinning.exe", "../ref/deformable-skinning-v1.ref", *device]),
        ("sdf_builder", [ROOT / "bin/sdf_builder.exe", "../ref/sdf-builder-v1.ref", *device]),
        ("surface_kinematic", [ROOT / "bin/surface_kinematic.exe", "../ref/surface-kinematic-v1.ref", *device]),
        ("surface_kinematic_attachment", [ROOT / "bin/surface_kinematic_attachment.exe", "../ref/surface-kinematic-attachment-v1.ref", *device]),
        ("isosurface", [ROOT / "bin/isosurface.exe", "../ref/isosurface-v1.ref", *device]),
        ("sparse_isosurface", [ROOT / "bin/sparse_isosurface.exe", "../ref/sparse-isosurface-v2.ref", *device]),
        ("surface_dynamic", [ROOT / "bin/surface_dynamic.exe", "../ref/surface-dynamic-v1.ref", *device]),
        ("surface_volume", [ROOT / "bin/surface_volume.exe", "../ref/surface-volume-v2.ref", *device]),
        ("surface_dynamic_attachment", [ROOT / "bin/surface_dynamic_attachment.exe", "../ref/surface-dynamic-attachment-v1.ref", *device]),
        ("surface_volume_dynamic", [ROOT / "bin/surface_volume_dynamic.exe", "../ref/surface-volume-dynamic-v1.ref", *device]),
        ("surface_flags", [ROOT / "bin/surface_flags.exe", "../ref/surface-flags-v1.ref", *device]),
        ("surface_volume_contacts", [ROOT / "bin/surface_volume_contacts.exe", "../ref/surface-volume-contacts-v1.ref", *device]),
        ("surface_volume_filter", [ROOT / "bin/surface_volume_filter.exe", "../ref/surface-volume-filter-v1.ref", *device]),
        ("surface_particle", [ROOT / "bin/surface_particle.exe", "../ref/surface-particle-v1.ref", *device]),
        ("surface_particle_dynamic", [ROOT / "bin/surface_particle_dynamic.exe", "../ref/surface-particle-dynamic-v1.ref", *device]),
        ("surface_particle_many", [ROOT / "bin/surface_particle_many.exe", "../ref/surface-particle-many-v1.ref", *device]),
        ("volume_particle_capacity", [ROOT / "bin/volume_particle.exe", "--capacity", *device]),
        ("volume_particle_multitet_capacity", [ROOT / "bin/volume_particle_multitet.exe", "--capacity", *device]),
        ("volume_particle_ring_capacity", [ROOT / "bin/volume_particle_ring.exe", "--capacity", *device]),
        ("volume_particle", [ROOT / "bin/volume_particle.exe", "../ref/volume-particle-v1.ref", *device]),
        ("volume_particle_disable", [ROOT / "bin/volume_particle_disable.exe", "../ref/volume-particle-disable-v1.ref", *device]),
        ("surface_rigid_filter", [ROOT / "bin/surface_rigid_filter.exe", "../ref/surface-rigid-filter-v1.ref", *device]),
        ("volume_link_rebind", [ROOT / "bin/volume_link_rebind.exe", "../ref/volume-link-v1.ref", *device]),
        ("volume_link", [ROOT / "bin/volume_link.exe", "../ref/volume-link-v1.ref", *device]),
        ("volume_link_contact", [ROOT / "bin/volume_link_contact.exe", "../ref/volume-link-contact-v1.ref", *device]),
        ("surface_link", [ROOT / "bin/surface_link.exe", "../ref/surface-link-v1.ref", *device]),
        ("surface_link_contact", [ROOT / "bin/surface_link_contact.exe", "../ref/surface-link-contact-v1.ref", *device]),
        ("aggregate", [ROOT / "bin/aggregate.exe", "../ref/aggregate-v1.ref", *device]),
        ("volume_particle_link", [ROOT / "bin/volume_particle_link.exe", "../ref/volume-particle-link-v1.ref", *device]),
        ("surface_particle_link", [ROOT / "bin/surface_particle_link.exe", "../ref/surface-particle-link-v1.ref", *device]),
        ("surface_link_multi", [ROOT / "bin/surface_link_multi.exe", "../ref/surface-link-multi-v1.ref", *device]),
        ("surface_link_upload", [ROOT / "bin/surface_link_upload.exe", "../ref/surface-link-upload-v1.ref", *device]),
        ("surface_link_rebind", [ROOT / "bin/surface_link_rebind.exe", "../ref/surface-link-v1.ref", *device]),
        ("volume_link_filter", [ROOT / "bin/volume_link_filter.exe", "../ref/volume-link-filter-v1.ref", *device]),
        ("volume_link_filter_rebind", [ROOT / "bin/volume_link_filter_rebind.exe", "../ref/volume-link-filter-v1.ref", *device]),
        ("surface_link_contact_rebind", [ROOT / "bin/surface_link_contact_rebind.exe", "../ref/surface-link-contact-v1.ref", *device]),
        ("volume_link_multi_hit", [ROOT / "bin/volume_link_multi_hit.exe", "../ref/volume-link-multi-hit-v1.ref", *device]),
        ("surface_link_multi_hit", [ROOT / "bin/surface_link_multi_hit.exe", "../ref/surface-link-multi-hit-v1.ref", *device]),
        ("ccd_extended", [ROOT / "bin/ccd_extended.exe", "../ref/ccd-extended-v1.ref", *device]),
        ("ccd", [ROOT / "bin/ccd.exe", "../ref/ccd-v1.ref", *device]),
        ("ccd_resident", [ROOT / "bin/ccd_resident.exe", "../ref/ccd-resident-v1.ref", *device]),
        ("fem_filter_callback", [ROOT / "bin/fem_filter_callback.exe", "../ref/fem-filter-callback-v1.ref", *device]),
        ("fem_filter_updates", [ROOT / "bin/fem_filter_updates.exe", "../ref/fem-filter-updates-v1.ref", *device]),
        ("mesh_plane", [ROOT / "bin/mesh_plane.exe", "../ref/mesh-plane-v1.ref", *device]),
        ("mesh_plane_batch", [ROOT / "bin/mesh_plane_batch.exe", "../ref/mesh-plane-batch-v1.ref", *device]),
        ("mesh_plane_contacts", [ROOT / "bin/mesh_plane_contacts.exe", "../ref/mesh-plane-contacts-v1.ref", *device]),
        ("mesh_plane_average", [ROOT / "bin/mesh_plane_average.exe", "../ref/mesh-plane-average-v1.ref", *device]),
        ("mesh_field", [ROOT / "bin/mesh_field.exe", "../ref/mesh-field-v1.ref", *device]),
        ("fem_post_solve", [ROOT / "bin/fem_post_solve.exe", *device]),
        ("articulation_submit", [ROOT / "bin/articulation_submit.exe", *device]),
        ("particle_callback_guard", [ROOT / "bin/particle_callback_guard.exe", *device]),
        ("convex_core_plane", [ROOT / "bin/convex_core_plane.exe", "../ref/convex-core-plane-v1.ref", *device]),
        ("convex_core_contact", [ROOT / "bin/convex_core_contact.exe", "../ref/convex-core-contact-v1.ref", *device]),
        ("convex_core_hull", [ROOT / "bin/convex_core_hull.exe", "../ref/convex-core-hull-v1.ref", *device]),
        ("convex_core_driven", [ROOT / "bin/convex_core_driven.exe", "../ref/convex-core-driven-v1.ref", *device]),
        ("convex_core_batch", [ROOT / "bin/convex_core_batch.exe", "../ref/convex-core-batch-v1.ref", *device]),
        ("convex_core_mesh", [ROOT / "bin/convex_core_mesh.exe", "../ref/convex-core-mesh-v1.ref", *device]),
        ("convex_core_mesh_contacts", [ROOT / "bin/convex_core_mesh_contacts.exe", "../ref/convex-core-mesh-contacts-v1.ref", *device]),
        ("convex_core_mesh_mixed", [ROOT / "bin/convex_core_mesh_mixed.exe", "../ref/convex-core-mesh-mixed-v1.ref", *device]),
        ("surface_core", [ROOT / "bin/surface_core.exe", "../ref/surface-core-v1.ref", *device]),
        ("surface_core_grid", [ROOT / "bin/surface_core_grid.exe", "../ref/surface-core-grid-v1.ref", *device]),
        ("volume_core", [ROOT / "bin/volume_core.exe", "../ref/volume-core-v1.ref", *device]),
        ("volume_core_deep", [ROOT / "bin/volume_core_deep.exe", "../ref/volume-core-deep-v1.ref", *device]),
        ("volume_core_filter", [ROOT / "bin/volume_core_filter.exe", "../ref/volume-core-filter-v1.ref", *device]),
        ("surface_core_filter", [ROOT / "bin/surface_core_filter.exe", "../ref/surface-core-filter-v1.ref", *device]),
        ("convex_core_heightfield", [ROOT / "bin/convex_core_heightfield.exe", "../ref/convex-core-heightfield-v1.ref", *device]),
        ("convex_core_heightfield_mixed", [ROOT / "bin/convex_core_heightfield_mixed.exe", "../ref/convex-core-heightfield-mixed-v1.ref", *device]),
        ("fem_pair_flags", [ROOT / "bin/fem_pair_flags.exe", "../ref/fem-pair-flags-v1.ref", *device]),
        ("fem_coupled_flags", [ROOT / "bin/fem_coupled_flags.exe", "../ref/fem-coupled-flags-v1.ref", *device]),
        ("fem_trigger", [ROOT / "bin/fem_trigger.exe", "../ref/fem-trigger-v1.ref", *device]),
        ("rigid_pair_flags", [ROOT / "bin/rigid_pair_flags.exe", "../ref/rigid-pair-flags-v1.ref", *device]),
        ("convex_core_heightfield_relief", [ROOT / "bin/convex_core_heightfield_relief.exe", "../ref/convex-core-heightfield-relief-v1.ref", *device]),
        ("direct_kinematic", [ROOT / "bin/direct_kinematic.exe", "../ref/direct-kinematic-v1.ref", *device]),
        ("direct_kinematic_rebind_case", [ROOT / "bin/direct_kinematic_rebind_case.exe", "../ref/direct-kinematic-rebind-case-v1.ref", *device]),
        ("direct_kinematic_target", [ROOT / "bin/direct_kinematic_target.exe", "../ref/direct-kinematic-target-v1.ref", *device]),
        ("particle_terrain", [ROOT / "bin/particle_terrain.exe", "../ref/particle-terrain-v1.ref", *device]),
        ("particle_mixed_field", [ROOT / "bin/particle_mixed_field.exe", "../ref/particle-mixed-field-v1.ref", *device]),
        ("particle_mixed_quad", [ROOT / "bin/particle_mixed_quad.exe", "../ref/particle-mixed-quad-v1.ref", *device]),
        ("particle_terrain_rebind", [ROOT / "bin/particle_terrain_rebind.exe", "../ref/particle-terrain-v1.ref", *device]),
        ("sparse_capacity", [ROOT / "bin/sparse_capacity.exe", "../ref/sparse-capacity-v1.ref", *device]),
        ("direct_kinematic_loads", [ROOT / "bin/direct_kinematic_loads.exe", "../ref/direct-kinematic-loads-v1.ref", *device]),
        ("articulation_properties", [ROOT / "bin/articulation_properties.exe", "../ref/articulation-properties-v1.ref", *device]),
        ("particle_terrain_motion", [ROOT / "bin/particle_terrain_motion.exe", "../ref/particle-terrain-motion-v1.ref", *device]),
        ("link_contact_access", [ROOT / "bin/link_contact_access.exe", "../ref/link-contact-access-v1.ref", *device]),
        ("link_contact_host", [ROOT / "bin/link_contact_host.exe", "../ref/link-contact-host-v1.ref", *device]),
        ("particle_terrain_stress", [ROOT / "bin/particle_terrain_stress.exe", "../ref/particle-terrain-stress-v1.ref", *device]),
        ("surface_particle_routing", [ROOT / "bin/surface_particle_routing.exe", "../ref/surface-particle-routing-v1.ref", *device]),
        ("particle_mixed_overflow", [ROOT / "bin/particle_mixed_overflow.exe", "../ref/particle-mixed-overflow-v1.ref", *device]),
        ("direct_mass_frame", [ROOT / "bin/direct_mass_frame.exe", "../ref/direct-mass-frame-v1.ref", *device]),
        ("particle_joint_feedback", [ROOT / "bin/particle_joint_feedback.exe", "../ref/particle-joint-feedback-v1.ref", *device]),
        ("particle_joint_child", [ROOT / "bin/particle_joint_child.exe", "../ref/particle-joint-child-v1.ref", *device]),
        ("particle_phases", [ROOT / "bin/particle_phases.exe", "../ref/particle-phases-v1.ref", *device]),
        ("particle_phase_switch", [ROOT / "bin/particle_phase_switch.exe", "../ref/particle-phase-switch-v1.ref", *device]),
        ("contact_mask", [ROOT / "bin/contact_mask.exe", "../ref/contact-mask-v1.ref", *device]),
        ("particle_callback_chain", [ROOT / "bin/particle_callback_chain.exe", "../ref/particle-callback-chain-v1.ref", *device]),
        ("particle_callback_retry", [ROOT / "bin/particle_callback_retry.exe", "../ref/particle-callback-chain-v1.ref", *device]),
        ("particle_callback_change", [ROOT / "bin/particle_callback_change.exe", "../ref/particle-callback-change-v1.ref", *device]),
        ("scene_lifecycle", [ROOT / "bin/scene_lifecycle.exe", "../ref/scene-lifecycle-v1.ref", *device]),
        ("volume_sdf_mirror", [ROOT / "bin/volume_sdf_mirror.exe", "../ref/volume-sdf-mirror-v1.ref", *device]),
        ("articulation_mass_frames", [ROOT / "bin/articulation_mass_frames.exe", "../ref/articulation-mass-frames-v1.ref", *device]),
        ("articulation_joint_frames", [ROOT / "bin/articulation_joint_frames.exe", "../ref/articulation-joint-frames-v1.ref", *device]),
        ("particle_callback_failure", [ROOT / "bin/particle_callback_failure.exe", "../ref/particle-callback-chain-v1.ref", *device]),
        ("articulation_joint_limits", [ROOT / "bin/articulation_joint_limits.exe", "../ref/articulation-joint-limits-v1.ref", *device]),
        ("articulation_gravity", [ROOT / "bin/articulation_gravity.exe", "../ref/articulation-gravity-v1.ref", *device]),
        ("articulation_state", [ROOT / "bin/articulation_state.exe", "../ref/articulation-state-v1.ref", *device]),
        ("particle_callback_grid", [ROOT / "bin/particle_callback_grid.exe", "../ref/particle-callback-grid-v1.ref", *device]),
        ("surface_particle_link_grid", [ROOT / "bin/surface_particle_link_grid.exe", "../ref/surface-particle-link-grid-v1.ref", *device]),
        ("surface_particle_routing_grid", [ROOT / "bin/surface_particle_routing_grid.exe", "../ref/surface-particle-routing-grid-v1.ref", *device]),
        ("articulation_matrices", [ROOT / "bin/articulation_matrices.exe", "../ref/articulation-matrices-v1.ref", *device]),
        ("particle_callback_fem_retry", [ROOT / "bin/particle_callback_fem_retry.exe", "../ref/particle-callback-chain-v1.ref", *device]),
        ("particle_joint_modify", [ROOT / "bin/particle_joint_modify.exe", "../ref/particle-joint-modify-v1.ref", *device]),
        ("fem_batch_attachments", [ROOT / "bin/fem_batch_attachments.exe", "../ref/fem-batch-attachments-v1.ref", *device]),
        ("particle_diffuse_contacts", [ROOT / "bin/particle_diffuse_contacts.exe", "../ref/particle-diffuse-contacts-v1.ref", *device]),
        ("articulation_residence", [ROOT / "bin/articulation_residence.exe", "../ref/articulation-residence-v1.ref", *device]),
        ("particle_diffuse_prior", [ROOT / "bin/particle_diffuse_prior.exe", "../ref/particle-diffuse-prior-v1.ref", *device]),
        ("particle_diffuse_terrain", [ROOT / "bin/particle_diffuse_terrain.exe", "../ref/particle-diffuse-terrain-v1.ref", *device]),
        ("articulation_residence_contact", [ROOT / "bin/articulation_residence_contact.exe", "../ref/articulation-residence-contact-v1.ref", *device]),
        ("articulation_drive_motion", [ROOT / "bin/articulation_drive_motion.exe", "../ref/articulation-drive-motion-v1.ref", *device]),
        ("fem_sleep", [ROOT / "bin/fem_sleep.exe", "../ref/fem-sleep-v1.ref", *device]),
        ("articulation_tendon_array", [ROOT / "bin/articulation_tendon_array.exe", "../ref/articulation-tendon-array-v1.ref", *device]),
        ("articulation_residence_device", [ROOT / "bin/articulation_residence_device.exe", "../ref/articulation-residence-v1.ref", *device]),
        ("articulation_residence_contact_device", [ROOT / "bin/articulation_residence_contact_device.exe", "../ref/articulation-residence-contact-v1.ref", *device]),
        ("direct_kinematic_device", [ROOT / "bin/direct_kinematic_device.exe", "../ref/direct-kinematic-v1.ref", *device]),
        ("direct_kinematic_loads_device", [ROOT / "bin/direct_kinematic_loads_device.exe", "../ref/direct-kinematic-loads-v1.ref", *device]),
        ("direct_mass_frame_device", [ROOT / "bin/direct_mass_frame_device.exe", "../ref/direct-mass-frame-v1.ref", *device]),
        ("direct_kinematic_rebind_case_device", [ROOT / "bin/direct_kinematic_rebind_case_device.exe", "../ref/direct-kinematic-rebind-case-v1.ref", *device]),
        ("direct_kinematic_target_device", [ROOT / "bin/direct_kinematic_target_device.exe", "../ref/direct-kinematic-target-v1.ref", *device]),
        ("articulation_matrices_device", [ROOT / "bin/articulation_matrices_device.exe", "../ref/articulation-matrices-v1.ref", *device]),
        ("articulation_drive_motion_device", [ROOT / "bin/articulation_drive_motion_device.exe", "../ref/articulation-drive-motion-v1.ref", *device]),
        ("articulation_state_device", [ROOT / "bin/articulation_state_device.exe", "../ref/articulation-state-v1.ref", *device]),
        ("fem_anchor_sleep", [ROOT / "bin/fem_anchor_sleep.exe", "../ref/fem-anchor-sleep-v1.ref", *device]),
        ("surface_particle_sleep", [ROOT / "bin/surface_particle_sleep.exe", "../ref/surface-particle-sleep-v1.ref", *device]),
        ("particle_diffuse_order", [ROOT / "bin/particle_diffuse_order.exe", "../ref/particle-diffuse-order-v1.ref", *device]),
        ("articulation_matrices_queued", [ROOT / "bin/articulation_matrices_queued.exe", "../ref/articulation-matrices-v1.ref", *device]),
        ("articulation_state_queued", [ROOT / "bin/articulation_state_queued.exe", "../ref/articulation-state-v1.ref", *device]),
        ("articulation_properties_queued", [ROOT / "bin/articulation_properties_queued.exe", "../ref/articulation-properties-v1.ref", *device]),
        ("fem_detached_sleep", [ROOT / "bin/fem_detached_sleep.exe", "../ref/fem-detached-sleep-v1.ref", *device]),
        ("particle_boundary", [ROOT / "bin/particle_boundary.exe", "../ref/particle-boundary-v1.ref", *device]),
        ("fem_late_sleep", [ROOT / "bin/fem_late_sleep.exe", "../ref/fem-late-sleep-v1.ref", *device]),
        ("articulation_residence_queued", [ROOT / "bin/articulation_residence_queued.exe", "../ref/articulation-residence-v1.ref", *device]),
        ("articulation_residence_contact_queued", [ROOT / "bin/articulation_residence_contact_queued.exe", "../ref/articulation-residence-contact-v1.ref", *device]),
        ("articulation_mass_frames_queued", [ROOT / "bin/articulation_mass_frames_queued.exe", "../ref/articulation-mass-frames-v1.ref", *device]),
        ("direct_kinematic_queued", [ROOT / "bin/direct_kinematic_queued.exe", "../ref/direct-kinematic-v1.ref", *device]),
        ("direct_kinematic_loads_queued", [ROOT / "bin/direct_kinematic_loads_queued.exe", "../ref/direct-kinematic-loads-v1.ref", *device]),
        ("direct_mass_frame_queued", [ROOT / "bin/direct_mass_frame_queued.exe", "../ref/direct-mass-frame-v1.ref", *device]),
        ("direct_kinematic_rebind_case_queued", [ROOT / "bin/direct_kinematic_rebind_case_queued.exe", "../ref/direct-kinematic-rebind-case-v1.ref", *device]),
        ("direct_kinematic_target_queued", [ROOT / "bin/direct_kinematic_target_queued.exe", "../ref/direct-kinematic-target-v1.ref", *device]),
        ("volume_particle_multitet", [ROOT / "bin/volume_particle_multitet.exe", "../ref/volume-particle-multitet-v1.ref", *device]),
        ("direct_shape", [ROOT / "bin/direct_shape.exe", "../ref/direct-shape-v1.ref", *device]),
        ("direct_shape_queued", [ROOT / "bin/direct_shape_queued.exe", "../ref/direct-shape-v1.ref", *device]),
        ("volume_particle_ring", [ROOT / "bin/volume_particle_ring.exe", "../ref/volume-particle-ring-v1.ref", *device]),
        ("fem_transition_sleep", [ROOT / "bin/fem_transition_sleep.exe", "../ref/fem-transition-sleep-v1.ref", *device]),
        ("fem_transition_self", [ROOT / "bin/fem_transition_self.exe", "../ref/fem-transition-self-v1.ref", *device]),
        ("direct_ccd", [ROOT / "bin/direct_ccd.exe", "../ref/direct-ccd-v1.ref", *device]),
        ("direct_ccd_queued", [ROOT / "bin/direct_ccd_queued.exe", "../ref/direct-ccd-v1.ref", *device]),
        ("direct_ccd_lifetime", [ROOT / "bin/direct_ccd_lifetime.exe", "../ref/direct-ccd-lifetime-v1.ref", *device]),
        ("direct_ccd_lifetime_queued", [ROOT / "bin/direct_ccd_lifetime_queued.exe", "../ref/direct-ccd-lifetime-v1.ref", *device]),
        ("particle_buffer_callback", [ROOT / "bin/particle_buffer_callback.exe", "../ref/particle-buffer-callback-v1.ref", *device]),
        ("particle_buffer_callback_reject", [ROOT / "bin/particle_buffer_callback_reject.exe", "../ref/particle-buffer-callback-v1.ref", *device]),
        ("particle_buffer_peer", [ROOT / "bin/particle_buffer_peer.exe", "../ref/particle-buffer-peer-v1.ref", *device]),
        ("particle_buffer_peer_reject", [ROOT / "bin/particle_buffer_peer_reject.exe", "../ref/particle-buffer-peer-v1.ref", *device]),
        ("fem_filter_lifetime", [ROOT / "bin/fem_filter_lifetime.exe", "../ref/fem-filter-lifetime-v1.ref", *device]),
        ("broad_phase_selection", [ROOT / "bin/broad_phase_selection.exe", "../ref/broad-phase-selection-v1.ref", *device]),
        ("fem_driver_sleep", [ROOT / "bin/fem_driver_sleep.exe", "../ref/fem-driver-sleep-v1.ref", *device]),
        ("fem_driver_shape", [ROOT / "bin/fem_driver_shape.exe", "../ref/fem-driver-shape-v1.ref", *device]),
        ("fem_driver_stretch", [ROOT / "bin/fem_driver_stretch.exe", "../ref/fem-driver-stretch-v1.ref", *device]),
        ("fem_driver_every", [ROOT / "bin/fem_driver_every.exe", "../ref/fem-every-v1.ref", *device]),
        ("articulation_events", [ROOT / "bin/articulation_events.exe", "../ref/articulation-events-v1.ref", *device]),
        ("particle_broad_phase", [ROOT / "bin/particle_broad_phase.exe", "../ref/particle-broad-phase-v1.ref", *device]),
        ("volume_sdk_broad_phase", [ROOT / "bin/volume_sdk_broad_phase.exe", "../ref/volume-sdk-broad-phase-v1.ref", *device]),
        ("smoothing", [ROOT / "bin/smoothing.exe", "../ref/smoothing-v1.ref", *device]),
        ("array_converter", [ROOT / "bin/array_converter.exe", "../ref/array-converter-v1.ref", *device]),
        ("particle_client", [ROOT / "bin/particle_client.exe", "particle-scene-v4.trace", *device]),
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
        # Keep the child off the log file. Publish the complete captured
        # stream only after process exit and verify the on-disk bytes.
        try:
            process = subprocess.run(cmd, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     env=env, timeout=1800)
            status, raw = process.returncode, process.stdout
        except (OSError, subprocess.TimeoutExpired) as exc:
            status = -1
            raw = (getattr(exc, "stdout", None) or b"") + str(exc).encode("utf-8")
        log.write_bytes(raw)
        text = raw.decode("utf-8", errors="replace")
        missing = missing_output(label, text)
        if log.read_bytes() != raw:
            missing.append("log byte verification")
        if missing:
            print(label, "incomplete output", missing, flush=True)
        issues = len(re.findall(r"VUID-|SYNC-HAZARD|Validation Error", text, re.I))
        gpu = re.findall(r"^Regression GPU .+$", text, re.M)
        passed = status == 0 and not issues and not missing
        if label in ("particles", "compare", "tgs") and not missing:
            raw_counts = stock_results(label, text)
            report.setdefault("stock_differences", {})[label] = raw_counts
            if any(raw_counts.values()):
                passed = False
        if label in ("isosurface", "sparse_isosurface"):
            comparison = isosurface_result(label, text)
            report[label + "_stock"] = comparison
            passed &= comparison.get("passed", False)
        if label == "surface_kinematic":
            comparison = kinematic_results(text)
            report["surface_kinematic_stock"] = comparison
            passed &= bool(comparison) and all(row["passed"] for row in comparison.values())
        if label == "particles":
            comparisons = volume_results(text)
            report["surface_pair_filter_stock"] = [comparisons.get(k) for k in ("maskduo", "maskself")]
            report["surface_terrain_stock"] = [comparisons.get(k) for k in ("ground", "groundmirror", "tiles", "tilesnet", "height", "heightnet", "masktiles", "maskheight", "masktilesnet", "maskheightnet", "tilesnetrepeat", "heightnetrepeat")]
            report["surface_sdf_stock"] = [comparisons.get(k) for k in ("fieldsurface", "fieldnet", "maskfieldsurface", "maskfieldnet", "fieldnetrepeat", "maskfieldnetrepeat")]
            report["surface_hull_stock"] = [comparisons.get(k) for k in ("hull", "prism", "cap", "hullnet", "maskprism", "maskhullnet", "hullnetrepeat", "maskhullnetrepeat", "caprepeat")]
            report["surface_box_stock"] = [comparisons.get(k) for k in ("box", "tilt", "boxnet", "maskbox", "maskboxnet", "boxnetrepeat", "maskboxnetrepeat")]
            report["surface_mask_stock"] = [comparisons.get(k) for k in ("maskplane", "maskball", "maskcapsule", "masknet")]
            report["surface_round_stock"] = [comparisons.get(k) for k in ("ball", "net", "netrepeat", "far", "capsule")]
            report["surface_plane_stock"] = [comparisons.get(k) for k in ("floor", "corner", "cornerrepeat")]
            report["surface_pin_stock"] = [comparisons.get(k) for k in ("worldpin", "staticpin", "offsetpin")]
            report["surface_attachment_stock"] = [comparisons.get(k) for k in ("stitch", "patch")]
            report["surface_self_stock"] = [comparisons.get(k) for k in ("self", "grid", "gridrepeat", "layers", "layersrepeat")]
            report["volume_terrain"] = {k: v for k, v in comparisons.items() if k in ("mesh", "field")}
            report["volume_driver_filter_stock"] = comparisons.get("driverfilter")
            report["volume_tet_pair_stock"] = [comparisons.get(k) for k in ("tetpair", "tetrepeat")]
            report["volume_anchor_stock"] = comparisons.get("anchor")
            report["volume_sdf_pair_stock"] = comparisons.get("sdfpair")
            for name, result in comparisons.items():
                print("FEM", name, result, flush=True)
                passed &= result["passed"]
        if label == "particle_client":
            trace = out / "particle-scene-v4.trace"
            diff = particle_difference(ROOT / "ref/particle-scene-v4.trace", trace)
            if diff:
                report["first_particle_difference"] = diff
                print("Particle trace mismatch", diff, flush=True)
                passed = False
        if label != "compare":
            passed &= len(gpu) == 1
            gpus.extend(gpu)
        report["steps"][label] = {"exit": status, "validation_markers": issues, "missing_output": missing,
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
    if len(sys.argv) == 4 and sys.argv[1] == "--stock-log":
        summary = stock_results(sys.argv[2], Path(sys.argv[3]).read_text(encoding="utf8", errors="replace"))
        print(json.dumps(summary, sort_keys=True))
        sys.exit(2 if any(summary.values()) else 0)
    sys.exit(main())
