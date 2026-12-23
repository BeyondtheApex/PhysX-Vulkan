# SPDX-License-Identifier: Apache-2.0
find_package(Vulkan REQUIRED)
find_program(PX_SLANGC NAMES slangc HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
find_program(PX_SPIRV_VAL NAMES spirv-val HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
set(_vk_src "${CMAKE_CURRENT_LIST_DIR}")
set(_vk_gen "${CMAKE_CURRENT_BINARY_DIR}/vulkan")
file(MAKE_DIRECTORY "${_vk_gen}")
function(px_compile_compute name)
    set(includes "")
    if(name MATCHES "^Tgs(Pre|Post)$")
        list(APPEND includes "${_vk_src}/TgsFrame.slangh")
    elseif(name STREQUAL "TgsJointSolve")
        list(APPEND includes "${_vk_src}/TgsContacts.slang" "${_vk_src}/TgsJoint.slangh")
    elseif(name MATCHES "^(MeshMidphase|SphereMesh|PolyMesh|MeshPost|SphereMerge|SphereRefresh|SphereFinish)$")
        list(APPEND includes "${_vk_src}/MeshShared.slangh")
    elseif(name STREQUAL "PolyNphase")
        list(APPEND includes "${_vk_src}/PrimitiveNphase.slang" "${_vk_src}/BoxPlaneContacts.slangh"
            "${_vk_src}/PolyContacts.slangh" "${_vk_src}/PolyWitness.slangh")
    elseif(name STREQUAL "HullPcmNphase")
        list(APPEND includes "${_vk_src}/PrimitiveNphase.slang" "${_vk_src}/BoxPlaneContacts.slangh"
            "${_vk_src}/HullPlaneContacts.slangh" "${_vk_src}/RoundedContacts.slangh"
            "${_vk_src}/RoundedHullContacts.slangh")
    elseif(name STREQUAL "BoxPcmNphase")
        list(APPEND includes "${_vk_src}/PrimitiveNphase.slang" "${_vk_src}/BoxPlaneContacts.slangh"
            "${_vk_src}/CapsuleBoxContacts.slangh" "${_vk_src}/RoundedContacts.slangh")
    elseif(name STREQUAL "BoxNphase")
        list(APPEND includes "${_vk_src}/PrimitiveNphase.slang" "${_vk_src}/BoxContacts.slangh")
    endif()
    if(name MATCHES "^(PolyMesh|PolyNphase|BoxPcmNphase|HullPcmNphase)$")
        list(APPEND includes "${_vk_src}/BoxTopology.slangh")
    endif()
    if(name STREQUAL "SphereMesh")
        list(APPEND includes "${_vk_src}/CapsuleTriangle.slangh")
    endif()
    if(name MATCHES "^(MeshMidphase|SphereMesh|PolyMesh|MeshPost)$")
        list(APPEND includes "${_vk_src}/HeightField.slangh")
    endif()
    if(name MATCHES "^(PrimitiveNphase|PolyNphase|HullPcmNphase|BoxPcmNphase|BoxNphase|SphereFinish)$")
        list(APPEND includes "${_vk_src}/Material.slangh")
    endif()
    set(spv "${_vk_gen}/${name}.spv")
    set(header "${_vk_gen}/${name}.inl")
    add_custom_command(OUTPUT "${header}" BYPRODUCTS "${spv}"
        COMMAND "${PX_SLANGC}" "${_vk_src}/${name}.slang" -entry main -stage compute
            -target spirv -profile spirv_1_5 -fp-mode precise ${ARGN} -o "${spv}"
        COMMAND "${PX_SPIRV_VAL}" --target-env vulkan1.2 "${spv}"
        COMMAND "${CMAKE_COMMAND}" "-DINPUT=${spv}" "-DOUTPUT=${header}" -P "${_vk_src}/Embed.cmake"
        DEPENDS "${_vk_src}/${name}.slang" ${includes} "${_vk_src}/Embed.cmake" "${PX_SLANGC}" "${PX_SPIRV_VAL}"
        VERBATIM)
    add_custom_target(PhysXVulkan${name} DEPENDS "${header}")
    add_dependencies(PhysX PhysXVulkan${name})
endfunction()

px_compile_compute(BroadPhase)
px_compile_compute(MeshMidphase -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(MeshPost)
px_compile_compute(MeshImpulses)
px_compile_compute(SphereFinish -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(SphereRefresh -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(SphereMerge -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(PolyMesh -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(SphereMesh -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(TgsRouting)
px_compile_compute(ContactModify -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(ForceThreshold -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
# Slang 2026.1's direct emitter drops NoContraction for this shader. Preserve
# the SDK's separate FP32 multiply and add through Slang's GLSL emission path.
px_compile_compute(TgsAverage -emit-spirv-via-glsl -capability GLSL_330+GL_ARB_gpu_shader5)
px_compile_compute(TgsBodies -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(TgsContacts -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(TgsJointSolve -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(TgsJointPrep -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(TgsD6 -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(TgsPrep -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(TgsPre -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(TgsPost -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(PrimitiveNphase -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(BoxNphase -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(BoxPcmNphase -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(HullPcmNphase -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(PolyNphase -emit-spirv-via-glsl -capability GLSL_400+GL_ARB_gpu_shader5)
px_compile_compute(TgsPrimitive)
px_compile_compute(ContactChanges)
target_sources(PhysX PRIVATE "${_vk_src}/Context.cpp" "${_vk_src}/ComputePass.cpp"
    "${_vk_src}/MeshMidphase.cpp" "${_vk_src}/ForceThreshold.cpp" "${_vk_src}/ContactModify.cpp"
    "${_vk_src}/PrimitiveNphase.cpp" "${_vk_src}/PrimitiveManagers.cpp" "${_vk_src}/RigidPartition.cpp" "${_vk_src}/ContactChanges.cpp" "${_vk_src}/ContactEvents.cpp"
    "${_vk_src}/BroadPhase.cpp" "${_vk_src}/TgsAverage.cpp" "${_vk_src}/TgsBodies.cpp" "${_vk_src}/TgsContacts.cpp"
    "${_vk_src}/TgsPrep.cpp" "${_vk_src}/TgsRouting.cpp" "${_vk_src}/TgsFrame.cpp")
target_include_directories(PhysX PRIVATE "${_vk_gen}" "${PHYSX_ROOT_DIR}/source")
target_compile_definitions(PhysX PUBLIC PX_SUPPORT_VULKAN_PHYSX=1)
target_link_libraries(PhysX PRIVATE Vulkan::Vulkan)
target_sources(PhysX PRIVATE "${_vk_src}/SceneDynamics.cpp")
target_compile_definitions(SimulationController PRIVATE PX_SUPPORT_VULKAN_PHYSX=1)
target_include_directories(SimulationController PRIVATE "${PHYSX_ROOT_DIR}/source")
