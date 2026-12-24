# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(PhysXVulkanClient LANGUAGES CXX)
find_package(PhysX CONFIG REQUIRED)
find_package(Vulkan REQUIRED)
add_executable(ParticleClient main.cpp)
target_compile_features(ParticleClient PRIVATE cxx_std_17)
target_link_libraries(ParticleClient PRIVATE PhysX::PhysX PhysX::PhysXFoundation PhysX::PhysXExtensions Vulkan::Vulkan)
add_executable(DeformableClient Deformable.cpp)
target_compile_features(DeformableClient PRIVATE cxx_std_17)
target_include_directories(DeformableClient PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(DeformableClient PRIVATE PhysX::PhysX PhysX::PhysXFoundation PhysX::PhysXCommon
    PhysX::PhysXCooking PhysX::PhysXExtensions Vulkan::Vulkan)
