# SPDX-License-Identifier: Apache-2.0
# Ninja compares the raw /showIncludes prefix. CMake may double-encode the
# Chinese MSVC diagnostic when the console is UTF-8 and the system ACP is 936.
if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja" AND CMAKE_CL_SHOWINCLUDES_PREFIX MATCHES "^娉ㄦ剰:")
    set(CMAKE_CL_SHOWINCLUDES_PREFIX "注意: 包含文件:")
endif()
if(MSVC AND PROJECT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
endif()
