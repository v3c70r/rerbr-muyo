cmake_minimum_required(VERSION 3.24)
project(rerbr_muyo_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(RERBR_MUYO_SOURCE_DIR "" CACHE PATH "Muyo source directory (the library repository, not muyo-renderer)")
if (NOT RERBR_MUYO_SOURCE_DIR)
    set(_rerbr_muyo_default "${CMAKE_CURRENT_LIST_DIR}/../../../muyo-renderer/Muyo")
    if (EXISTS "${_rerbr_muyo_default}/CMakeLists.txt")
        set(RERBR_MUYO_SOURCE_DIR "${_rerbr_muyo_default}")
    endif()
endif()
if (NOT EXISTS "${RERBR_MUYO_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "Muyo source not found. Pass -DRERBR_MUYO_SOURCE_DIR=<Muyo checkout>.")
endif()

find_package(Vulkan REQUIRED)

set(RERBR_GLM_INCLUDE_DIR "" CACHE PATH "GLM header root (contains glm/glm.hpp)")
set(_rerbr_glm_default "${CMAKE_CURRENT_LIST_DIR}/../../../muyo-renderer/thirdparty/glm")
if (NOT RERBR_GLM_INCLUDE_DIR AND EXISTS "${_rerbr_glm_default}/glm/glm.hpp")
    set(RERBR_GLM_INCLUDE_DIR "${_rerbr_glm_default}" CACHE PATH "GLM header root" FORCE)
endif()
if (NOT RERBR_GLM_INCLUDE_DIR)
    find_path(RERBR_GLM_INCLUDE_DIR
        NAMES glm/glm.hpp
        HINTS "${_rerbr_glm_default}" "$ENV{RERBR_MUYO_RENDERER_ROOT}/thirdparty/glm")
endif()
if (NOT RERBR_GLM_INCLUDE_DIR)
    message(FATAL_ERROR "GLM headers not found. Pass -DRERBR_GLM_INCLUDE_DIR=<directory containing glm/glm.hpp>.")
endif()

find_program(RERBR_SLANGC
    NAMES slangc
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
find_program(RERBR_GLSLANG
    NAMES glslangValidator
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
find_program(RERBR_SPIRV_VAL
    NAMES spirv-val
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
if (NOT RERBR_SLANGC OR NOT RERBR_GLSLANG)
    message(FATAL_ERROR "slangc and glslangValidator from the Vulkan SDK are required")
endif()

# Only the graph and device libraries are consumed. Keep Muyo's development-only
# targets and install rules out of this embedder build.
set(MUYO_RG_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${RERBR_MUYO_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/_muyo" EXCLUDE_FROM_ALL)

set(RERBR_MUYO_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(RERBR_MUYO_BIN "${CMAKE_BINARY_DIR}/bin")
set(RERBR_MUYO_SHADER_OUT "${RERBR_MUYO_BIN}/shaders")

file(GLOB_RECURSE RERBR_MUYO_SHADER_HEADERS
    "${RERBR_MUYO_SHADER_SOURCE}/*.h")

set(RERBR_MUYO_HEAP_SLANG
    "${RERBR_MUYO_SHADER_SOURCE}/rerbrOpaqueCull.comp.heap.slang"
    "${RERBR_MUYO_SHADER_SOURCE}/rerbrOpaqueVisibility.mesh.heap.slang"
    "${RERBR_MUYO_SHADER_SOURCE}/rerbrOpaqueCutout.mesh.heap.slang"
    "${RERBR_MUYO_SHADER_SOURCE}/rerbrOpaqueCutout.frag.heap.slang"
    "${RERBR_MUYO_SHADER_SOURCE}/rerbrOpaqueResolve.comp.heap.slang")
set(RERBR_MUYO_SPIRV)
foreach (_src IN LISTS RERBR_MUYO_HEAP_SLANG)
    get_filename_component(_name "${_src}" NAME)
    string(REGEX REPLACE "\\.slang$" ".spv" _spv_name "${_name}")
    set(_out "${RERBR_MUYO_SHADER_OUT}/${_spv_name}")
    set(_validate)
    if (RERBR_SPIRV_VAL)
        set(_validate COMMAND "${RERBR_SPIRV_VAL}" --target-env vulkan1.4 "${_out}")
    endif()
    add_custom_command(
        OUTPUT "${_out}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${RERBR_MUYO_SHADER_OUT}"
        COMMAND "${RERBR_SLANGC}" "${_src}" -DSHADER_CODE -DSLANG
                -I "${RERBR_MUYO_SHADER_SOURCE}"
                -capability spvDescriptorHeapEXT -capability spirv_1_4
                -profile glsl_450 -target spirv -o "${_out}" -entry main
        ${_validate}
        DEPENDS "${_src}" ${RERBR_MUYO_SHADER_HEADERS}
        VERBATIM)
    list(APPEND RERBR_MUYO_SPIRV "${_out}")
endforeach()

set(_frag "${RERBR_MUYO_SHADER_SOURCE}/rerbrOpaqueVisibility.frag")
set(_frag_out "${RERBR_MUYO_SHADER_OUT}/rerbrOpaqueVisibility.frag.spv")
set(_validate)
if (RERBR_SPIRV_VAL)
    set(_validate COMMAND "${RERBR_SPIRV_VAL}" --target-env vulkan1.4 "${_frag_out}")
endif()
add_custom_command(
    OUTPUT "${_frag_out}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${RERBR_MUYO_SHADER_OUT}"
    COMMAND "${RERBR_GLSLANG}" --target-env vulkan1.3 -DSHADER_CODE -g -V "${_frag}" -o "${_frag_out}"
    ${_validate}
    DEPENDS "${_frag}" "${RERBR_MUYO_SHADER_SOURCE}/shared/RenderGraph/Meshlets.h"
    VERBATIM)
list(APPEND RERBR_MUYO_SPIRV "${_frag_out}")

add_custom_target(rerbr_muyo_shaders DEPENDS ${RERBR_MUYO_SPIRV})

set(RERBR_MUYO_CORE_SOURCES
    src/mesh_preprocess.cpp
    src/opaque_visibility.cpp
    src/frame_renderer.cpp
    src/present.cpp
    src/render_core.cpp
    src/scene.cpp
    src/stage_package.cpp
    src/texture.cpp)

add_executable(rerbr-muyo-spike
    src/main.cpp
    ${RERBR_MUYO_CORE_SOURCES})
add_dependencies(rerbr-muyo-spike rerbr_muyo_shaders)
target_include_directories(rerbr-muyo-spike PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${RERBR_MUYO_SHADER_SOURCE}")
target_include_directories(rerbr-muyo-spike SYSTEM PRIVATE "${RERBR_GLM_INCLUDE_DIR}")
target_link_libraries(rerbr-muyo-spike PRIVATE muyo_rg)
if (WIN32)
    set_source_files_properties(src/main.cpp src/present.cpp src/render_core.cpp PROPERTIES
        COMPILE_DEFINITIONS "VK_USE_PLATFORM_WIN32_KHR;UNICODE;_UNICODE")
    target_link_libraries(rerbr-muyo-spike PRIVATE user32 gdi32)
endif()
set_target_properties(rerbr-muyo-spike PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${RERBR_MUYO_BIN}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${RERBR_MUYO_BIN}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${RERBR_MUYO_BIN}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${RERBR_MUYO_BIN}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${RERBR_MUYO_BIN}")
if (MSVC)
    target_compile_options(rerbr-muyo-spike PRIVATE /W4 /permissive-)
endif()

# The C ABI shared library the Rust viewer loads (`include/rerbr_muyo.h`,
# `rerbr_muyo.dll`): the same core plus the session entry points. Its
# compiled shaders live in `bin/shaders`, beside the DLL.
add_library(rerbr_muyo SHARED
    src/c_api.cpp
    ${RERBR_MUYO_CORE_SOURCES})
add_dependencies(rerbr_muyo rerbr_muyo_shaders)
target_include_directories(rerbr_muyo PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${RERBR_MUYO_SHADER_SOURCE}")
target_include_directories(rerbr_muyo SYSTEM PRIVATE "${RERBR_GLM_INCLUDE_DIR}")
target_link_libraries(rerbr_muyo PRIVATE muyo_rg)
target_compile_definitions(rerbr_muyo PRIVATE RERBR_MUYO_BUILDING_DLL)
if (WIN32)
    set_source_files_properties(src/c_api.cpp src/present.cpp src/render_core.cpp PROPERTIES
        COMPILE_DEFINITIONS "VK_USE_PLATFORM_WIN32_KHR;UNICODE;_UNICODE")
    target_link_libraries(rerbr_muyo PRIVATE user32 gdi32)
endif()
set_target_properties(rerbr_muyo PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${RERBR_MUYO_BIN}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${RERBR_MUYO_BIN}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${RERBR_MUYO_BIN}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${RERBR_MUYO_BIN}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${RERBR_MUYO_BIN}"
    LIBRARY_OUTPUT_DIRECTORY "${RERBR_MUYO_BIN}"
    ARCHIVE_OUTPUT_DIRECTORY "${RERBR_MUYO_BIN}")
if (MSVC)
    target_compile_options(rerbr_muyo PRIVATE /W4 /permissive-)
endif()
