cmake_minimum_required(VERSION 3.14)
project(acestep-ggml VERSION 0.1.10 LANGUAGES C CXX)

include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# version.h: embed git commit hash into all binaries.
# runs on every build, only rewrites if the hash changed.
set(VERSION_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/version.h")
add_custom_target(version ALL
    COMMAND "${CMAKE_COMMAND}" "-DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}" "-DOUTPUT=${VERSION_OUTPUT}" "-DPROJECT_VERSION=${PROJECT_VERSION}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/version.cmake"
    BYPRODUCTS "${VERSION_OUTPUT}"
    COMMENT "Checking git version"
)

# pthread: required explicitly on older glibc (< 2.34) where libpthread
# is not merged into libc. Modern distros link it implicitly but aarch64
# and older x86_64 toolchains need the explicit dependency.
find_package(Threads REQUIRED)

# Suppress MSVC fopen/sprintf deprecation warnings
if(MSVC)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS "$<$<COMPILE_LANGUAGE:CXX>:NOMINMAX>")
endif()

# Put executables and backend .so in the same directory (build root).
# Without this, ggml defaults to bin/ for .so but executables stay in root,
# and ggml_backend_load_all() can't find the backends at runtime.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# DiT tensor names can exceed default GGML_MAX_NAME of 64
add_compile_definitions(GGML_MAX_NAME=128)

# Harden: mark fread/fwrite/etc with warn_unused_result on all platforms
# SYCL excluded: _FORTIFY_SOURCE swaps memcpy for __memcpy_chk, unresolved in device code
if(NOT MSVC AND NOT GGML_SYCL)
    add_compile_definitions(_FORTIFY_SOURCE=2)
endif()

# Local builds retain ACE's CUDA defaults. Portable releases set GGML_NATIVE=OFF
# and inherit the shared ggml fork's architecture coverage, like sa3/yuey.
# Users can override with -DCMAKE_CUDA_ARCHITECTURES=native for local builds.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND (NOT DEFINED GGML_NATIVE OR GGML_NATIVE))
    find_package(CUDAToolkit QUIET)
    set(_ace_cuda_architectures 75-virtual 80-virtual 86-real 89-real)
    if(CUDAToolkit_FOUND AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
        list(APPEND _ace_cuda_architectures 120a-real)

        # CUDA 12.8 knows Blackwell 120a but not 121a.  Ask nvcc instead of
        # guessing from the toolkit version so future toolkits add 121a only
        # when their compiler can actually accept it.
        if(CUDAToolkit_NVCC_EXECUTABLE)
            execute_process(
                COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" --list-gpu-arch
                RESULT_VARIABLE _ace_nvcc_arch_result
                OUTPUT_VARIABLE _ace_nvcc_architectures
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(_ace_nvcc_arch_result EQUAL 0 AND _ace_nvcc_architectures MATCHES "compute_121a")
                list(APPEND _ace_cuda_architectures 121a-real)
            endif()
        endif()
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${_ace_cuda_architectures}")
endif()

# ggml as subdirectory, inherits GGML_CUDA, GGML_METAL, etc. from cmake flags
# CUDA graphs default on: standalone ggml ships them off. Overridable with
# -DGGML_CUDA_GRAPHS=OFF or at runtime with GGML_CUDA_DISABLE_GRAPHS=1.
if(NOT DEFINED GGML_CUDA_GRAPHS)
    set(GGML_CUDA_GRAPHS_DEFAULT ON)
endif()
# ggml's asserts put __FILE__ in the binary: a path from the repository's root, not from the build machine's home folder.
# MSVC has no documented option for this.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND NOT MSVC)
    foreach(_language C CXX OBJC OBJCXX)
        add_compile_options("$<$<COMPILE_LANGUAGE:${_language}>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=>")
    endforeach()
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=>")
endif()
add_subdirectory(ggml)

# Cache tensors must not cross incompatible numerical build configurations.
get_cmake_property(_ace_cache_variables CACHE_VARIABLES)
list(SORT _ace_cache_variables)
set(_ace_cache_configuration "${CMAKE_CXX_COMPILER_ID};${CMAKE_CXX_COMPILER_VERSION}")
foreach(_ace_var ${_ace_cache_variables})
    if(_ace_var MATCHES "^(GGML_|CMAKE_(CXX_FLAGS|C_FLAGS|CUDA_FLAGS|CUDA_ARCHITECTURES|OSX_ARCHITECTURES))")
        string(APPEND _ace_cache_configuration ";${_ace_var}=${${_ace_var}}")
    endif()
endforeach()
string(SHA256 _ace_cache_configuration_id "${_ace_cache_configuration}")
file(WRITE "${CMAKE_BINARY_DIR}/cache-build.h" "#pragma once\n#define ACE_CACHE_CONFIG_ID \"${_ace_cache_configuration_id}\"\n")
add_compile_definitions(ACE_CACHE_BUILD_CONFIGURATION="$<CONFIG>")

# cpp-httplib (HTTP server library, used by ace-server)
add_subdirectory(vendor/cpp-httplib)

# Shared compile options and ggml linkage
macro(link_ggml_backends target)
    target_include_directories(${target} PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_BINARY_DIR}
    )
    target_include_directories(${target} SYSTEM PRIVATE
        ${CMAKE_SOURCE_DIR}/ggml/include
    )
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /wd4100 /wd4505)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wshadow -Wconversion
                              -Wno-unused-parameter -Wno-unused-function -Wno-sign-conversion)
    endif()
    target_link_libraries(${target} PRIVATE ggml Threads::Threads)
    if(TARGET ggml-base)
        target_link_libraries(${target} PRIVATE ggml-base)
    endif()
    foreach(backend cpu blas cuda metal vulkan sycl)
        if(TARGET ggml-${backend})
            get_target_property(CURRENT_BACKEND_TYPE ggml-${backend} TYPE)
            if (CURRENT_BACKEND_TYPE STREQUAL "MODULE_LIBRARY")
                # DL mode: backend is loaded at runtime via dlopen,
                # skip all link-time deps.
                continue()
            endif()
            target_link_libraries(${target} PRIVATE ggml-${backend})
        endif()
    endforeach()

    # SYCL links its runtime PRIVATE, consumers need -fsycl to resolve libsycl.so
    if(TARGET ggml-sycl AND GGML_SYCL)
        target_link_options(${target} PRIVATE -fsycl)
    endif()
    add_dependencies(${target} version)
endmacro()

# yyjson (MIT, fast JSON parser/writer)
add_library(yyjson STATIC vendor/yyjson/yyjson.c)
target_include_directories(yyjson PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)
if(MSVC)
    target_compile_options(yyjson PRIVATE /W0)
else()
    target_compile_options(yyjson PRIVATE -w)
endif()

# Core library (shared between binaries)
add_library(acestep-core STATIC
    src/request.cpp
    src/model-store.cpp
    src/pipeline-lm.cpp
    src/pipeline-synth.cpp
    src/pipeline-synth-ops.cpp
    src/pipeline-train.cpp
    src/pipeline-understand.cpp
    src/genre-vocab.cpp
)
target_link_libraries(acestep-core PUBLIC yyjson)
link_ggml_backends(acestep-core)

# ace-synth: full pipeline (text-enc + cond + dit + vae + wav)
add_executable(ace-synth tools/ace-synth.cpp)
target_link_libraries(ace-synth PRIVATE acestep-core)
link_ggml_backends(ace-synth)

# ace-train: native LoRA and DoRA-row adapter training.
add_executable(ace-train tools/ace-train.cpp)
target_link_libraries(ace-train PRIVATE acestep-core)
link_ggml_backends(ace-train)

# ace-lm: LLM inference (CoT + audio codes)
add_executable(ace-lm tools/ace-lm.cpp)
target_link_libraries(ace-lm PRIVATE acestep-core)
link_ggml_backends(ace-lm)

# webui: convert tools/webui/public/index.html.gz to a C header for embedding.
# the .gz is committed to git so the C++ build works without npm.
# to update: cd tools/webui && npm install && npm run build, then rebuild ace-server.
set(WEBUI_INPUT "${CMAKE_CURRENT_SOURCE_DIR}/tools/public/index.html.gz")
set(WEBUI_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/index.html.gz.hpp")
add_custom_command(
    OUTPUT "${WEBUI_OUTPUT}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${WEBUI_INPUT}" "-DOUTPUT=${WEBUI_OUTPUT}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/xxd.cmake"
    DEPENDS "${WEBUI_INPUT}"
    COMMENT "Embedding webui into index.html.gz.hpp"
)
set_source_files_properties(${WEBUI_OUTPUT} PROPERTIES GENERATED TRUE)

# ace-server: HTTP server (LM + synth endpoints + embedded webui)
add_executable(ace-server tools/ace-server.cpp ${WEBUI_OUTPUT})
target_include_directories(ace-server PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(ace-server PRIVATE acestep-core httplib)
link_ggml_backends(ace-server)

add_executable(ace-understand tools/ace-understand.cpp)
# The understand pass decodes genres against this vocabulary, read from
# beside the executable (see src/genre-vocab.cpp).
add_custom_command(TARGET ace-understand POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/vendor/ace-step/genres_vocab.txt" "$<TARGET_FILE_DIR:ace-understand>/genres_vocab.txt")
target_link_libraries(ace-understand PRIVATE acestep-core)
link_ggml_backends(ace-understand)

# CPU metadata suggestions share sa3.cpp's estimators and require no models/ggml.
add_executable(ace-audio-analyze tools/ace-audio-analyze.cpp)
target_include_directories(ace-audio-analyze PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/vendor ${CMAKE_BINARY_DIR})
target_link_libraries(ace-audio-analyze PRIVATE yyjson)
add_dependencies(ace-audio-analyze version)
target_include_directories(ace-server SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/vendor)

# quantize: GGUF requantizer (BF16 -> K-quants)
add_executable(quantize tools/quantize.cpp)
link_ggml_backends(quantize)

# neural-codec: Oobleck VAE neural audio codec (encode/decode WAV <-> latent)
add_executable(neural-codec tools/neural-codec.cpp)
link_ggml_backends(neural-codec)

# mp3-codec: MP3 encoder/decoder (standalone, no ggml needed)
# The mp3/ headers are header-only and usable by ace-synth too via #include "mp3/mp3enc.h"
add_executable(mp3-codec tools/mp3-codec.cpp)
target_include_directories(mp3-codec PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)
add_dependencies(mp3-codec version)
if(MSVC)
    target_compile_options(mp3-codec PRIVATE /W4 /wd4100 /wd4505)
else()
    target_compile_options(mp3-codec PRIVATE -Wall -Wextra -Wconversion
                          -Wno-unused-parameter -Wno-unused-function -Wno-sign-conversion)
    target_link_libraries(mp3-codec PRIVATE m)
endif()
target_link_libraries(mp3-codec PRIVATE Threads::Threads)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

# Every acestep.cpp executable runs with UTF-8 as its Windows process code page, so the narrow argv,
# std::filesystem::path(std::string), path::string() and fopen agree with the code that already reads
# paths as UTF-8. A library cannot set this: an app that links acestep-core chooses its own code page.
if(MSVC)
    set(ACE_UTF8_TARGET_DIRS ${CMAKE_CURRENT_SOURCE_DIR})
    if(BUILD_TESTING)
        list(APPEND ACE_UTF8_TARGET_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    endif()
    foreach(ace_directory IN LISTS ACE_UTF8_TARGET_DIRS)
        get_property(ace_directory_targets DIRECTORY ${ace_directory} PROPERTY BUILDSYSTEM_TARGETS)
        foreach(ace_target IN LISTS ace_directory_targets)
            get_target_property(ace_target_type ${ace_target} TYPE)
            if(ace_target_type STREQUAL "EXECUTABLE")
                target_sources(${ace_target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cmake/utf8-code-page.manifest)
            endif()
        endforeach()
    endforeach()
endif()
