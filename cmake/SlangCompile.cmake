# Locate or auto-fetch official prebuilt slangc (build-time shader compiler)

set(CYNRC_SLANGC_PATH "" CACHE FILEPATH "Optional explicit path to slangc executable")
set(CYNRC_SLANG_VERSION "2026.23" CACHE STRING "Slang release version to auto-fetch if slangc is not installed")
option(CYNRC_FETCH_SLANG "Automatically download official prebuilt slangc when not found" ON)

if(CYNRC_SLANGC_PATH AND EXISTS "${CYNRC_SLANGC_PATH}")
    set(CYNRC_SLANGC "${CYNRC_SLANGC_PATH}")
else()
    find_program(CYNRC_SLANGC
        NAMES slangc slangc.exe
        HINTS
            "$ENV{VULKAN_SDK}/Bin"
            "$ENV{VULKAN_SDK}/bin"
            "$ENV{SLANG_ROOT}/bin"
    )
endif()

if(NOT CYNRC_SLANGC AND CYNRC_FETCH_SLANG)
    include(FetchContent)
    if(WIN32)
        set(_slang_platform "windows-x86_64")
        set(_slang_exe "bin/slangc.exe")
    elseif(APPLE)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
            set(_slang_platform "macos-aarch64")
        else()
            set(_slang_platform "macos-x86_64")
        endif()
        set(_slang_exe "bin/slangc")
    else()
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
            set(_slang_platform "linux-aarch64")
        else()
            set(_slang_platform "linux-x86_64")
        endif()
        set(_slang_exe "bin/slangc")
    endif()

    set(_slang_url "https://github.com/shader-slang/slang/releases/download/v${CYNRC_SLANG_VERSION}/slang-${CYNRC_SLANG_VERSION}-${_slang_platform}.zip")
    message(STATUS "CyNRC: slangc not found; fetching ${_slang_url}")

    FetchContent_Declare(
        cynrc_slang_prebuilt
        URL "${_slang_url}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_Populate(cynrc_slang_prebuilt)
    set(CYNRC_SLANGC "${cynrc_slang_prebuilt_SOURCE_DIR}/${_slang_exe}")
    if(NOT WIN32)
        execute_process(COMMAND chmod +x "${CYNRC_SLANGC}")
    endif()
endif()

if(NOT CYNRC_SLANGC OR NOT EXISTS "${CYNRC_SLANGC}")
    message(FATAL_ERROR "CyNRC: slangc not found! Install Slang, pass -DCYNRC_SLANGC_PATH=..., or enable -DCYNRC_FETCH_SLANG=ON.")
endif()

message(STATUS "CyNRC: Using slangc at ${CYNRC_SLANGC}")

function(cynrc_add_slang_shader)
    cmake_parse_arguments(ARG "" "NAME;SOURCE;ENTRY;STAGE;PROFILE;OUTPUT_DIR" "CAPABILITIES;DEFINES;DEPENDS" ${ARGN})

    set(_spv_file "${ARG_OUTPUT_DIR}/${ARG_NAME}.spv")
    set(_hpp_file "${ARG_OUTPUT_DIR}/${ARG_NAME}_spv.hpp")

    string(REPLACE "_" ";" _parts "${ARG_NAME}")
    set(_symbol "")
    foreach(_p ${_parts})
        string(SUBSTRING "${_p}" 0 1 _first)
        string(SUBSTRING "${_p}" 1 -1 _rest)
        string(TOUPPER "${_first}" _first_up)
        string(APPEND _symbol "${_first_up}${_rest}")
    endforeach()

    set(_slang_args
        "${ARG_SOURCE}"
        -target spirv
        -profile "${ARG_PROFILE}"
        -entry "${ARG_ENTRY}"
        -stage "${ARG_STAGE}"
        -fvk-use-entrypoint-name
        -emit-spirv-directly
        -O2
        -I "${PROJECT_SOURCE_DIR}/shaders/public"
        -I "${PROJECT_SOURCE_DIR}/shaders/kernels"
        -I "${CYNNL_PUBLIC_SHADERS_DIR}"
        -o "${_spv_file}"
    )

    foreach(_cap ${ARG_CAPABILITIES})
        list(APPEND _slang_args -capability "${_cap}")
    endforeach()
    foreach(_def ${ARG_DEFINES})
        list(APPEND _slang_args "-D${_def}")
    endforeach()

    add_custom_command(
        OUTPUT "${_spv_file}" "${_hpp_file}"
        COMMAND "${CYNRC_SLANGC}" ${_slang_args}
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_SPV=${_spv_file}"
            "-DOUTPUT_HPP=${_hpp_file}"
            "-DSYMBOL_NAME=${_symbol}"
            -P "${PROJECT_SOURCE_DIR}/cmake/EmbedSpv.cmake"
        DEPENDS "${ARG_SOURCE}" ${ARG_DEPENDS} "${PROJECT_SOURCE_DIR}/cmake/EmbedSpv.cmake"
        COMMENT "Compiling CyNRC Slang shader ${ARG_NAME} (${ARG_ENTRY}) -> SPIR-V"
        VERBATIM
    )
endfunction()
