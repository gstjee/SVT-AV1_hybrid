#!/usr/bin/cmake -P
# cmake -P Build/pgohelper.cmake $PWD/Build $PWD/objective-2-fast::$PWD/objective-1-fast $PWD/Bin/Release/SvtAv1EncApp

if(CMAKE_ARGC LESS 6)
    message(
        FATAL_ERROR
            "Usage: cmake -P ${CMAKE_ARGV2} build_dir /path/to/videofiles::additional_paths /path/to/SvtAv1EncApp"
    )
endif()

set(BUILD_DIRECTORY "${CMAKE_ARGV3}")
set(VIDEO_DIRECTORY "${CMAKE_ARGV4}")
set(SvtAv1EncApp "${CMAKE_ARGV5}")

if(NOT EXISTS ${SvtAv1EncApp})
    message(
        FATAL_ERROR
            "Can't run pgo if the binaries don't exist. Looked at ${SvtAv1EncApp}"
    )
endif()

# Delete any existing Clang profiling data.

file(GLOB OLD_FILES
    "${BUILD_DIRECTORY}/*.profraw"
    "${BUILD_DIRECTORY}/*.profdata"
)
if(OLD_FILES)
    file(REMOVE ${OLD_FILES})
endif()

unset(videofiles)
string(REPLACE "::" ";" VIDEO_DIRECTORY "${VIDEO_DIRECTORY}")

foreach(dir IN LISTS VIDEO_DIRECTORY)
    file(GLOB videofile ${dir}/*.y4m)
    list(APPEND videofiles ${videofile})
endforeach()

if(NOT videofiles)
    message(FATAL_ERROR "No .y4m files found for PGO training in: ${VIDEO_DIRECTORY}")
endif()

function(run_pgo_pass label)
    set(ENCODING_COMMAND ${SvtAv1EncApp} ${ARGN})
    list(JOIN ENCODING_COMMAND " " ENCODING_COMMAND_STR)
    message(STATUS "Running PGO pass [${label}]: ${ENCODING_COMMAND_STR}")
    execute_process(COMMAND ${ENCODING_COMMAND} RESULT_VARIABLE PGO_RC)
    if(NOT "${PGO_RC}" STREQUAL "0")
        message(
            FATAL_ERROR
                "PGO pass [${label}] failed (exit code ${PGO_RC}): ${ENCODING_COMMAND_STR}"
        )
    endif()
endfunction()

foreach(video IN LISTS videofiles)
    get_filename_component(videoname "${video}" NAME_WE)

    # Targeted 10-bit Preset 5 PGO coverage (CRF 32/34/36 with all 4 hybrid flags ON).
    foreach(crf 32 34 36)
        run_pgo_pass("10b-p5-crf${crf}"
            -i "${video}" -b "${BUILD_DIRECTORY}/${videoname}_10b_p5_crf${crf}.ivf"
            --preset 5 --crf "${crf}" --output-depth 10
            --enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1
            --no-progress 1
        )
    endforeach()
endforeach()
