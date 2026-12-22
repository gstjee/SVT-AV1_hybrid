# Vulkan Compute Hybrid Offload (SVT-AV1)

find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)

function(vk_compile_shader SHADER_NAME VAR_NAME OUT_HDR)
    set(SRC ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER_NAME})
    set(DST ${CMAKE_CURRENT_BINARY_DIR}/${OUT_HDR})
    add_custom_command(
        OUTPUT ${DST}
        COMMAND ${GLSLANG_VALIDATOR} -V --target-env vulkan1.2 --vn ${VAR_NAME} -o ${DST} ${SRC}
        DEPENDS ${SRC}
        COMMENT "Compiling Vulkan compute shader ${SHADER_NAME} -> ${OUT_HDR}"
        VERBATIM
    )
    set(${OUT_HDR}_PATH ${DST} PARENT_SCOPE)
endfunction()

vk_compile_shader(cdef_dir.comp cdef_dir_spv cdef_dir_spv.h)
vk_compile_shader(cdef_mse.comp cdef_mse_spv cdef_mse_spv.h)

add_library(VULKAN_HYBRID OBJECT
    vk_hybrid_core.c
    vk_hybrid_cdef.c
    vk_hybrid.h
    vk_hybrid_internal.h
    ${cdef_dir_spv.h_PATH}
    ${cdef_mse_spv.h_PATH}
)

target_include_directories(VULKAN_HYBRID PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
    ${Vulkan_INCLUDE_DIRS}
)
target_compile_definitions(VULKAN_HYBRID PRIVATE SVT_AV1_HAVE_VULKAN=1)
