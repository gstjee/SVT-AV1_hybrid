# Vulkan Compute Hybrid Offload (SVT-AV1)

find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)

function(vk_compile_shader SHADER_NAME VAR_NAME OUT_HDR)
    set(SRC ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER_NAME})
    set(DST ${CMAKE_CURRENT_BINARY_DIR}/${OUT_HDR})
    add_custom_command(
        OUTPUT ${DST}
        COMMAND ${GLSLANG_VALIDATOR} -V --target-env vulkan1.3 --vn ${VAR_NAME} -o ${DST} ${SRC}
        DEPENDS ${SRC}
        COMMENT "Compiling Vulkan compute shader ${SHADER_NAME} -> ${OUT_HDR}"
        VERBATIM
    )
    set(${OUT_HDR}_PATH ${DST} PARENT_SCOPE)
endfunction()

vk_compile_shader(cdef_dir.comp cdef_dir_spv cdef_dir_spv.h)
vk_compile_shader(cdef_mse.comp cdef_mse_spv cdef_mse_spv.h)
vk_compile_shader(mctf_subpel.comp mctf_subpel_spv mctf_subpel_spv.h)
vk_compile_shader(mctf_subpel16.comp mctf_subpel16_spv mctf_subpel16_spv.h)
vk_compile_shader(mctf_sharp_err32.comp mctf_sharp_err32_spv mctf_sharp_err32_spv.h)
vk_compile_shader(mctf_mc_filt.comp mctf_mc_filt_spv mctf_mc_filt_spv.h)
vk_compile_shader(tpl_src_search.comp tpl_src_search_spv tpl_src_search_spv.h)
vk_compile_shader(pa_sea_planes.comp pa_sea_planes_spv pa_sea_planes_spv.h)
vk_compile_shader(pa_downsample.comp pa_downsample_spv pa_downsample_spv.h)
vk_compile_shader(hme_l0_search.comp hme_l0_search_spv hme_l0_search_spv.h)

add_library(VULKAN_HYBRID OBJECT
    vk_hybrid_core.c
    vk_hybrid_cdef.c
    vk_hybrid_mctf.c
    vk_hybrid_tpl.c
    vk_hybrid_pa.c
    vk_hybrid_me.c
    vk_hybrid.h
    vk_hybrid_internal.h
    ${cdef_dir_spv.h_PATH}
    ${cdef_mse_spv.h_PATH}
    ${mctf_subpel_spv.h_PATH}
    ${mctf_subpel16_spv.h_PATH}
    ${mctf_sharp_err32_spv.h_PATH}
    ${mctf_mc_filt_spv.h_PATH}
    ${tpl_src_search_spv.h_PATH}
    ${pa_sea_planes_spv.h_PATH}
    ${pa_downsample_spv.h_PATH}
    ${hme_l0_search_spv.h_PATH}
)

target_include_directories(VULKAN_HYBRID PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
    ${Vulkan_INCLUDE_DIRS}
)
target_compile_definitions(VULKAN_HYBRID PRIVATE SVT_AV1_HAVE_VULKAN=1)
