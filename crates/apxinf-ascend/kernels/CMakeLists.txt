cmake_minimum_required(VERSION 3.16)
project(apxinf_ascend_kernels LANGUAGES CXX)

set(SOC_VERSION Ascend910B4-1)
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake")
include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")

ascendc_library(apxinf_ascend_kernels STATIC
    action_qkv.cpp action_qkv_rope.cpp prefix_qkv_rope.cpp ada_gate_residual_rms_norm.cpp geglu.cpp prefix_down.cpp prefix_gate_up.cpp
    prefix_gate_up_packed.cpp prefix_add_rms_norm_zn.cpp prefix_gate_up_geglu.cpp prefix_pair_gate_up.cpp prefix_geglu_packed.cpp prefix_down_packed.cpp
    action_down_nz.cpp action_geglu_nz.cpp action_gate_up_packed.cpp action_scaled_softmax.cpp action_aligned_softmax.cpp action_reserve_aligned_kv.cpp
    vision_bias_gelu.cpp vision_fc1_gelu.cpp vision_fc2_nz.cpp vision_qkv_bias.cpp)

ascendc_include_directories(apxinf_ascend_kernels PRIVATE
    "${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc/common/catlass/include")
