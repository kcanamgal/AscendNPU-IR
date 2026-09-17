# AscendC Reg API headers are provided by CANN, never by the Python caller.
find_path(NZ_SOFTMAX_TIKCFW kernel_operator.h
  HINTS "$ENV{ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw"
        "$ENV{ASCEND_HOME_PATH}/tikcpp/tikcfw"
        "$ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/tikcfw"
  PATH_SUFFIXES interface)
if(NOT NZ_SOFTMAX_TIKCFW)
  message(FATAL_ERROR "online_softmax_nz requires CANN AscendC headers (ASCEND_HOME_PATH)")
endif()
set(NZ_SOFTMAX_TIKCFW_ROOT "${NZ_SOFTMAX_TIKCFW}")
if(NOT EXISTS "${NZ_SOFTMAX_TIKCFW_ROOT}/interface")
  get_filename_component(NZ_SOFTMAX_TIKCFW_ROOT "${NZ_SOFTMAX_TIKCFW_ROOT}" DIRECTORY)
endif()
set(BISHENGIR_TEMPLATE_EXTRA_INCLUDE_DIRS
  "${NZ_SOFTMAX_TIKCFW_ROOT}"
  "${NZ_SOFTMAX_TIKCFW_ROOT}/include"
  "${NZ_SOFTMAX_TIKCFW_ROOT}/interface"
  "${NZ_SOFTMAX_TIKCFW_ROOT}/impl")
compile_cpp_to_bc("aiv" "Ascend910D")
