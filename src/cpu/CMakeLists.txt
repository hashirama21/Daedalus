include(DaedalusModule)
daedalus_module(
  NAME cpu
  SOURCES backend.cpp
  PUBLIC_DEPS
    daedalus::graph
    daedalus::scheduler
    daedalus::memory
)

# SIMD: always enable AVX2 for the CPU library (kernels require it when available).
if(DAEDALUS_ENABLE_SIMD)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-mavx2" _HAVE_AVX2)
  if(_HAVE_AVX2)
    target_compile_options(daedalus_cpu PRIVATE -mavx2 -mfma)
  endif()
endif()

if(OpenMP_CXX_FOUND AND DAEDALUS_ENABLE_OPENMP)
  target_link_libraries(daedalus_cpu PUBLIC OpenMP::OpenMP_CXX)
endif()
