include(GoogleTest)

function(daedalus_test name)
  add_executable(${name} unit/${name}.cpp)
  target_link_libraries(${name}
    PRIVATE
      daedalus::daedalus
      GTest::gtest_main
      GTest::gmock
  )
  # Generous timeout: first-launch discovery can be slowed by AV scanning.
  gtest_discover_tests(${name} DISCOVERY_TIMEOUT 60)
endfunction()

daedalus_test(test_shape)
daedalus_test(test_status)
daedalus_test(test_graph)
daedalus_test(test_memory_planner)
daedalus_test(test_scheduler)
daedalus_test(test_optimizer_passes)
daedalus_test(test_analysis)
daedalus_test(test_cpu_kernels)
if(DAEDALUS_ENABLE_SIMD)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-mavx2" _HAVE_AVX2_TEST)
  if(_HAVE_AVX2_TEST)
    target_compile_options(test_cpu_kernels PRIVATE -mavx2 -mfma)
  endif()
endif()
daedalus_test(test_parser)

add_executable(test_e2e_pipeline integration/test_e2e_pipeline.cpp)
target_link_libraries(test_e2e_pipeline PRIVATE daedalus::daedalus GTest::gtest_main)
gtest_discover_tests(test_e2e_pipeline DISCOVERY_TIMEOUT 60)
