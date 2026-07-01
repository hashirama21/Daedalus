# cmake/DaedalusDependencies.cmake

include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

# ─── {fmt} ───────────────────────────────────────────────────────────────────
FetchContent_Declare(
  fmt
  GIT_REPOSITORY https://github.com/fmtlib/fmt.git
  GIT_TAG        10.2.1
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(fmt)

# ─── spdlog ──────────────────────────────────────────────────────────────────
FetchContent_Declare(
  spdlog
  GIT_REPOSITORY https://github.com/gabime/spdlog.git
  GIT_TAG        v1.13.0
  GIT_SHALLOW    TRUE
)
set(SPDLOG_FMT_EXTERNAL ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(spdlog)

# ─── GoogleTest ──────────────────────────────────────────────────────────────
if(DAEDALUS_BUILD_TESTS)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
    GIT_SHALLOW    TRUE
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

# ─── Google Benchmark ────────────────────────────────────────────────────────
if(DAEDALUS_BUILD_BENCHMARKS)
  FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG        v1.8.3
    GIT_SHALLOW    TRUE
  )
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)
endif()

# ─── nlohmann/json (for serialisation / config) ──────────────────────────────
FetchContent_Declare(
  nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG        v3.11.3
  GIT_SHALLOW    TRUE
)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(nlohmann_json)

# ─── OpenMP ──────────────────────────────────────────────────────────────────
if(DAEDALUS_ENABLE_OPENMP)
  find_package(OpenMP QUIET)
  if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found: ${OpenMP_CXX_VERSION}")
  else()
    message(WARNING "OpenMP not found — parallel CPU backend will be single-threaded")
  endif()
endif()

# ─── CUDA (optional) ─────────────────────────────────────────────────────────
if(DAEDALUS_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 17)
  message(STATUS "CUDA toolkit: ${CUDAToolkit_VERSION}")
endif()

# ─── Vulkan (optional) ───────────────────────────────────────────────────────
if(DAEDALUS_ENABLE_VULKAN)
  find_package(Vulkan REQUIRED)
  message(STATUS "Vulkan: ${Vulkan_VERSION}")
endif()
