cmake_minimum_required(VERSION 3.25)

project(
  Daedalus
  VERSION 0.1.0
  DESCRIPTION "AI Inference Compiler Engine"
  LANGUAGES CXX
)

# ─── C++ standard ─────────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ─── Build type default ───────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Build type" FORCE)
endif()

# ─── CMake modules ────────────────────────────────────────────────────────────
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(DaedalusOptions)
include(DaedalusCompilerFlags)
include(DaedalusDependencies)
include(DaedalusModule)

# ─── Output directories ───────────────────────────────────────────────────────
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# (No global include_directories — each module uses target_include_directories
#  via DaedalusModule, and consumers inherit includes transitively.)

# ─── Sub-libraries ────────────────────────────────────────────────────────────
add_subdirectory(src/core)
add_subdirectory(src/graph)
add_subdirectory(src/parser)
add_subdirectory(src/analysis)
add_subdirectory(src/optimizer)
add_subdirectory(src/memory)
add_subdirectory(src/scheduler)
add_subdirectory(src/cpu)
add_subdirectory(src/runtime)
add_subdirectory(src/profiler)

# ─── Umbrella INTERFACE library ───────────────────────────────────────────────
add_library(daedalus INTERFACE)
target_link_libraries(daedalus
  INTERFACE
    daedalus::core
    daedalus::graph
    daedalus::parser
    daedalus::analysis
    daedalus::optimizer
    daedalus::memory
    daedalus::scheduler
    daedalus::cpu
    daedalus::runtime
    daedalus::profiler
)
add_library(daedalus::daedalus ALIAS daedalus)

# ─── Tools ────────────────────────────────────────────────────────────────────
if(DAEDALUS_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

# ─── Examples ─────────────────────────────────────────────────────────────────
if(DAEDALUS_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

# ─── Tests ────────────────────────────────────────────────────────────────────
if(DAEDALUS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# ─── Benchmarks ───────────────────────────────────────────────────────────────
if(DAEDALUS_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

# ─── Install ──────────────────────────────────────────────────────────────────
include(GNUInstallDirs)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
