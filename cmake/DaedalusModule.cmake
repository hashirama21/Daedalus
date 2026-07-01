# cmake/DaedalusModule.cmake
# Usage:
#   daedalus_module(
#     NAME     core
#     SOURCES  foo.cpp bar.cpp
#     DEPS     fmt::fmt spdlog::spdlog
#   )

macro(daedalus_module)
  cmake_parse_arguments(MOD "" "NAME" "SOURCES;DEPS;PUBLIC_DEPS" ${ARGN})

  set(_target "daedalus_${MOD_NAME}")
  set(_alias  "daedalus::${MOD_NAME}")

  add_library(${_target} STATIC ${MOD_SOURCES})
  add_library(${_alias} ALIAS ${_target})

  target_include_directories(${_target}
    PUBLIC
      "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
      "$<INSTALL_INTERFACE:include>"
  )

  target_link_libraries(${_target}
    PUBLIC
      daedalus::compiler_flags
      ${MOD_PUBLIC_DEPS}
    PRIVATE
      ${MOD_DEPS}
  )

  set_target_properties(${_target} PROPERTIES
    OUTPUT_NAME   "daedalus_${MOD_NAME}"
    POSITION_INDEPENDENT_CODE ON
  )
endmacro()
