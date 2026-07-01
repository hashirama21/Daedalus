# cmake/DaedalusCompilerFlags.cmake

add_library(daedalus_compiler_flags INTERFACE)
add_library(daedalus::compiler_flags ALIAS daedalus_compiler_flags)

# ─── Common warnings ─────────────────────────────────────────────────────────
target_compile_options(daedalus_compiler_flags INTERFACE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:
    -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor
    -Wold-style-cast -Wcast-align -Woverloaded-virtual
    -Wconversion -Wsign-conversion -Wnull-dereference
    -Wdouble-promotion -Wformat=2 -Wimplicit-fallthrough
  >
  $<$<CXX_COMPILER_ID:MSVC>:
    /W4 /WX /permissive- /w14640
  >
)

# ─── Debug flags ─────────────────────────────────────────────────────────────
target_compile_options(daedalus_compiler_flags INTERFACE
  $<$<AND:$<CXX_COMPILER_ID:GNU,Clang,AppleClang>,$<CONFIG:Debug>>:
    -O0 -g3 -fno-omit-frame-pointer
  >
)

# ─── Release flags ───────────────────────────────────────────────────────────
target_compile_options(daedalus_compiler_flags INTERFACE
  $<$<AND:$<CXX_COMPILER_ID:GNU,Clang,AppleClang>,$<CONFIG:Release>>:
    -O3 -DNDEBUG -march=native -funroll-loops
  >
)

# ─── SIMD ────────────────────────────────────────────────────────────────────
if(DAEDALUS_ENABLE_SIMD)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-mavx2"    COMPILER_SUPPORTS_AVX2)
  check_cxx_compiler_flag("-mavx512f" COMPILER_SUPPORTS_AVX512)

  if(COMPILER_SUPPORTS_AVX2)
    target_compile_options(daedalus_compiler_flags INTERFACE
      $<$<CONFIG:Release,RelWithDebInfo>:-mavx2 -mfma>
    )
    target_compile_definitions(daedalus_compiler_flags INTERFACE DAEDALUS_HAVE_AVX2)
  endif()
  if(COMPILER_SUPPORTS_AVX512)
    target_compile_options(daedalus_compiler_flags INTERFACE
      $<$<CONFIG:Release,RelWithDebInfo>:-mavx512f>
    )
    target_compile_definitions(daedalus_compiler_flags INTERFACE DAEDALUS_HAVE_AVX512)
  endif()
endif()

# ─── LTO ─────────────────────────────────────────────────────────────────────
if(DAEDALUS_ENABLE_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT lto_supported OUTPUT lto_error)
  if(lto_supported)
    set_target_properties(daedalus_compiler_flags PROPERTIES
      INTERPROCEDURAL_OPTIMIZATION TRUE
    )
  else()
    message(WARNING "LTO not supported: ${lto_error}")
  endif()
endif()

# ─── Sanitisers ──────────────────────────────────────────────────────────────
if(DAEDALUS_ENABLE_ASAN)
  target_compile_options(daedalus_compiler_flags INTERFACE -fsanitize=address -fno-omit-frame-pointer)
  target_link_options(daedalus_compiler_flags    INTERFACE -fsanitize=address)
endif()
if(DAEDALUS_ENABLE_TSAN)
  target_compile_options(daedalus_compiler_flags INTERFACE -fsanitize=thread)
  target_link_options(daedalus_compiler_flags    INTERFACE -fsanitize=thread)
endif()
if(DAEDALUS_ENABLE_UBSAN)
  target_compile_options(daedalus_compiler_flags INTERFACE -fsanitize=undefined)
  target_link_options(daedalus_compiler_flags    INTERFACE -fsanitize=undefined)
endif()
