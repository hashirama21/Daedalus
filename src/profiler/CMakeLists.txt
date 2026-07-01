include(DaedalusModule)
daedalus_module(
  NAME profiler
  SOURCES
    profiler.cpp
  PUBLIC_DEPS
    daedalus::core
)
