include(DaedalusModule)
daedalus_module(
  NAME runtime
  SOURCES session.cpp
  PUBLIC_DEPS
    daedalus::graph
    daedalus::parser
    daedalus::analysis
    daedalus::optimizer
    daedalus::memory
    daedalus::scheduler
    daedalus::cpu
    daedalus::profiler
)
