include(DaedalusModule)
daedalus_module(
  NAME memory
  SOURCES
    planner.cpp
  PUBLIC_DEPS
    daedalus::graph
)
