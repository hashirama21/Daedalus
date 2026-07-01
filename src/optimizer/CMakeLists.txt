include(DaedalusModule)
daedalus_module(
  NAME optimizer
  SOURCES
    optimizer.cpp
  PUBLIC_DEPS
    daedalus::graph
)
