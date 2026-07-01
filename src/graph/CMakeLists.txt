include(DaedalusModule)
daedalus_module(
  NAME graph
  SOURCES
    graph.cpp
  PUBLIC_DEPS
    daedalus::core
)
