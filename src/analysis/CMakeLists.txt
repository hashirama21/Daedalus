include(DaedalusModule)
daedalus_module(
  NAME analysis
  SOURCES analysis.cpp
  PUBLIC_DEPS daedalus::graph
)
