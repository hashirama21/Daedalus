include(DaedalusModule)
daedalus_module(
  NAME scheduler
  SOURCES
    scheduler.cpp
  PUBLIC_DEPS
    daedalus::graph
)
