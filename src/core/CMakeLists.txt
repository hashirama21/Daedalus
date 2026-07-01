include(DaedalusModule)
daedalus_module(
  NAME core
  SOURCES
    # Core is header-only — the .cpp is a placeholder for future additions.
    core.cpp
  PUBLIC_DEPS
    spdlog::spdlog
    fmt::fmt
)
