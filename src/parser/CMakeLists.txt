include(DaedalusModule)
daedalus_module(
  NAME parser
  SOURCES onnx_parser.cpp
  PUBLIC_DEPS daedalus::graph
)
