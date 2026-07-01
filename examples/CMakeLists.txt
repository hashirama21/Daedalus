function(daedalus_example name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE daedalus::daedalus)
endfunction()

daedalus_example(01_build_graph)
daedalus_example(02_run_optimizer)
daedalus_example(03_memory_planning)
daedalus_example(04_full_inference)
