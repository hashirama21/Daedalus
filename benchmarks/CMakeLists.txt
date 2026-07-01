function(daedalus_benchmark name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE daedalus::daedalus benchmark::benchmark benchmark::benchmark_main)
endfunction()

daedalus_benchmark(bench_elementwise)
daedalus_benchmark(bench_memory_planner)
