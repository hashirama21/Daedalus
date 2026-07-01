// benchmarks/bench_memory_planner.cpp
// Benchmark: how fast is the memory planner on large graphs?

#include "daedalus/graph/graph.hpp"
#include "daedalus/memory/planner.hpp"
#include <benchmark/benchmark.h>

static std::unique_ptr<daedalus::graph::Graph> make_chain(int depth) {
    using namespace daedalus::graph;
    using namespace daedalus::core;
    auto g = std::make_unique<Graph>("bench_chain");

    auto mk = [&](int i) -> Value* {
        auto* v = g->create_value("v" + std::to_string(i));
        v->set_type({DataType::Float32, DataType::Float32, Shape{{1024}}, Layout::Linear});
        return v;
    };

    auto* prev = mk(0);
    g->add_input(prev);
    for (int i = 1; i <= depth; ++i) {
        auto* out = mk(i);
        auto* n   = g->create_node(OpCode::Relu, "r" + std::to_string(i));
        n->add_input(prev); prev->add_consumer(n);
        n->add_output(out); out->set_producer(n);
        prev = out;
    }
    g->add_output(prev);
    return g;
}

static void BM_MemoryPlanner_100Nodes(benchmark::State& state) {
    auto g = make_chain(100);
    daedalus::memory::MemoryPlanner planner;
    for (auto _ : state) {
        auto plan = planner.plan(*g);
        benchmark::DoNotOptimize(plan);
    }
}
BENCHMARK(BM_MemoryPlanner_100Nodes);

static void BM_MemoryPlanner_500Nodes(benchmark::State& state) {
    auto g = make_chain(500);
    daedalus::memory::MemoryPlanner planner;
    for (auto _ : state) {
        auto plan = planner.plan(*g);
        benchmark::DoNotOptimize(plan);
    }
}
BENCHMARK(BM_MemoryPlanner_500Nodes);

BENCHMARK_MAIN();
