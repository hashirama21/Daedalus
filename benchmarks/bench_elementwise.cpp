// benchmarks/bench_elementwise.cpp
// Micro-benchmarks for elementwise CPU kernels (Add, Relu).

#include "daedalus/cpu/kernels/elementwise.hpp"
#include "daedalus/graph/graph.hpp"
#include "daedalus/memory/arena.hpp"

#include <benchmark/benchmark.h>
#include <vector>
#include <numeric>

// Helper: build a minimal Node with a known output shape.
static std::unique_ptr<daedalus::graph::Graph> g_bench;
static daedalus::graph::Node* g_node = nullptr;

static void setup_graph(std::size_t n) {
    using namespace daedalus::graph;
    using namespace daedalus::core;
    g_bench = std::make_unique<Graph>("bench");
    auto* v = g_bench->create_value("out");
    v->set_type({DataType::Float32, DataType::Float32,
                 Shape{{static_cast<int64_t>(n)}}, Layout::Linear});
    g_node = g_bench->create_node(OpCode::Relu, "relu");
    g_node->add_output(v); v->set_producer(g_node);
}

static void BM_Relu_1M(benchmark::State& state) {
    constexpr std::size_t N = 1 << 20;
    setup_graph(N);

    std::vector<float> src(N, -1.0f), dst(N, 0.0f);
    std::iota(src.begin(), src.end(), -static_cast<float>(N / 2));

    daedalus::memory::ArenaAllocator arena{N * sizeof(float)};
    daedalus::cpu::kernels::ReluKernel kernel;

    const void* in_ptr  = src.data();
    void*       out_ptr = dst.data();

    daedalus::cpu::KernelContext ctx{
        .inputs      = std::span<const void* const>(&in_ptr, 1),
        .outputs     = std::span<void* const>(&out_ptr, 1),
        .node        = g_node,
        .arena       = &arena,
        .num_threads = 1,
    };

    for (auto _ : state) {
        kernel.execute(ctx);
        benchmark::DoNotOptimize(dst.data());
    }
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) * N);
    state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * N * sizeof(float));
}

BENCHMARK(BM_Relu_1M)->Unit(benchmark::kMicrosecond);

BENCHMARK_MAIN();
