// examples/03_memory_planning.cpp
// Demonstrates the memory planner: shows how buffer reuse reduces peak memory.

#include "daedalus/graph/graph.hpp"
#include "daedalus/memory/planner.hpp"
#include "daedalus/memory/arena.hpp"
#include "daedalus/core/logger.hpp"

#include <iostream>

int main() {
    using namespace daedalus;
    using namespace daedalus::graph;

    DAEDALUS_LOG_INFO("=== Example 03: Memory Planning ===");

    // Build a depth-6 chain: input → Relu → Relu → ... → output
    // In a chain, only 2 tensors are live at any time.
    constexpr int DEPTH = 6;
    constexpr int ELEMS = 1024;

    auto g = std::make_unique<Graph>("relu_chain");

    auto mk = [&](const char* nm) -> Value* {
        auto* v = g->create_value(nm);
        v->set_type({core::DataType::Float32, core::DataType::Float32,
                     core::Shape{{ELEMS}}, core::Layout::Linear});
        return v;
    };

    auto* prev = mk("input");
    g->add_input(prev);

    for (int i = 0; i < DEPTH; ++i) {
        auto name = "v" + std::to_string(i);
        auto* out = mk(name.c_str());
        auto* n   = g->create_node(OpCode::Relu, "relu" + std::to_string(i));
        n->add_input(prev); prev->add_consumer(n);
        n->add_output(out); out->set_producer(n);
        prev = out;
    }
    g->add_output(prev);

    const std::size_t naive_bytes = static_cast<std::size_t>(DEPTH + 1) * ELEMS * sizeof(float);
    std::cout << "Naive allocation would need: " << naive_bytes << " bytes\n";

    memory::MemoryPlanner planner;
    auto plan = planner.plan(*g);
    if (!plan.is_ok()) {
        DAEDALUS_LOG_ERROR("Planner error: {}", plan.status().message());
        return 1;
    }

    std::cout << "Planned allocation:          " << plan.value().total_bytes << " bytes\n";
    std::cout << "Reduction:                   "
              << (100.0 * (1.0 - static_cast<double>(plan.value().total_bytes) / naive_bytes))
              << "%\n\n";

    std::cout << "Buffer assignments:\n";
    for (auto& alloc : plan.value().allocations) {
        std::cout << "  value_id=" << alloc.value_id
                  << "  slot=" << alloc.slot
                  << "  offset=" << alloc.offset
                  << "  size=" << alloc.size << " bytes\n";
    }

    // Demonstrate the arena
    memory::ArenaAllocator arena{plan.value().total_bytes + 64};
    std::cout << "\nArena capacity: " << arena.capacity() << " bytes\n";
    std::cout << "Arena used after reset: " << arena.used() << " bytes\n";

    return 0;
}
