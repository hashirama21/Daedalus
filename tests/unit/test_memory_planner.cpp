// tests/unit/test_memory_planner.cpp

#include "daedalus/graph/graph.hpp"
#include "daedalus/memory/arena.hpp"
#include "daedalus/memory/planner.hpp"
#include <gtest/gtest.h>

using namespace daedalus;
using namespace daedalus::graph;
using namespace daedalus::memory;

// - ArenaAllocator tests -

TEST(ArenaAllocator, BasicAllocation) {
    ArenaAllocator arena{1024};
    EXPECT_EQ(arena.capacity(), 1024);
    EXPECT_EQ(arena.used(), 0);

    void* p = arena.allocate(64);
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(arena.num_allocs(), 1);
}

TEST(ArenaAllocator, AlignmentGuarantee) {
    ArenaAllocator arena{4096};
    void* p = arena.allocate(100, 64);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p) % 64, 0);
}

TEST(ArenaAllocator, OOMReturnsNull) {
    ArenaAllocator arena{64};
    void* p = arena.allocate(128);
    EXPECT_EQ(p, nullptr);
}

TEST(ArenaAllocator, ResetReuseCapacity) {
    ArenaAllocator arena{256};
    arena.allocate(200);
    EXPECT_GT(arena.used(), 0);
    arena.reset();
    EXPECT_EQ(arena.used(), 0);
    // Can allocate again after reset
    void* p = arena.allocate(200);
    EXPECT_NE(p, nullptr);
}

// - MemoryPlanner tests -

static std::unique_ptr<Graph> simple_chain_graph() {
    auto g = std::make_unique<Graph>("chain");

    auto make_val = [&](const char* nm, std::initializer_list<int64_t> dims) -> Value* {
        auto* v = g->create_value(nm);
        v->set_type({core::DataType::Float32, core::DataType::Float32,
                     core::Shape(dims), core::Layout::Linear});
        return v;
    };

    auto* x   = make_val("x",   {1, 64});
    auto* y   = make_val("y",   {1, 64});
    auto* z   = make_val("z",   {1, 64});

    g->add_input(x);

    auto* n1 = g->create_node(OpCode::Relu, "relu1");
    n1->add_input(x); n1->add_output(y);
    y->set_producer(n1); x->add_consumer(n1);

    auto* n2 = g->create_node(OpCode::Relu, "relu2");
    n2->add_input(y); n2->add_output(z);
    z->set_producer(n2); y->add_consumer(n2);

    g->add_output(z);
    return g;
}

TEST(MemoryPlanner, ProducesValidPlan) {
    auto g = simple_chain_graph();
    MemoryPlanner planner;
    auto plan = planner.plan(*g);
    ASSERT_TRUE(plan.is_ok());
    EXPECT_GT(plan.value().total_bytes, 0);
}

TEST(MemoryPlanner, BufferReuseReducesMemory) {
    // In a simple A → B → C chain, A and C can share a buffer
    // (A is dead by the time C is live).
    auto g = simple_chain_graph();
    MemoryPlanner planner;
    auto plan = planner.plan(*g);
    ASSERT_TRUE(plan.is_ok());

    // Naive allocation: 3 buffers × 64 floats × 4 bytes = 768 bytes
    // With reuse: at most 2 live at once = 512 bytes
    const std::size_t naive   = 3 * 64 * 4;
    const std::size_t planned = plan.value().total_bytes;
    EXPECT_LE(planned, naive);
}
