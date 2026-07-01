// tests/unit/test_scheduler.cpp

#include "daedalus/graph/graph.hpp"
#include "daedalus/scheduler/scheduler.hpp"
#include <gtest/gtest.h>

using namespace daedalus;
using namespace daedalus::graph;
using namespace daedalus::scheduler;

static std::unique_ptr<Graph> forked_graph() {
    auto g = std::make_unique<Graph>("fork");
    auto mk = [&](const char* nm) {
        auto* v = g->create_value(nm);
        v->set_type({core::DataType::Float32, core::DataType::Float32,
                     core::Shape{1, 4}, core::Layout::Linear});
        return v;
    };
    auto* x = mk("x"); auto* w = mk("w"); auto* s = mk("s");
    auto* a = mk("a"); auto* b = mk("b");
    g->add_input(x); g->add_input(w);

    auto* add = g->create_node(OpCode::Add, "add");
    add->add_input(x); add->add_input(w); add->add_output(s);
    s->set_producer(add); x->add_consumer(add); w->add_consumer(add);

    auto* relu = g->create_node(OpCode::Relu, "relu");
    relu->add_input(s); relu->add_output(a);
    a->set_producer(relu); s->add_consumer(relu);

    auto* sig = g->create_node(OpCode::Sigmoid, "sigmoid");
    sig->add_input(s); sig->add_output(b);
    b->set_producer(sig); s->add_consumer(sig);

    g->add_output(a); g->add_output(b);
    return g;
}

TEST(TopologicalScheduler, ProducesCorrectOrder) {
    auto g = forked_graph();
    TopologicalScheduler sched;
    auto plan = sched.schedule(*g);
    ASSERT_TRUE(plan.is_ok());
    EXPECT_EQ(plan.value().steps.size(), 3);
    // Add must come first
    EXPECT_EQ(plan.value().steps[0].node->op(), OpCode::Add);
}

TEST(TopologicalScheduler, SingleStream) {
    auto g = forked_graph();
    TopologicalScheduler sched;
    auto plan = sched.schedule(*g);
    ASSERT_TRUE(plan.is_ok());
    EXPECT_EQ(plan.value().num_streams, 1);
    for (auto& s : plan.value().steps) EXPECT_EQ(s.stream_id, 0);
}

TEST(ParallelScheduler, AssignsMultipleStreams) {
    auto g = forked_graph();
    ParallelScheduler sched{2};
    auto plan = sched.schedule(*g);
    ASSERT_TRUE(plan.is_ok());
    EXPECT_EQ(plan.value().num_streams, 2);

    // Add is at level 0 → stream 0. Relu and Sigmoid at level 1 → stream 1.
    // Both will be on stream 1 (level 1 % 2 = 1). That's still valid scheduling.
    auto& steps = plan.value().steps;
    ASSERT_EQ(steps.size(), 3);

    uint32_t add_stream = UINT32_MAX;
    for (auto& s : steps) if (s.node->op() == OpCode::Add) add_stream = s.stream_id;
    EXPECT_EQ(add_stream, 0u);  // Add is at level 0

    // Relu and Sigmoid are at level 1 - different from Add's stream
    for (auto& s : steps) {
        if (s.node->op() == OpCode::Relu || s.node->op() == OpCode::Sigmoid)
            EXPECT_NE(s.stream_id, add_stream);
    }
}
