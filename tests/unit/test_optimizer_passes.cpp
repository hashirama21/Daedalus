// tests/unit/test_optimizer_passes.cpp

#include "daedalus/graph/graph.hpp"
#include "daedalus/optimizer/passes/dead_node_elimination.hpp"
#include "daedalus/optimizer/pipeline.hpp"
#include <gtest/gtest.h>

using namespace daedalus;
using namespace daedalus::graph;
using namespace daedalus::optimizer;

// Build:  Input → Add → (disconnected) Relu
//                     → Output
static std::unique_ptr<Graph> graph_with_dead_relu() {
    auto g = std::make_unique<Graph>("dead_test");

    auto* x       = g->create_value("x");
    auto* w       = g->create_value("w");
    auto* add_out = g->create_value("add_out");
    auto* dead_v  = g->create_value("dead_v");

    x->set_type({core::DataType::Float32, core::DataType::Float32, core::Shape{4}, core::Layout::Linear});
    w->set_type(x->type());
    add_out->set_type(x->type());
    dead_v->set_type(x->type());

    g->add_input(x);
    g->add_input(w);

    auto* add_node = g->create_node(OpCode::Add, "add0");
    add_node->add_input(x); add_node->add_input(w);
    add_node->add_output(add_out);
    add_out->set_producer(add_node);
    x->add_consumer(add_node);
    w->add_consumer(add_node);

    // Dead node: relu with no consumer that reaches an output
    auto* relu_node = g->create_node(OpCode::Relu, "dead_relu");
    relu_node->add_input(add_out);
    relu_node->add_output(dead_v);
    dead_v->set_producer(relu_node);
    add_out->add_consumer(relu_node);

    g->add_output(add_out);  // add_out is the graph output, NOT dead_v
    return g;
}

TEST(DeadNodeEliminationPass, RemovesDeadRelu) {
    auto g = graph_with_dead_relu();
    ASSERT_EQ(g->num_nodes(), 2);  // Add + Relu

    passes::DeadNodeEliminationPass pass;
    auto result = pass.run(*g);
    ASSERT_TRUE(result.is_ok());
    EXPECT_TRUE(result.value().changed);
    EXPECT_EQ(result.value().nodes_removed, 1);

    g->compact();
    EXPECT_EQ(g->num_nodes(), 1);  // only Add remains
    auto topo_r = g->topological_order();
    ASSERT_TRUE(topo_r.is_ok());
    EXPECT_EQ(topo_r.value()[0]->op(), OpCode::Add);
}

TEST(PassPipeline, RunsAllPasses) {
    auto g = graph_with_dead_relu();

    PassPipeline pipeline("test");
    pipeline.add<passes::DeadNodeEliminationPass>();

    auto stats = pipeline.run_once(*g);
    ASSERT_TRUE(stats.is_ok());
    EXPECT_EQ(stats.value().passes.size(), 1);
    EXPECT_EQ(stats.value().passes[0].name, "DeadNodeElimination");
    EXPECT_EQ(stats.value().passes[0].nodes_removed, 1);
}

TEST(PassPipeline, RunToFixpoint_ConvergesQuickly) {
    auto g = graph_with_dead_relu();

    PassPipeline pipeline("fixpoint");
    pipeline.add<passes::DeadNodeEliminationPass>();

    auto stats = pipeline.run_to_fixpoint(*g, 5);
    ASSERT_TRUE(stats.is_ok());
    // After one iteration there's nothing more to eliminate → should stop at 2
    EXPECT_LE(stats.value().iterations, 2);
}
