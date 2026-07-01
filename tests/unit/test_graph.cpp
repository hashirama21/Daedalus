// tests/unit/test_graph.cpp

#include "daedalus/graph/graph.hpp"
#include <gtest/gtest.h>

using namespace daedalus::graph;
using namespace daedalus::core;

// Helper: build a simple linear graph:  Input → Add → Relu → Output
static std::unique_ptr<Graph> make_linear_graph() {
    auto g = std::make_unique<Graph>("test");

    // Values
    auto* x   = g->create_value("x");
    auto* w   = g->create_value("w");
    auto* add_out  = g->create_value("add_out");
    auto* relu_out = g->create_value("relu_out");

    x->set_type({DataType::Float32, DataType::Float32, Shape{1, 64}, Layout::NHWC});
    w->set_type({DataType::Float32, DataType::Float32, Shape{1, 64}, Layout::NHWC});
    add_out->set_type({DataType::Float32, DataType::Float32, Shape{1, 64}, Layout::NHWC});
    relu_out->set_type({DataType::Float32, DataType::Float32, Shape{1, 64}, Layout::NHWC});

    g->add_input(x);
    g->add_input(w);

    // Add node
    auto* add_node = g->create_node(OpCode::Add, "add0");
    add_node->add_input(x);
    add_node->add_input(w);
    add_node->add_output(add_out);
    add_out->set_producer(add_node);
    x->add_consumer(add_node);
    w->add_consumer(add_node);

    // Relu node
    auto* relu_node = g->create_node(OpCode::Relu, "relu0");
    relu_node->add_input(add_out);
    relu_node->add_output(relu_out);
    relu_out->set_producer(relu_node);
    add_out->add_consumer(relu_node);

    g->add_output(relu_out);
    return g;
}

TEST(Graph, CreateAndInspect) {
    auto g = make_linear_graph();
    EXPECT_EQ(g->num_nodes(), 2);
    EXPECT_EQ(g->inputs().size(), 2);
    EXPECT_EQ(g->outputs().size(), 1);
}

TEST(Graph, TopologicalOrder) {
    auto g = make_linear_graph();
    auto topo_r = g->topological_order();
    ASSERT_TRUE(topo_r.is_ok());
    auto& topo = topo_r.value();
    ASSERT_EQ(topo.size(), 2);
    EXPECT_EQ(topo[0]->op(), OpCode::Add);
    EXPECT_EQ(topo[1]->op(), OpCode::Relu);
}

TEST(Graph, PostOrder) {
    auto g = make_linear_graph();
    std::vector<OpCode> visited;
    g->for_each_node_postorder([&](Node* n) { visited.push_back(n->op()); });
    ASSERT_EQ(visited.size(), 2);
    EXPECT_EQ(visited[0], OpCode::Add);
    EXPECT_EQ(visited[1], OpCode::Relu);
}

TEST(Graph, DeadNodeCompact) {
    auto g = make_linear_graph();
    auto topo_r = g->topological_order();
    ASSERT_TRUE(topo_r.is_ok());
    topo_r.value()[1]->mark_dead();
    g->compact();
    EXPECT_EQ(g->num_nodes(), 1);
}

TEST(Graph, DebugString) {
    auto g = make_linear_graph();
    auto s = g->debug_string();
    EXPECT_NE(s.find("Add"), std::string::npos);
    EXPECT_NE(s.find("Relu"), std::string::npos);
}
