// tests/unit/test_optimizer_passes.cpp

#include "daedalus/graph/graph.hpp"
#include "daedalus/optimizer/passes/constant_folding.hpp"
#include "daedalus/optimizer/passes/dead_node_elimination.hpp"
#include "daedalus/optimizer/pipeline.hpp"
#include "daedalus/cpu/eval.hpp"
#include <gtest/gtest.h>
#include <cstring>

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

namespace {

Value* make_const_tensor(Graph& g, const std::string& name,
                         std::initializer_list<int64_t> dims,
                         std::initializer_list<float> data) {
    auto* v = g.create_value(name);
    v->set_type({core::DataType::Float32, core::DataType::Float32,
                 core::Shape(dims), core::Layout::Linear});
    std::vector<std::byte> bytes(data.size() * sizeof(float));
    std::memcpy(bytes.data(), data.begin(), bytes.size());
    v->set_constant_data(std::move(bytes));
    auto* c = g.create_node(OpCode::Constant, "const_" + name);
    c->add_output(v);
    v->set_producer(c);
    return v;
}

} // namespace

TEST(ConstantFoldingPass, FoldsTensorChainWithEvaluator) {
    auto g = std::make_unique<Graph>("fold");
    auto* c1 = make_const_tensor(*g, "c1", {2, 2}, {1.f, -2.f, 3.f, -4.f});
    auto* c2 = make_const_tensor(*g, "c2", {2, 2}, {1.f, 1.f, 1.f, 1.f});

    auto mk = [&](const char* nm) {
        auto* v = g->create_value(nm);
        v->set_type({core::DataType::Float32, core::DataType::Float32,
                     core::Shape{2, 2}, core::Layout::Linear});
        return v;
    };
    auto* add_out  = mk("add_out");
    auto* relu_out = mk("relu_out");

    auto* add = g->create_node(OpCode::Add, "add");
    add->add_input(c1); add->add_input(c2); add->add_output(add_out);
    add_out->set_producer(add); c1->add_consumer(add); c2->add_consumer(add);

    auto* relu = g->create_node(OpCode::Relu, "relu");
    relu->add_input(add_out); relu->add_output(relu_out);
    relu_out->set_producer(relu); add_out->add_consumer(relu);

    g->add_output(relu_out);

    passes::ConstantFoldingPass pass{
        passes::ConstantFoldingPass::NodeEvaluator{&daedalus::cpu::evaluate_node}};
    auto result = pass.run(*g);
    ASSERT_TRUE(result.is_ok());
    EXPECT_TRUE(result.value().changed);
    EXPECT_EQ(result.value().nodes_removed, 2);  // Add and Relu both fold

    auto* out = g->outputs()[0];
    ASSERT_NE(out->producer(), nullptr);
    EXPECT_EQ(out->producer()->op(), OpCode::Constant);
    ASSERT_TRUE(out->has_constant_data());

    float folded[4];
    std::memcpy(folded, out->constant_data(), sizeof(folded));
    EXPECT_FLOAT_EQ(folded[0], 2.f);   // relu(1 + 1)
    EXPECT_FLOAT_EQ(folded[1], 0.f);   // relu(-2 + 1)
    EXPECT_FLOAT_EQ(folded[2], 4.f);   // relu(3 + 1)
    EXPECT_FLOAT_EQ(folded[3], 0.f);   // relu(-4 + 1)
}

TEST(ConstantFoldingPass, FoldsTransposeOfConstant) {
    auto g = std::make_unique<Graph>("fold_t");
    auto* w = make_const_tensor(*g, "w", {2, 3}, {1, 2, 3, 4, 5, 6});
    auto* t_out = g->create_value("t_out");
    t_out->set_type({core::DataType::Float32, core::DataType::Float32,
                     core::Shape{3, 2}, core::Layout::Linear});

    auto* t = g->create_node(OpCode::Transpose, "t");
    t->add_input(w); t->add_output(t_out);
    t_out->set_producer(t); w->add_consumer(t);
    g->add_output(t_out);

    passes::ConstantFoldingPass pass{
        passes::ConstantFoldingPass::NodeEvaluator{&daedalus::cpu::evaluate_node}};
    auto result = pass.run(*g);
    ASSERT_TRUE(result.is_ok());
    EXPECT_TRUE(result.value().changed);

    auto* out = g->outputs()[0];
    ASSERT_TRUE(out->has_constant_data());
    float folded[6];
    std::memcpy(folded, out->constant_data(), sizeof(folded));
    const float expected[] = {1, 4, 2, 5, 3, 6};
    for (int i = 0; i < 6; ++i) EXPECT_FLOAT_EQ(folded[i], expected[i]);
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
