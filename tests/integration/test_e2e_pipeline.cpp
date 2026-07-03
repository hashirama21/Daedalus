// tests/integration/test_e2e_pipeline.cpp
// End-to-end tests: build a graph, run the full pipeline
// (optimise → memory plan → schedule → execute) and verify numerics.

#include "daedalus/graph/graph.hpp"
#include "daedalus/optimizer/passes/dead_node_elimination.hpp"
#include "daedalus/optimizer/pipeline.hpp"
#include "daedalus/memory/planner.hpp"
#include "daedalus/memory/arena.hpp"
#include "daedalus/scheduler/scheduler.hpp"
#include "daedalus/runtime/session.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <cstring>

using namespace daedalus;
using namespace daedalus::graph;

namespace {

Value* make_value(Graph& g, const std::string& name,
                  std::initializer_list<int64_t> dims) {
    auto* v = g.create_value(name);
    v->set_type({core::DataType::Float32, core::DataType::Float32,
                 core::Shape(dims), core::Layout::Linear});
    return v;
}

Value* make_weight(Graph& g, const std::string& name,
                   std::initializer_list<int64_t> dims,
                   std::initializer_list<float> data) {
    auto* v = make_value(g, name, dims);
    std::vector<std::byte> bytes(data.size() * sizeof(float));
    std::memcpy(bytes.data(), data.begin(), bytes.size());
    v->set_constant_data(std::move(bytes));
    auto* c = g.create_node(OpCode::Constant, "const_" + name);
    c->add_output(v);
    v->set_producer(c);
    return v;
}

void connect(Node* n, std::initializer_list<Value*> ins, Value* out) {
    for (auto* v : ins) { n->add_input(v); v->add_consumer(n); }
    n->add_output(out);
    out->set_producer(n);
}

std::unique_ptr<Graph> relu_chain(int depth) {
    auto g = std::make_unique<Graph>("relu_chain_" + std::to_string(depth));
    auto* prev = make_value(*g, "input", {1, 128});
    g->add_input(prev);
    for (int i = 0; i < depth; ++i) {
        auto* out = make_value(*g, "v" + std::to_string(i), {1, 128});
        auto* n   = g->create_node(OpCode::Relu, "relu" + std::to_string(i));
        connect(n, {prev}, out);
        prev = out;
    }
    g->add_output(prev);
    return g;
}

// x[1,2] -> MatMul(W1) -> Relu -> MatMul(W2) -> Softmax -> out[1,2]
// W1 = I, W2 = [[1,2],[3,4]].
std::unique_ptr<Graph> build_mlp() {
    auto g = std::make_unique<Graph>("mlp");
    auto* x   = make_value(*g, "x", {1, 2});
    auto* w1  = make_weight(*g, "W1", {2, 2}, {1.f, 0.f, 0.f, 1.f});
    auto* w2  = make_weight(*g, "W2", {2, 2}, {1.f, 2.f, 3.f, 4.f});
    auto* mm1 = make_value(*g, "mm1", {1, 2});
    auto* rl  = make_value(*g, "relu", {1, 2});
    auto* mm2 = make_value(*g, "mm2", {1, 2});
    auto* out = make_value(*g, "out", {1, 2});

    g->add_input(x);
    connect(g->create_node(OpCode::MatMul,  "matmul1"), {x, w1},  mm1);
    connect(g->create_node(OpCode::Relu,    "relu1"),   {mm1},    rl);
    connect(g->create_node(OpCode::MatMul,  "matmul2"), {rl, w2}, mm2);
    connect(g->create_node(OpCode::Softmax, "softmax"), {mm2},    out);
    g->add_output(out);
    return g;
}

} // namespace

TEST(E2E, OptimisationPipelineRuns) {
    auto g = relu_chain(4);
    ASSERT_EQ(g->num_nodes(), 4);

    optimizer::PassPipeline pipe("e2e");
    pipe.add<optimizer::passes::DeadNodeEliminationPass>();

    auto stats = pipe.run_once(*g);
    ASSERT_TRUE(stats.is_ok());
}

TEST(E2E, MemoryPlannerAfterOptimise) {
    auto g = relu_chain(6);

    memory::MemoryPlanner planner;
    auto plan = planner.plan(*g);
    ASSERT_TRUE(plan.is_ok());
    EXPECT_GT(plan.value().total_bytes, 0);
    // With 6 relus in a chain, at most 2 tensors live simultaneously
    // → total_bytes should be significantly less than 6 × 128 × 4 = 3072 bytes
    EXPECT_LT(plan.value().total_bytes, 6 * 128 * 4);
}

TEST(E2E, SessionSetGraphAndOptimise) {
    runtime::SessionOptions opts;
    opts.optimise = true;

    runtime::InferenceSession session{opts};
    session.set_graph(relu_chain(3));

    auto status = session.optimise();
    EXPECT_TRUE(status.is_ok()) << status.message();
}

TEST(E2E, WrongInputCountIsRejected) {
    runtime::InferenceSession session;
    session.set_graph(relu_chain(2));

    auto status = session.run({}, {});
    EXPECT_EQ(status.code(), core::StatusCode::InvalidArgument);
}

TEST(E2E, FusedConvBnReluInference) {
    auto g = std::make_unique<Graph>("conv_bn_relu");
    auto* x     = make_value(*g, "x", {1, 1, 2, 2});
    auto* w     = make_weight(*g, "W", {1, 1, 1, 1}, {2.f});
    auto* scale = make_weight(*g, "scale", {1}, {3.f});
    auto* bias  = make_weight(*g, "bias",  {1}, {1.f});
    auto* mean  = make_weight(*g, "mean",  {1}, {0.f});
    auto* var   = make_weight(*g, "var",   {1}, {1.f});
    auto* c1 = make_value(*g, "c1", {1, 1, 2, 2});
    auto* b1 = make_value(*g, "b1", {1, 1, 2, 2});
    auto* r1 = make_value(*g, "r1", {1, 1, 2, 2});

    g->add_input(x);
    connect(g->create_node(OpCode::Conv, "conv"), {x, w}, c1);
    auto* bn = g->create_node(OpCode::BatchNorm, "bn");
    bn->set_attr("epsilon", 0.0f);
    connect(bn, {c1, scale, bias, mean, var}, b1);
    connect(g->create_node(OpCode::Relu, "relu"), {b1}, r1);
    g->add_output(r1);

    runtime::InferenceSession session;
    session.set_graph(std::move(g));
    ASSERT_TRUE(session.optimise().is_ok());

    bool fused = false;
    for (const auto& n : session.graph()->nodes())
        fused = fused || n->op() == OpCode::FusedConvBnRelu;
    EXPECT_TRUE(fused);

    runtime::Tensor in(core::Shape{1, 1, 2, 2}, core::DataType::Float32);
    float* p = in.data_as<float>();
    p[0] = 1.f; p[1] = -1.f; p[2] = 2.f; p[3] = 0.f;
    runtime::Tensor out(core::Shape{1, 1, 2, 2}, core::DataType::Float32);

    auto st = session.run(in, out);
    ASSERT_TRUE(st.is_ok()) << st.message();

    // conv(1x1, w=2) -> 2x; bn(scale=3, bias=1, mean=0, var=1, eps=0) -> 6x+1; relu
    const float* o = out.data_as<float>();
    EXPECT_FLOAT_EQ(o[0], 7.f);
    EXPECT_FLOAT_EQ(o[1], 0.f);
    EXPECT_FLOAT_EQ(o[2], 13.f);
    EXPECT_FLOAT_EQ(o[3], 1.f);
}

TEST(E2E, MlpInferenceProducesExpectedValues) {
    runtime::SessionOptions opts;
    opts.optimise = true;

    runtime::InferenceSession session{opts};
    session.set_graph(build_mlp());
    ASSERT_TRUE(session.optimise().is_ok());

    runtime::Tensor x(core::Shape{1, 2}, core::DataType::Float32);
    x.data_as<float>()[0] = 1.f;
    x.data_as<float>()[1] = -2.f;
    runtime::Tensor out(core::Shape{1, 2}, core::DataType::Float32);

    auto st = session.run(x, out);
    ASSERT_TRUE(st.is_ok()) << st.message();

    // mm1 = [1,-2] -> relu = [1,0] -> mm2 = [1,2] -> softmax([1,2])
    const float e1 = std::exp(1.f), e2 = std::exp(2.f);
    const float* p = out.data_as<float>();
    EXPECT_NEAR(p[0], e1 / (e1 + e2), 1e-5f);
    EXPECT_NEAR(p[1], e2 / (e1 + e2), 1e-5f);

    // Second run must reuse the prepared plan and produce identical results.
    runtime::Tensor out2(core::Shape{1, 2}, core::DataType::Float32);
    ASSERT_TRUE(session.run(x, out2).is_ok());
    EXPECT_FLOAT_EQ(out2.data_as<float>()[0], p[0]);
    EXPECT_FLOAT_EQ(out2.data_as<float>()[1], p[1]);
}

TEST(E2E, MultiThreadedSessionMatchesSerial) {
    auto run_mlp = [](int num_threads, float* result) {
        runtime::SessionOptions opts;
        opts.num_threads = num_threads;
        runtime::InferenceSession session{opts};
        session.set_graph(build_mlp());
        ASSERT_TRUE(session.optimise().is_ok());

        runtime::Tensor x(core::Shape{1, 2}, core::DataType::Float32);
        x.data_as<float>()[0] = 1.f;
        x.data_as<float>()[1] = -2.f;
        runtime::Tensor out(core::Shape{1, 2}, core::DataType::Float32);
        ASSERT_TRUE(session.run(x, out).is_ok());
        result[0] = out.data_as<float>()[0];
        result[1] = out.data_as<float>()[1];
    };

    float serial[2] = {}, threaded[2] = {};
    run_mlp(1, serial);
    run_mlp(4, threaded);
    EXPECT_FLOAT_EQ(threaded[0], serial[0]);
    EXPECT_FLOAT_EQ(threaded[1], serial[1]);
}
