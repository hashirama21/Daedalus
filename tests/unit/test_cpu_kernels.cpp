// tests/unit/test_cpu_kernels.cpp
#include "daedalus/cpu/kernels/elementwise.hpp"
#include "daedalus/cpu/kernels/matmul.hpp"
#include "daedalus/cpu/kernels/softmax.hpp"
#include "daedalus/graph/graph.hpp"
#include "daedalus/memory/arena.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <numeric>

using namespace daedalus;
using namespace daedalus::cpu;
using namespace daedalus::cpu::kernels;

// Build a minimal node+graph for kernel testing
struct KernelFixture {
    std::unique_ptr<graph::Graph> g;
    graph::Node* node = nullptr;
    memory::ArenaAllocator arena{4 * 1024 * 1024};

    void setup(graph::OpCode op, std::initializer_list<int64_t> shape) {
        g = std::make_unique<graph::Graph>("test");
        auto* v = g->create_value("out");
        v->set_type({core::DataType::Float32, core::DataType::Float32,
                     core::Shape(shape), core::Layout::Linear});
        node = g->create_node(op, "n");
        node->add_output(v);
        v->set_producer(node);
    }
};

TEST(ReluKernel, PositivePassthrough) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Relu, {4});
    float in[]  = {-2.f, -1.f, 0.f, 3.f};
    float out[] = {0.f, 0.f, 0.f, 0.f};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    ReluKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 0.f);
    EXPECT_FLOAT_EQ(out[1], 0.f);
    EXPECT_FLOAT_EQ(out[2], 0.f);
    EXPECT_FLOAT_EQ(out[3], 3.f);
}

TEST(AddKernel, ElementwiseSum) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Add, {4});
    float a[] = {1.f, 2.f, 3.f, 4.f};
    float b[] = {10.f, 20.f, 30.f, 40.f};
    float out[4] = {};
    const void* ips[] = {a, b}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=fx.node, .arena=&fx.arena};
    AddKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 11.f);
    EXPECT_FLOAT_EQ(out[3], 44.f);
}

TEST(MatMulKernel, Identity2x2) {
    // [2,2] x [2,2] = [2,2]
    auto g = std::make_unique<graph::Graph>("mm");
    auto mk = [&](const char* nm, std::initializer_list<int64_t> d) {
        auto* v = g->create_value(nm);
        v->set_type({core::DataType::Float32, core::DataType::Float32,
                     core::Shape(d), core::Layout::Linear});
        return v;
    };
    auto* a   = mk("a", {2, 2});
    auto* b   = mk("b", {2, 2});
    auto* out = mk("out", {2, 2});
    g->add_input(a); g->add_input(b);
    auto* n = g->create_node(graph::OpCode::MatMul, "mm");
    n->add_input(a); n->add_input(b); n->add_output(out);
    out->set_producer(n); a->add_consumer(n); b->add_consumer(n);

    memory::ArenaAllocator arena{1024};
    float A[] = {1,0, 0,1};  // Identity
    float B[] = {3,4, 5,6};
    float C[4] = {};
    const void* ips[] = {A, B}; void* ops[] = {C};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    NaiveMatMulKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(C[0], 3.f);
    EXPECT_FLOAT_EQ(C[1], 4.f);
    EXPECT_FLOAT_EQ(C[2], 5.f);
    EXPECT_FLOAT_EQ(C[3], 6.f);
}

TEST(SoftmaxKernel, SumsToOne) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Softmax, {1, 4});
    float in[]  = {1.f, 2.f, 3.f, 4.f};
    float out[] = {0.f, 0.f, 0.f, 0.f};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    SoftmaxKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    float sum = out[0]+out[1]+out[2]+out[3];
    EXPECT_NEAR(sum, 1.f, 1e-5f);
    // Largest input -> largest output
    EXPECT_GT(out[3], out[2]);
    EXPECT_GT(out[2], out[1]);
}
