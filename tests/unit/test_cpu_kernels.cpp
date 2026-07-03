// tests/unit/test_cpu_kernels.cpp
#include "daedalus/cpu/kernels/conv.hpp"
#include "daedalus/cpu/kernels/elementwise.hpp"
#include "daedalus/cpu/kernels/matmul.hpp"
#include "daedalus/cpu/kernels/normalization.hpp"
#include "daedalus/cpu/kernels/pooling.hpp"
#include "daedalus/cpu/kernels/shape_ops.hpp"
#include "daedalus/cpu/kernels/softmax.hpp"
#include "daedalus/graph/graph.hpp"
#include "daedalus/memory/arena.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <vector>

using namespace daedalus;
using namespace daedalus::cpu;
using namespace daedalus::cpu::kernels;

namespace {

graph::Value* make_value(graph::Graph& g, const char* name,
                         std::initializer_list<int64_t> dims) {
    auto* v = g.create_value(name);
    v->set_type({core::DataType::Float32, core::DataType::Float32,
                 core::Shape(dims), core::Layout::Linear});
    return v;
}

struct KernelFixture {
    std::unique_ptr<graph::Graph> g;
    graph::Node* node = nullptr;
    memory::ArenaAllocator arena{4 * 1024 * 1024};

    void setup(graph::OpCode op, std::size_t num_inputs,
               std::initializer_list<int64_t> shape) {
        g = std::make_unique<graph::Graph>("test");
        node = g->create_node(op, "n");
        for (std::size_t i = 0; i < num_inputs; ++i) {
            auto* in = make_value(*g, ("in" + std::to_string(i)).c_str(), shape);
            node->add_input(in);
            in->add_consumer(node);
        }
        auto* out = make_value(*g, "out", shape);
        node->add_output(out);
        out->set_producer(node);
    }
};

} // namespace

TEST(ReluKernel, PositivePassthrough) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Relu, 1, {4});
    float in[]  = {-2.f, -1.f, 0.f, 3.f};
    float out[4] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    ReluKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 0.f);
    EXPECT_FLOAT_EQ(out[1], 0.f);
    EXPECT_FLOAT_EQ(out[2], 0.f);
    EXPECT_FLOAT_EQ(out[3], 3.f);
}

TEST(Relu6Kernel, ClampsAtSix) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Relu6, 1, {3});
    float in[]  = {-1.f, 3.f, 7.f};
    float out[3] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    Relu6Kernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 0.f);
    EXPECT_FLOAT_EQ(out[1], 3.f);
    EXPECT_FLOAT_EQ(out[2], 6.f);
}

TEST(AddKernel, ElementwiseSum) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Add, 2, {4});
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

TEST(SubKernel, ElementwiseDifference) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Sub, 2, {2});
    float a[] = {5.f, 3.f};
    float b[] = {2.f, 1.f};
    float out[2] = {};
    const void* ips[] = {a, b}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=fx.node, .arena=&fx.arena};
    SubKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 3.f);
    EXPECT_FLOAT_EQ(out[1], 2.f);
}

TEST(MulKernel, ElementwiseProduct) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Mul, 2, {2});
    float a[] = {3.f, -2.f};
    float b[] = {4.f, 5.f};
    float out[2] = {};
    const void* ips[] = {a, b}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=fx.node, .arena=&fx.arena};
    MulKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 12.f);
    EXPECT_FLOAT_EQ(out[1], -10.f);
}

TEST(TanhKernel, MatchesStdTanh) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Tanh, 1, {3});
    float in[]  = {-1.f, 0.f, 1.f};
    float out[3] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    TanhKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_NEAR(out[0], std::tanh(-1.f), 1e-6f);
    EXPECT_FLOAT_EQ(out[1], 0.f);
    EXPECT_NEAR(out[2], std::tanh(1.f), 1e-6f);
}

TEST(BinaryKernel, IncompatibleShapesFail) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Add, 2, {4});
    fx.node->input(1)->type().shape = core::Shape{3};
    float a[4] = {}, b[3] = {}, out[4] = {};
    const void* ips[] = {a, b}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=fx.node, .arena=&fx.arena};
    AddKernel k;
    auto st = k.execute(ctx);
    EXPECT_EQ(st.code(), core::StatusCode::ShapeError);
}

namespace {

graph::Node* make_binary_node(graph::Graph& g, graph::OpCode op,
                              std::initializer_list<int64_t> sa,
                              std::initializer_list<int64_t> sb,
                              std::initializer_list<int64_t> so) {
    auto* a   = make_value(g, "a", sa);
    auto* b   = make_value(g, "b", sb);
    auto* out = make_value(g, "out", so);
    auto* n = g.create_node(op, "n");
    n->add_input(a); n->add_input(b); n->add_output(out);
    out->set_producer(n); a->add_consumer(n); b->add_consumer(n);
    return n;
}

} // namespace

TEST(AddKernel, BroadcastRow) {
    graph::Graph g("bcast");
    auto* n = make_binary_node(g, graph::OpCode::Add, {2, 3}, {3}, {2, 3});
    memory::ArenaAllocator arena{1024};
    float a[] = {1, 2, 3, 4, 5, 6};
    float b[] = {10, 20, 30};
    float out[6] = {};
    const void* ips[] = {a, b}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    AddKernel k;
    ASSERT_TRUE(k.prepare(*n).is_ok());
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 11.f);
    EXPECT_FLOAT_EQ(out[2], 33.f);
    EXPECT_FLOAT_EQ(out[3], 14.f);
    EXPECT_FLOAT_EQ(out[5], 36.f);
}

TEST(AddKernel, BroadcastBothDirections) {
    graph::Graph g("bcast");
    auto* n = make_binary_node(g, graph::OpCode::Add, {2, 1}, {1, 3}, {2, 3});
    memory::ArenaAllocator arena{1024};
    float a[] = {10, 20};
    float b[] = {1, 2, 3};
    float out[6] = {};
    const void* ips[] = {a, b}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    AddKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 11.f);
    EXPECT_FLOAT_EQ(out[1], 12.f);
    EXPECT_FLOAT_EQ(out[2], 13.f);
    EXPECT_FLOAT_EQ(out[3], 21.f);
    EXPECT_FLOAT_EQ(out[4], 22.f);
    EXPECT_FLOAT_EQ(out[5], 23.f);
}

TEST(MulKernel, BroadcastScalar) {
    graph::Graph g("bcast");
    auto* n = make_binary_node(g, graph::OpCode::Mul, {2, 2}, {1}, {2, 2});
    memory::ArenaAllocator arena{1024};
    float a[] = {1, 2, 3, 4};
    float b[] = {3};
    float out[4] = {};
    const void* ips[] = {a, b}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    MulKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 3.f);
    EXPECT_FLOAT_EQ(out[3], 12.f);
}

TEST(SubKernel, BroadcastLhsScalar) {
    graph::Graph g("bcast");
    auto* n = make_binary_node(g, graph::OpCode::Sub, {1}, {3}, {3});
    memory::ArenaAllocator arena{1024};
    float a[] = {10};
    float b[] = {1, 2, 3};
    float out[3] = {};
    const void* ips[] = {a, b}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    SubKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 9.f);
    EXPECT_FLOAT_EQ(out[1], 8.f);
    EXPECT_FLOAT_EQ(out[2], 7.f);
}

TEST(BinaryKernel, BroadcastToWrongOutputFails) {
    graph::Graph g("bcast");
    auto* n = make_binary_node(g, graph::OpCode::Add, {2, 3}, {3}, {2, 4});
    memory::ArenaAllocator arena{1024};
    float a[6] = {}, b[3] = {}, out[8] = {};
    const void* ips[] = {a, b}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    AddKernel k;
    EXPECT_EQ(k.execute(ctx).code(), core::StatusCode::ShapeError);
}

TEST(MatMulKernel, Identity2x2) {
    graph::Graph g("mm");
    auto* a   = make_value(g, "a", {2, 2});
    auto* b   = make_value(g, "b", {2, 2});
    auto* out = make_value(g, "out", {2, 2});
    auto* n = g.create_node(graph::OpCode::MatMul, "mm");
    n->add_input(a); n->add_input(b); n->add_output(out);
    out->set_producer(n); a->add_consumer(n); b->add_consumer(n);

    memory::ArenaAllocator arena{1024};
    float A[] = {1,0, 0,1};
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

TEST(MatMulKernel, InnerDimensionMismatchFails) {
    graph::Graph g("mm");
    auto* a   = make_value(g, "a", {2, 3});
    auto* b   = make_value(g, "b", {2, 2});
    auto* out = make_value(g, "out", {2, 2});
    auto* n = g.create_node(graph::OpCode::MatMul, "mm");
    n->add_input(a); n->add_input(b); n->add_output(out);
    out->set_producer(n);

    memory::ArenaAllocator arena{1024};
    float A[6] = {}, B[4] = {}, C[4] = {};
    const void* ips[] = {A, B}; void* ops[] = {C};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    NaiveMatMulKernel k;
    EXPECT_EQ(k.execute(ctx).code(), core::StatusCode::ShapeError);
}

TEST(MatMulKernel, BatchedPerBatchResults) {
    graph::Graph g("bmm");
    auto* a   = make_value(g, "a", {2, 2, 2});
    auto* b   = make_value(g, "b", {2, 2, 2});
    auto* out = make_value(g, "out", {2, 2, 2});
    auto* n = g.create_node(graph::OpCode::MatMul, "mm");
    n->add_input(a); n->add_input(b); n->add_output(out);
    out->set_producer(n);

    memory::ArenaAllocator arena{1024};
    float A[] = {1,0, 0,1,   2,0, 0,2};      // batch0 = I, batch1 = 2*I
    float B[] = {1,2, 3,4,   1,1, 1,1};
    float C[8] = {};
    const void* ips[] = {A, B}; void* ops[] = {C};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    NaiveMatMulKernel k;
    ASSERT_TRUE(k.prepare(*n).is_ok());
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(C[0], 1.f);  // batch0 = B0
    EXPECT_FLOAT_EQ(C[1], 2.f);
    EXPECT_FLOAT_EQ(C[2], 3.f);
    EXPECT_FLOAT_EQ(C[3], 4.f);
    EXPECT_FLOAT_EQ(C[4], 2.f);  // batch1 = 2 * B1
    EXPECT_FLOAT_EQ(C[5], 2.f);
    EXPECT_FLOAT_EQ(C[6], 2.f);
    EXPECT_FLOAT_EQ(C[7], 2.f);
}

TEST(MatMulKernel, BatchBroadcastsRhs) {
    graph::Graph g("bmm");
    auto* a   = make_value(g, "a", {2, 2, 3});
    auto* b   = make_value(g, "b", {3, 2});
    auto* out = make_value(g, "out", {2, 2, 2});
    auto* n = g.create_node(graph::OpCode::MatMul, "mm");
    n->add_input(a); n->add_input(b); n->add_output(out);
    out->set_producer(n);

    memory::ArenaAllocator arena{1024};
    float A[] = {1,0,0, 0,1,0,   0,0,1, 1,1,1};
    float B[] = {1,2, 3,4, 5,6};
    float C[8] = {};
    const void* ips[] = {A, B}; void* ops[] = {C};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    NaiveMatMulKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(C[0], 1.f);   // batch0: rows 0,1 of B
    EXPECT_FLOAT_EQ(C[1], 2.f);
    EXPECT_FLOAT_EQ(C[2], 3.f);
    EXPECT_FLOAT_EQ(C[3], 4.f);
    EXPECT_FLOAT_EQ(C[4], 5.f);   // batch1: row 2, then column sums
    EXPECT_FLOAT_EQ(C[5], 6.f);
    EXPECT_FLOAT_EQ(C[6], 9.f);
    EXPECT_FLOAT_EQ(C[7], 12.f);
}

TEST(MatMulKernel, OneDimensionalIsUnimplemented) {
    graph::Graph g("mm1d");
    auto* a   = make_value(g, "a", {3});
    auto* b   = make_value(g, "b", {3, 2});
    auto* out = make_value(g, "out", {2});
    auto* n = g.create_node(graph::OpCode::MatMul, "mm");
    n->add_input(a); n->add_input(b); n->add_output(out);
    out->set_producer(n);

    memory::ArenaAllocator arena{1024};
    float A[3] = {}, B[6] = {}, C[2] = {};
    const void* ips[] = {A, B}; void* ops[] = {C};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    NaiveMatMulKernel k;
    EXPECT_EQ(k.execute(ctx).code(), core::StatusCode::Unimplemented);
}

TEST(GemmKernel, AlphaBetaTransBBias) {
    graph::Graph g("gemm");
    auto* a   = make_value(g, "a", {2, 3});
    auto* b   = make_value(g, "b", {2, 3});
    auto* c   = make_value(g, "c", {2});
    auto* out = make_value(g, "out", {2, 2});
    auto* n = g.create_node(graph::OpCode::Gemm, "gemm");
    n->add_input(a); n->add_input(b); n->add_input(c); n->add_output(out);
    out->set_producer(n);
    n->set_attr("alpha", 2.0f);
    n->set_attr("beta", 3.0f);
    n->set_attr("transB", int64_t{1});

    memory::ArenaAllocator arena{1024};
    float A[] = {1,2,3, 4,5,6};
    float B[] = {1,0,1, 0,1,0};
    float C[] = {1,-1};
    float Y[4] = {};
    const void* ips[] = {A, B, C}; void* ops[] = {Y};
    KernelContext ctx{.inputs={ips,3}, .outputs={ops,1}, .node=n, .arena=&arena};
    GemmKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    // alpha*A*B^T = 2*[[4,2],[10,5]]; beta*C = [3,-3] broadcast per row
    EXPECT_FLOAT_EQ(Y[0], 11.f);
    EXPECT_FLOAT_EQ(Y[1], 1.f);
    EXPECT_FLOAT_EQ(Y[2], 23.f);
    EXPECT_FLOAT_EQ(Y[3], 7.f);
}

TEST(SoftmaxKernel, SumsToOne) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Softmax, 1, {1, 4});
    float in[]  = {1.f, 2.f, 3.f, 4.f};
    float out[4] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    SoftmaxKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    float sum = out[0]+out[1]+out[2]+out[3];
    EXPECT_NEAR(sum, 1.f, 1e-5f);
    EXPECT_GT(out[3], out[2]);
    EXPECT_GT(out[2], out[1]);
}

TEST(LogSoftmaxKernel, MatchesReference) {
    KernelFixture fx;
    fx.setup(graph::OpCode::LogSoftmax, 1, {1, 3});
    float in[]  = {1.f, 2.f, 3.f};
    float out[3] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    LogSoftmaxKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());

    const float log_sum = std::log(std::exp(1.f) + std::exp(2.f) + std::exp(3.f));
    EXPECT_NEAR(out[0], 1.f - log_sum, 1e-5f);
    EXPECT_NEAR(out[1], 2.f - log_sum, 1e-5f);
    EXPECT_NEAR(out[2], 3.f - log_sum, 1e-5f);
}

namespace {

graph::Node* make_unary_node(graph::Graph& g, graph::OpCode op,
                             std::initializer_list<int64_t> sin,
                             std::initializer_list<int64_t> sout) {
    auto* a   = make_value(g, "a", sin);
    auto* out = make_value(g, "out", sout);
    auto* n = g.create_node(op, "n");
    n->add_input(a); n->add_output(out);
    out->set_producer(n); a->add_consumer(n);
    return n;
}

} // namespace

TEST(TransposeKernel, TwoDimensional) {
    graph::Graph g("t");
    auto* n = make_unary_node(g, graph::OpCode::Transpose, {2, 3}, {3, 2});
    memory::ArenaAllocator arena{1024};
    float in[]  = {1, 2, 3, 4, 5, 6};
    float out[6] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=n, .arena=&arena};
    TransposeKernel k;
    ASSERT_TRUE(k.prepare(*n).is_ok());
    ASSERT_TRUE(k.execute(ctx).is_ok());
    const float expected[] = {1, 4, 2, 5, 3, 6};
    for (int i = 0; i < 6; ++i) EXPECT_FLOAT_EQ(out[i], expected[i]);
}

TEST(TransposeKernel, ThreeDimensionalPerm021) {
    graph::Graph g("t");
    auto* a   = make_value(g, "a", {2, 2, 2});
    auto* out = make_value(g, "out", {2, 2, 2});
    auto* n = g.create_node(graph::OpCode::Transpose, "t");
    n->add_input(a); n->add_output(out);
    out->set_producer(n);
    n->set_attr<std::vector<int64_t>>("perm", {0, 2, 1});

    memory::ArenaAllocator arena{1024};
    float in[]  = {0, 1, 2, 3, 4, 5, 6, 7};
    float o[8] = {};
    const void* ip = in; void* op = o;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=n, .arena=&arena};
    TransposeKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    const float expected[] = {0, 2, 1, 3, 4, 6, 5, 7};
    for (int i = 0; i < 8; ++i) EXPECT_FLOAT_EQ(o[i], expected[i]);
}

TEST(ConcatKernel, AxisZero) {
    graph::Graph g("c");
    auto* n = make_binary_node(g, graph::OpCode::Concat, {1, 2}, {1, 2}, {2, 2});
    n->set_attr("axis", int64_t{0});
    memory::ArenaAllocator arena{1024};
    float a[] = {1, 2};
    float b[] = {3, 4};
    float out[4] = {};
    const void* ips[] = {a, b}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    ConcatKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 1.f);
    EXPECT_FLOAT_EQ(out[1], 2.f);
    EXPECT_FLOAT_EQ(out[2], 3.f);
    EXPECT_FLOAT_EQ(out[3], 4.f);
}

TEST(ConcatKernel, AxisOneInterleavesRows) {
    graph::Graph g("c");
    auto* n = make_binary_node(g, graph::OpCode::Concat, {2, 2}, {2, 1}, {2, 3});
    n->set_attr("axis", int64_t{1});
    memory::ArenaAllocator arena{1024};
    float a[] = {1, 2, 3, 4};
    float b[] = {9, 8};
    float out[6] = {};
    const void* ips[] = {a, b}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    ConcatKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    const float expected[] = {1, 2, 9, 3, 4, 8};
    for (int i = 0; i < 6; ++i) EXPECT_FLOAT_EQ(out[i], expected[i]);
}

TEST(CopyKernel, ReshapePreservesData) {
    graph::Graph g("r");
    auto* n = make_unary_node(g, graph::OpCode::Reshape, {2, 3}, {3, 2});
    memory::ArenaAllocator arena{1024};
    float in[]  = {1, 2, 3, 4, 5, 6};
    float out[6] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=n, .arena=&arena};
    CopyKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    for (int i = 0; i < 6; ++i) EXPECT_FLOAT_EQ(out[i], in[i]);
}

TEST(SliceKernel, OneDimensional) {
    graph::Graph g("s");
    auto* n = make_unary_node(g, graph::OpCode::Slice, {5}, {3});
    n->set_attr<std::vector<int64_t>>("starts", {1});
    n->set_attr<std::vector<int64_t>>("ends", {4});
    memory::ArenaAllocator arena{1024};
    float in[]  = {10, 11, 12, 13, 14};
    float out[3] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=n, .arena=&arena};
    SliceKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 11.f);
    EXPECT_FLOAT_EQ(out[1], 12.f);
    EXPECT_FLOAT_EQ(out[2], 13.f);
}

TEST(SliceKernel, TwoDimensionalWithSteps) {
    graph::Graph g("s");
    auto* n = make_unary_node(g, graph::OpCode::Slice, {2, 4}, {2, 2});
    n->set_attr<std::vector<int64_t>>("starts", {0});
    n->set_attr<std::vector<int64_t>>("ends", {4});
    n->set_attr<std::vector<int64_t>>("axes", {1});
    n->set_attr<std::vector<int64_t>>("steps", {2});
    memory::ArenaAllocator arena{1024};
    float in[]  = {0, 1, 2, 3, 4, 5, 6, 7};
    float out[4] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=n, .arena=&arena};
    SliceKernel k;
    ASSERT_TRUE(k.prepare(*n).is_ok());
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 0.f);
    EXPECT_FLOAT_EQ(out[1], 2.f);
    EXPECT_FLOAT_EQ(out[2], 4.f);
    EXPECT_FLOAT_EQ(out[3], 6.f);
}

TEST(PadKernel, ConstantMode) {
    graph::Graph g("p");
    auto* n = make_unary_node(g, graph::OpCode::Pad, {2, 2}, {3, 3});
    n->set_attr<std::vector<int64_t>>("pads", {1, 0, 0, 1});
    memory::ArenaAllocator arena{1024};
    float in[]  = {1, 2, 3, 4};
    float out[9] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=n, .arena=&arena};
    PadKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    const float expected[] = {0, 0, 0,  1, 2, 0,  3, 4, 0};
    for (int i = 0; i < 9; ++i) EXPECT_FLOAT_EQ(out[i], expected[i]);
}

TEST(GatherKernel, AxisZero) {
    graph::Graph g("g");
    auto* data = make_value(g, "d", {3, 2});
    auto* idx  = g.create_value("i");
    idx->set_type({core::DataType::Int64, core::DataType::Int64,
                   core::Shape{2}, core::Layout::Linear});
    auto* out = make_value(g, "o", {2, 2});
    auto* n = g.create_node(graph::OpCode::Gather, "g");
    n->add_input(data); n->add_input(idx); n->add_output(out);
    out->set_producer(n);

    memory::ArenaAllocator arena{1024};
    float   d[] = {1, 2, 3, 4, 5, 6};
    int64_t i[] = {2, 0};
    float   o[4] = {};
    const void* ips[] = {d, i}; void* ops[] = {o};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    GatherKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(o[0], 5.f);
    EXPECT_FLOAT_EQ(o[1], 6.f);
    EXPECT_FLOAT_EQ(o[2], 1.f);
    EXPECT_FLOAT_EQ(o[3], 2.f);
}

TEST(SplitKernel, AxisOneTwoWays) {
    graph::Graph g("s");
    auto* in   = make_value(g, "in", {2, 4});
    auto* out1 = make_value(g, "o1", {2, 2});
    auto* out2 = make_value(g, "o2", {2, 2});
    auto* n = g.create_node(graph::OpCode::Split, "s");
    n->add_input(in); n->add_output(out1); n->add_output(out2);
    out1->set_producer(n); out2->set_producer(n);
    n->set_attr("axis", int64_t{1});

    memory::ArenaAllocator arena{1024};
    float src[] = {0, 1, 2, 3, 4, 5, 6, 7};
    float a[4] = {}, b[4] = {};
    const void* ips[] = {src}; void* ops[] = {a, b};
    KernelContext ctx{.inputs={ips,1}, .outputs={ops,2}, .node=n, .arena=&arena};
    SplitKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(a[0], 0.f); EXPECT_FLOAT_EQ(a[1], 1.f);
    EXPECT_FLOAT_EQ(a[2], 4.f); EXPECT_FLOAT_EQ(a[3], 5.f);
    EXPECT_FLOAT_EQ(b[0], 2.f); EXPECT_FLOAT_EQ(b[1], 3.f);
    EXPECT_FLOAT_EQ(b[2], 6.f); EXPECT_FLOAT_EQ(b[3], 7.f);
}

TEST(BatchNormKernel, PerChannelAffine) {
    graph::Graph g("bn");
    auto* x     = make_value(g, "x", {1, 2});
    auto* scale = make_value(g, "s", {2});
    auto* bias  = make_value(g, "b", {2});
    auto* mean  = make_value(g, "m", {2});
    auto* var   = make_value(g, "v", {2});
    auto* out   = make_value(g, "o", {1, 2});
    auto* n = g.create_node(graph::OpCode::BatchNorm, "bn");
    for (auto* v : {x, scale, bias, mean, var}) n->add_input(v);
    n->add_output(out);
    out->set_producer(n);
    n->set_attr("epsilon", 0.0f);

    memory::ArenaAllocator arena{1024};
    float xv[] = {1, 3}, sv[] = {2, 1}, bv[] = {0, 1}, mv[] = {1, 1}, vv[] = {1, 1};
    float o[2] = {};
    const void* ips[] = {xv, sv, bv, mv, vv}; void* ops[] = {o};
    KernelContext ctx{.inputs={ips,5}, .outputs={ops,1}, .node=n, .arena=&arena};
    BatchNormKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(o[0], 0.f);  // 2*(1-1)/1 + 0
    EXPECT_FLOAT_EQ(o[1], 3.f);  // 1*(3-1)/1 + 1
}

TEST(LeakyReluKernel, UsesAlphaAttribute) {
    KernelFixture fx;
    fx.setup(graph::OpCode::LeakyRelu, 1, {2});
    fx.node->set_attr("alpha", 0.1f);
    float in[]  = {-10.f, 5.f};
    float out[2] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    LeakyReluKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], -1.f);
    EXPECT_FLOAT_EQ(out[1], 5.f);
}

TEST(GeluKernel, MatchesErfFormula) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Gelu, 1, {3});
    float in[]  = {-1.f, 0.f, 1.f};
    float out[3] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    GeluKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    for (int i = 0; i < 3; ++i) {
        const float expected =
            0.5f * in[i] * (1.0f + std::erf(in[i] / std::sqrt(2.0f)));
        EXPECT_NEAR(out[i], expected, 1e-6f);
    }
    EXPECT_FLOAT_EQ(out[1], 0.f);
}

TEST(SiluKernel, MatchesSigmoidFormula) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Silu, 1, {2});
    float in[]  = {1.f, -2.f};
    float out[2] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    SiluKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_NEAR(out[0], 1.f / (1.f + std::exp(-1.f)), 1e-6f);
    EXPECT_NEAR(out[1], -2.f / (1.f + std::exp(2.f)), 1e-6f);
}

TEST(HardSwishKernel, PiecewiseValues) {
    KernelFixture fx;
    fx.setup(graph::OpCode::HardSwish, 1, {3});
    float in[]  = {-4.f, 1.5f, 6.f};
    float out[3] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    HardSwishKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 0.f);
    EXPECT_FLOAT_EQ(out[1], 1.125f);
    EXPECT_FLOAT_EQ(out[2], 6.f);
}

TEST(PreluKernel, SlopeBroadcastsOverRows) {
    graph::Graph g("prelu");
    auto* n = make_binary_node(g, graph::OpCode::Prelu, {2, 3}, {3}, {2, 3});
    memory::ArenaAllocator arena{1024};
    float x[] = {-1, -1, -1, 2, -2, 4};
    float s[] = {0.1f, 0.2f, 0.5f};
    float out[6] = {};
    const void* ips[] = {x, s}; void* ops[] = {out};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    PreluKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], -0.1f);
    EXPECT_FLOAT_EQ(out[1], -0.2f);
    EXPECT_FLOAT_EQ(out[2], -0.5f);
    EXPECT_FLOAT_EQ(out[3], 2.f);
    EXPECT_FLOAT_EQ(out[4], -0.4f);
    EXPECT_FLOAT_EQ(out[5], 4.f);
}

TEST(LayerNormKernel, NormalisesLastDim) {
    graph::Graph g("ln");
    auto* x     = make_value(g, "x", {2, 3});
    auto* scale = make_value(g, "s", {3});
    auto* bias  = make_value(g, "b", {3});
    auto* out   = make_value(g, "o", {2, 3});
    auto* n = g.create_node(graph::OpCode::LayerNorm, "ln");
    for (auto* v : {x, scale, bias}) n->add_input(v);
    n->add_output(out);
    out->set_producer(n);
    n->set_attr("epsilon", 0.0f);

    memory::ArenaAllocator arena{1024};
    float xv[] = {1, 2, 3, 2, 4, 6};
    float sv[] = {1, 1, 1};
    float bv[] = {0, 0, 0};
    float o[6] = {};
    const void* ips[] = {xv, sv, bv}; void* ops[] = {o};
    KernelContext ctx{.inputs={ips,3}, .outputs={ops,1}, .node=n, .arena=&arena};
    LayerNormKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());

    const float inv = 1.f / std::sqrt(2.f / 3.f);
    EXPECT_NEAR(o[0], -inv, 1e-5f);
    EXPECT_NEAR(o[1], 0.f, 1e-5f);
    EXPECT_NEAR(o[2], inv, 1e-5f);
    const float inv2 = 1.f / std::sqrt(8.f / 3.f);
    EXPECT_NEAR(o[3], -2.f * inv2, 1e-5f);
    EXPECT_NEAR(o[4], 0.f, 1e-5f);
    EXPECT_NEAR(o[5], 2.f * inv2, 1e-5f);
}

TEST(GlobalMaxPoolKernel, PerChannelMax) {
    graph::Graph g("gmp");
    auto* n = make_unary_node(g, graph::OpCode::GlobalMaxPool, {1, 2, 2, 2}, {1, 2, 1, 1});
    memory::ArenaAllocator arena{1024};
    float in[]  = {1, 5, 3, 2,   -7, -1, -3, -9};
    float out[2] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=n, .arena=&arena};
    GlobalMaxPoolKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_FLOAT_EQ(out[0], 5.f);
    EXPECT_FLOAT_EQ(out[1], -1.f);
}

TEST(ParallelExecution, LargeAddMatchesSerial) {
    constexpr std::size_t kN = 100000;
    KernelFixture fx;
    fx.setup(graph::OpCode::Add, 2, {static_cast<int64_t>(kN)});
    std::vector<float> a(kN), b(kN), serial(kN), parallel(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = 2.0f * static_cast<float>(i);
    }
    const void* ips[] = {a.data(), b.data()};
    AddKernel k;

    void* ops1[] = {serial.data()};
    KernelContext c1{.inputs={ips,2}, .outputs={ops1,1}, .node=fx.node,
                     .arena=&fx.arena, .num_threads=1};
    ASSERT_TRUE(k.execute(c1).is_ok());

    void* ops4[] = {parallel.data()};
    KernelContext c4{.inputs={ips,2}, .outputs={ops4,1}, .node=fx.node,
                     .arena=&fx.arena, .num_threads=4};
    ASSERT_TRUE(k.execute(c4).is_ok());

    for (std::size_t i = 0; i < kN; ++i) {
        ASSERT_FLOAT_EQ(parallel[i], serial[i]);
        ASSERT_FLOAT_EQ(parallel[i], 3.0f * static_cast<float>(i));
    }
}

TEST(ParallelExecution, MatMulMatchesSerial) {
    constexpr int64_t kDim = 64;
    graph::Graph g("mm");
    auto* a   = make_value(g, "a", {kDim, kDim});
    auto* b   = make_value(g, "b", {kDim, kDim});
    auto* out = make_value(g, "out", {kDim, kDim});
    auto* n = g.create_node(graph::OpCode::MatMul, "mm");
    n->add_input(a); n->add_input(b); n->add_output(out);
    out->set_producer(n);

    memory::ArenaAllocator arena{1024};
    const std::size_t total = kDim * kDim;
    std::vector<float> A(total), B(total), serial(total), parallel(total);
    for (std::size_t i = 0; i < total; ++i) {
        A[i] = static_cast<float>(i % 7) - 3.0f;
        B[i] = static_cast<float>(i % 5) - 2.0f;
    }
    const void* ips[] = {A.data(), B.data()};
    NaiveMatMulKernel k;

    void* ops1[] = {serial.data()};
    KernelContext c1{.inputs={ips,2}, .outputs={ops1,1}, .node=n,
                     .arena=&arena, .num_threads=1};
    ASSERT_TRUE(k.execute(c1).is_ok());

    void* ops4[] = {parallel.data()};
    KernelContext c4{.inputs={ips,2}, .outputs={ops4,1}, .node=n,
                     .arena=&arena, .num_threads=4};
    ASSERT_TRUE(k.execute(c4).is_ok());

    for (std::size_t i = 0; i < total; ++i)
        ASSERT_FLOAT_EQ(parallel[i], serial[i]);
}

TEST(InstanceNormKernel, PerChannelSpatialStats) {
    graph::Graph g("in");
    auto* x     = make_value(g, "x", {1, 2, 1, 2});
    auto* scale = make_value(g, "s", {2});
    auto* bias  = make_value(g, "b", {2});
    auto* out   = make_value(g, "o", {1, 2, 1, 2});
    auto* n = g.create_node(graph::OpCode::InstanceNorm, "in");
    for (auto* v : {x, scale, bias}) n->add_input(v);
    n->add_output(out);
    out->set_producer(n);
    n->set_attr("epsilon", 0.0f);

    memory::ArenaAllocator arena{1024};
    float xv[] = {1, 3, 0, 4};
    float sv[] = {2, 1};
    float bv[] = {1, 0};
    float o[4] = {};
    const void* ips[] = {xv, sv, bv}; void* ops[] = {o};
    KernelContext ctx{.inputs={ips,3}, .outputs={ops,1}, .node=n, .arena=&arena};
    InstanceNormKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    EXPECT_NEAR(o[0], -1.f, 1e-5f);  // ch0: mean 2, std 1 -> 2*(-1)+1
    EXPECT_NEAR(o[1], 3.f, 1e-5f);
    EXPECT_NEAR(o[2], -1.f, 1e-5f);  // ch1: mean 2, std 2 -> (0-2)/2
    EXPECT_NEAR(o[3], 1.f, 1e-5f);
}

TEST(GroupNormKernel, SingleGroupSpansChannels) {
    graph::Graph g("gn");
    auto* x     = make_value(g, "x", {1, 2, 1, 2});
    auto* scale = make_value(g, "s", {2});
    auto* bias  = make_value(g, "b", {2});
    auto* out   = make_value(g, "o", {1, 2, 1, 2});
    auto* n = g.create_node(graph::OpCode::GroupNorm, "gn");
    for (auto* v : {x, scale, bias}) n->add_input(v);
    n->add_output(out);
    out->set_producer(n);
    n->set_attr("num_groups", int64_t{1});
    n->set_attr("epsilon", 0.0f);

    memory::ArenaAllocator arena{1024};
    float xv[] = {1, 3, 0, 4};
    float sv[] = {1, 1};
    float bv[] = {0, 0};
    float o[4] = {};
    const void* ips[] = {xv, sv, bv}; void* ops[] = {o};
    KernelContext ctx{.inputs={ips,3}, .outputs={ops,1}, .node=n, .arena=&arena};
    GroupNormKernel k;
    ASSERT_TRUE(k.execute(ctx).is_ok());
    const float inv = 1.f / std::sqrt(2.5f);  // mean 2, var 2.5 over all 4
    EXPECT_NEAR(o[0], -inv, 1e-5f);
    EXPECT_NEAR(o[1], inv, 1e-5f);
    EXPECT_NEAR(o[2], -2.f * inv, 1e-5f);
    EXPECT_NEAR(o[3], 2.f * inv, 1e-5f);
}

TEST(ConvTransposeKernel, ScatterUpsamples) {
    graph::Graph g("ct");
    auto* x   = make_value(g, "x", {1, 1, 2, 2});
    auto* w   = make_value(g, "w", {1, 1, 2, 2});
    auto* out = make_value(g, "o", {1, 1, 3, 3});
    auto* n = g.create_node(graph::OpCode::ConvTranspose, "ct");
    n->add_input(x); n->add_input(w); n->add_output(out);
    out->set_producer(n);

    memory::ArenaAllocator arena{1024};
    float xv[] = {1, 2, 3, 4};
    float wv[] = {1, 1, 1, 1};
    float o[9] = {};
    const void* ips[] = {xv, wv}; void* ops[] = {o};
    KernelContext ctx{.inputs={ips,2}, .outputs={ops,1}, .node=n, .arena=&arena};
    ConvTransposeKernel k;
    ASSERT_TRUE(k.prepare(*n).is_ok());
    ASSERT_TRUE(k.execute(ctx).is_ok());
    const float expected[] = {1, 3, 2,  4, 10, 6,  3, 7, 4};
    for (int i = 0; i < 9; ++i) EXPECT_FLOAT_EQ(o[i], expected[i]);
}

TEST(SoftmaxKernel, NonLastAxisIsUnimplemented) {
    KernelFixture fx;
    fx.setup(graph::OpCode::Softmax, 1, {2, 3});
    fx.node->set_attr("axis", int64_t{0});
    float in[6] = {}, out[6] = {};
    const void* ip = in; void* op = out;
    KernelContext ctx{.inputs={&ip,1}, .outputs={&op,1}, .node=fx.node, .arena=&fx.arena};
    SoftmaxKernel k;
    EXPECT_EQ(k.execute(ctx).code(), core::StatusCode::Unimplemented);
}
