// tests/unit/test_analysis.cpp
#include "daedalus/analysis/shape_inference.hpp"
#include "daedalus/graph/graph.hpp"
#include <gtest/gtest.h>
#include <cstring>

using namespace daedalus;
using namespace daedalus::graph;
using namespace daedalus::core;

static std::unique_ptr<Graph> make_mlp() {
    auto g = std::make_unique<Graph>("mlp");
    auto mk = [&](const char* nm, std::initializer_list<int64_t> d) {
        auto* v = g->create_value(nm);
        v->set_type({DataType::Float32, DataType::Float32, Shape(d), Layout::Linear});
        return v;
    };
    auto* x    = mk("x",    {2, 512});
    auto* w    = mk("w",    {512, 256});
    auto* mm   = mk("mm",   {2, 256});
    auto* relu = mk("relu", {2, 256});
    g->add_input(x); g->add_input(w);

    auto* n_mm = g->create_node(OpCode::MatMul, "mm");
    n_mm->add_input(x); n_mm->add_input(w); n_mm->add_output(mm);
    mm->set_producer(n_mm); x->add_consumer(n_mm); w->add_consumer(n_mm);

    auto* n_r = g->create_node(OpCode::Relu, "relu");
    n_r->add_input(mm); n_r->add_output(relu);
    relu->set_producer(n_r); mm->add_consumer(n_r);

    g->add_output(relu);
    return g;
}

TEST(ShapeInference, MatMulShape) {
    auto g = make_mlp();
    auto topo_r = g->topological_order();
    ASSERT_TRUE(topo_r.is_ok());
    auto& topo = topo_r.value();
    // MatMul output shape should be [2, 256]
    auto* mm_node = topo[0];
    ASSERT_EQ(mm_node->op(), OpCode::MatMul);
    EXPECT_EQ(mm_node->output(0)->shape()[0], 2);
    EXPECT_EQ(mm_node->output(0)->shape()[1], 256);
}

TEST(ShapeInference, PropagatesThrough) {
    auto g = make_mlp();
    analysis::ShapeInferenceEngine eng;
    auto st = eng.infer(*g);
    EXPECT_TRUE(st.is_ok()) << st.message();
    // Relu output should match MatMul output shape
    auto topo_r = g->topological_order();
    ASSERT_TRUE(topo_r.is_ok());
    auto* relu_out = topo_r.value()[1]->output(0);
    EXPECT_EQ(relu_out->shape().rank(), 2);
    EXPECT_EQ(relu_out->shape()[1], 256);
}

TEST(ShapeInference, BroadcastAdd) {
    auto g = std::make_unique<Graph>("bcast");
    auto mk = [&](const char* nm, Shape s) {
        auto* v = g->create_value(nm);
        v->set_type({DataType::Float32, DataType::Float32, std::move(s), Layout::Linear});
        return v;
    };
    auto* a   = mk("a", Shape{2, 1});
    auto* b   = mk("b", Shape{1, 3});
    auto* out = mk("out", Shape{});
    g->add_input(a); g->add_input(b);

    auto* n = g->create_node(OpCode::Add, "add");
    n->add_input(a); n->add_input(b); n->add_output(out);
    out->set_producer(n); a->add_consumer(n); b->add_consumer(n);
    g->add_output(out);

    analysis::ShapeInferenceEngine eng;
    ASSERT_TRUE(eng.infer(*g).is_ok());
    EXPECT_EQ(out->shape(), Shape({2, 3}));
}

TEST(ShapeInference, BatchedMatMul) {
    auto g = std::make_unique<Graph>("bmm");
    auto mk = [&](const char* nm, Shape s) {
        auto* v = g->create_value(nm);
        v->set_type({DataType::Float32, DataType::Float32, std::move(s), Layout::Linear});
        return v;
    };
    auto* a   = mk("a", Shape{5, 2, 3});
    auto* b   = mk("b", Shape{3, 4});
    auto* out = mk("out", Shape{});
    g->add_input(a); g->add_input(b);

    auto* n = g->create_node(OpCode::MatMul, "mm");
    n->add_input(a); n->add_input(b); n->add_output(out);
    out->set_producer(n); a->add_consumer(n); b->add_consumer(n);
    g->add_output(out);

    analysis::ShapeInferenceEngine eng;
    ASSERT_TRUE(eng.infer(*g).is_ok());
    EXPECT_EQ(out->shape(), Shape({5, 2, 4}));
}

TEST(ShapeInference, TransposePermutations) {
    Graph g("t");
    auto* n = g.create_node(OpCode::Transpose, "t");
    analysis::ShapeInferenceEngine eng;

    auto r = eng.infer_node(*n, {Shape{2, 3, 4}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({4, 3, 2}));

    n->set_attr<std::vector<int64_t>>("perm", {0, 2, 1});
    r = eng.infer_node(*n, {Shape{2, 3, 4}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({2, 4, 3}));
}

TEST(ShapeInference, FlattenAxis) {
    Graph g("t");
    auto* n = g.create_node(OpCode::Flatten, "f");
    analysis::ShapeInferenceEngine eng;

    auto r = eng.infer_node(*n, {Shape{2, 3, 4}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({2, 12}));

    n->set_attr("axis", int64_t{2});
    r = eng.infer_node(*n, {Shape{2, 3, 4}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({6, 4}));
}

TEST(ShapeInference, ConcatAxis) {
    Graph g("t");
    auto* n = g.create_node(OpCode::Concat, "c");
    analysis::ShapeInferenceEngine eng;

    n->set_attr("axis", int64_t{0});
    auto r = eng.infer_node(*n, {Shape{2, 3}, Shape{2, 3}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({4, 3}));

    n->set_attr("axis", int64_t{-1});
    r = eng.infer_node(*n, {Shape{2, 3}, Shape{2, 3}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({2, 6}));

    auto bad = eng.infer_node(*n, {Shape{2, 3}, Shape{3, 3}});
    EXPECT_FALSE(bad.is_ok());
}

TEST(ShapeInference, ReshapeFromConstantInput) {
    Graph g("t");
    auto* data = g.create_value("d");
    data->set_type({DataType::Float32, DataType::Float32, Shape{2, 6}, Layout::Linear});
    auto* shp = g.create_value("s");
    shp->set_type({DataType::Int64, DataType::Int64, Shape{2}, Layout::Linear});
    const int64_t target[] = {3, -1};
    std::vector<std::byte> bytes(sizeof(target));
    std::memcpy(bytes.data(), target, sizeof(target));
    shp->set_constant_data(std::move(bytes));

    auto* n = g.create_node(OpCode::Reshape, "r");
    n->add_input(data); n->add_input(shp);

    analysis::ShapeInferenceEngine eng;
    auto r = eng.infer_node(*n, {Shape{2, 6}, Shape{2}});
    ASSERT_TRUE(r.is_ok()) << r.status().message();
    EXPECT_EQ(r.value()[0], Shape({3, 4}));
}

TEST(ShapeInference, SliceClampAndSteps) {
    Graph g("t");
    auto* n = g.create_node(OpCode::Slice, "s");
    analysis::ShapeInferenceEngine eng;

    n->set_attr<std::vector<int64_t>>("starts", {1});
    n->set_attr<std::vector<int64_t>>("ends", {100});
    n->set_attr<std::vector<int64_t>>("axes", {1});
    auto r = eng.infer_node(*n, {Shape{2, 5}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({2, 4}));

    n->set_attr<std::vector<int64_t>>("starts", {0});
    n->set_attr<std::vector<int64_t>>("ends", {5});
    n->set_attr<std::vector<int64_t>>("steps", {2});
    r = eng.infer_node(*n, {Shape{2, 5}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({2, 3}));
}

TEST(ShapeInference, PadShape) {
    Graph g("t");
    auto* n = g.create_node(OpCode::Pad, "p");
    n->set_attr<std::vector<int64_t>>("pads", {0, 1, 1, 0});
    analysis::ShapeInferenceEngine eng;
    auto r = eng.infer_node(*n, {Shape{2, 3}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({3, 4}));
}

TEST(ShapeInference, GatherShape) {
    Graph g("t");
    auto* n = g.create_node(OpCode::Gather, "g");
    analysis::ShapeInferenceEngine eng;
    auto r = eng.infer_node(*n, {Shape{4, 3}, Shape{2}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({2, 3}));
}

TEST(ShapeInference, SplitShapes) {
    Graph g("t");
    auto* n = g.create_node(OpCode::Split, "s");
    auto* o1 = g.create_value("o1");
    auto* o2 = g.create_value("o2");
    n->add_output(o1); n->add_output(o2);
    o1->set_producer(n); o2->set_producer(n);
    n->set_attr("axis", int64_t{1});

    analysis::ShapeInferenceEngine eng;
    auto r = eng.infer_node(*n, {Shape{2, 6}});
    ASSERT_TRUE(r.is_ok());
    ASSERT_EQ(r.value().size(), 2);
    EXPECT_EQ(r.value()[0], Shape({2, 3}));
    EXPECT_EQ(r.value()[1], Shape({2, 3}));

    n->set_attr<std::vector<int64_t>>("split", {2, 4});
    r = eng.infer_node(*n, {Shape{2, 6}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({2, 2}));
    EXPECT_EQ(r.value()[1], Shape({2, 4}));
}

TEST(ShapeInference, ConvSpatialDims) {
    Graph g("t");
    auto* n = g.create_node(OpCode::Conv, "c");
    n->set_attr<std::vector<int64_t>>("strides", {2, 2});
    n->set_attr<std::vector<int64_t>>("pads", {1, 1});
    analysis::ShapeInferenceEngine eng;
    auto r = eng.infer_node(*n, {Shape{1, 3, 8, 8}, Shape{16, 3, 3, 3}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({1, 16, 4, 4}));
}

TEST(ShapeInference, ConvTransposeSpatialDims) {
    Graph g("t");
    auto* n = g.create_node(OpCode::ConvTranspose, "ct");
    n->set_attr<std::vector<int64_t>>("strides", {2, 2});
    n->set_attr<std::vector<int64_t>>("pads", {1, 1});
    analysis::ShapeInferenceEngine eng;
    auto r = eng.infer_node(*n, {Shape{1, 16, 4, 4}, Shape{16, 3, 3, 3}});
    ASSERT_TRUE(r.is_ok());
    EXPECT_EQ(r.value()[0], Shape({1, 3, 7, 7}));
}

TEST(ShapeInference, ReshapeAttribute) {
    auto g = std::make_unique<Graph>("reshape_test");
    auto* x = g->create_value("x");
    x->set_type({DataType::Float32, DataType::Float32, Shape{4, 4}, Layout::Linear});
    auto* out = g->create_value("out");
    out->set_type({DataType::Float32, DataType::Float32, Shape{}, Layout::Linear});
    g->add_input(x);

    auto* n = g->create_node(OpCode::Reshape, "reshape");
    n->set_attr<std::vector<int64_t>>("shape", {2, 8});
    n->add_input(x); n->add_output(out);
    out->set_producer(n); x->add_consumer(n);
    g->add_output(out);

    analysis::ShapeInferenceEngine eng;
    EXPECT_TRUE(eng.infer(*g).is_ok());
    EXPECT_EQ(out->shape()[0], 2);
    EXPECT_EQ(out->shape()[1], 8);
}
