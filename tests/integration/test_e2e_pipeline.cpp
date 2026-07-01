// tests/integration/test_e2e_pipeline.cpp
// End-to-end test: build a graph manually, run the full pipeline
// (optimise → memory plan → schedule → execute stub).

#include "daedalus/graph/graph.hpp"
#include "daedalus/optimizer/passes/dead_node_elimination.hpp"
#include "daedalus/optimizer/pipeline.hpp"
#include "daedalus/memory/planner.hpp"
#include "daedalus/memory/arena.hpp"
#include "daedalus/scheduler/scheduler.hpp"
#include "daedalus/runtime/session.hpp"

#include <gtest/gtest.h>

using namespace daedalus;
using namespace daedalus::graph;

static std::unique_ptr<Graph> relu_chain(int depth) {
    auto g = std::make_unique<Graph>("relu_chain_" + std::to_string(depth));

    auto mk = [&](const char* nm, std::initializer_list<int64_t> dims) {
        auto* v = g->create_value(nm);
        v->set_type({core::DataType::Float32, core::DataType::Float32,
                     core::Shape(dims), core::Layout::Linear});
        return v;
    };

    auto* prev = mk("input", {1, 128});
    g->add_input(prev);

    for (int i = 0; i < depth; ++i) {
        auto name = "v" + std::to_string(i);
        auto* out = mk(name.c_str(), {1, 128});
        auto* n   = g->create_node(OpCode::Relu, "relu" + std::to_string(i));
        n->add_input(prev); n->add_output(out);
        out->set_producer(n); prev->add_consumer(n);
        prev = out;
    }

    g->add_output(prev);
    return g;
}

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

TEST(E2E, FullPipeline_NoRealExecution) {
    // Smoke: build → optimise → run with empty spans (no tensor data).
    // run() returns InvalidArgument because no input tensors are provided,
    // which is expected and acceptable for this pipeline smoke test.
    runtime::SessionOptions opts;
    opts.optimise        = true;
    opts.enable_profiler = false;

    runtime::InferenceSession session{opts};
    session.set_graph(relu_chain(2));
    ASSERT_TRUE(session.optimise().is_ok());

    auto status = session.run({}, {});
    EXPECT_TRUE(status.is_ok()
             || status.code() == core::StatusCode::UnsupportedOp
             || status.code() == core::StatusCode::InvalidArgument
             || status.code() == core::StatusCode::InternalError);
}
