// examples/02_run_optimizer.cpp
// Demonstrates the optimisation pipeline on a graph with dead nodes.

#include "daedalus/graph/graph.hpp"
#include "daedalus/optimizer/passes/dead_node_elimination.hpp"
#include "daedalus/optimizer/passes/constant_folding.hpp"
#include "daedalus/optimizer/passes/conv_bn_relu_fusion.hpp"
#include "daedalus/optimizer/pipeline.hpp"
#include "daedalus/core/logger.hpp"

#include <iostream>

int main() {
    using namespace daedalus;
    using namespace daedalus::graph;

    DAEDALUS_LOG_INFO("=== Example 02: Optimizer Pipeline ===");

    auto g = std::make_unique<Graph>("conv_bn_relu");

    auto mk = [&](const char* nm, std::initializer_list<int64_t> dims) -> Value* {
        auto* v = g->create_value(nm);
        v->set_type({core::DataType::Float32, core::DataType::Float32,
                     core::Shape(dims), core::Layout::NCHW});
        return v;
    };

    auto* x    = mk("x",  {1, 3, 224, 224});
    auto* c1   = mk("c1", {1, 64, 112, 112});
    auto* bn1  = mk("bn1",{1, 64, 112, 112});
    auto* r1   = mk("r1", {1, 64, 112, 112});
    auto* dead = mk("dead",{1, 64, 112, 112});
    auto* scale = mk("scale", {64});
    auto* bias  = mk("bias",  {64});
    auto* mean  = mk("mean",  {64});
    auto* var   = mk("var",   {64});

    g->add_input(x);
    g->add_input(scale); g->add_input(bias);
    g->add_input(mean);  g->add_input(var);

    auto wire = [](Node* n, std::initializer_list<Value*> ins, Value* out) {
        for (auto* v : ins) { n->add_input(v); v->add_consumer(n); }
        n->add_output(out); out->set_producer(n);
    };

    auto* n_conv = g->create_node(OpCode::Conv,      "conv1");
    auto* n_bn   = g->create_node(OpCode::BatchNorm, "bn1");
    auto* n_relu = g->create_node(OpCode::Relu,      "relu1");
    auto* n_dead = g->create_node(OpCode::Relu,      "dead_relu");

    wire(n_conv, {x},  c1);
    wire(n_bn,   {c1, scale, bias, mean, var}, bn1);
    wire(n_relu, {bn1},r1);
    wire(n_dead, {c1}, dead);  // dead: no consumer that reaches output

    g->add_output(r1);

    std::cout << "Before:\n" << g->debug_string() << "\n";

    optimizer::PassPipeline pipeline("example");
    pipeline
        .add<optimizer::passes::ConstantFoldingPass>()
        .add<optimizer::passes::ConvBnReluFusionPass>()
        .add<optimizer::passes::DeadNodeEliminationPass>();

    auto stats = pipeline.run_to_fixpoint(*g);
    if (!stats.is_ok()) {
        DAEDALUS_LOG_ERROR("Pipeline error: {}", stats.status().message());
        return 1;
    }

    std::cout << "After:\n" << g->debug_string() << "\n";

    std::cout << "Pass summary:\n";
    for (auto& p : stats.value().passes)
        std::cout << "  " << p.name << ": changed=" << p.changed
                  << " removed=" << p.nodes_removed
                  << " fused=" << p.nodes_fused
                  << " (" << p.elapsed_ms << " ms)\n";

    return 0;
}
