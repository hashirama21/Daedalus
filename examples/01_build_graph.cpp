// examples/01_build_graph.cpp
// Demonstrates how to manually build a computation graph and inspect it.
// This is the first step before adding parser, optimizer, and runtime.

#include "daedalus/core/logger.hpp"
#include "daedalus/graph/graph.hpp"

#include <iostream>

int main() {
    using namespace daedalus;
    using namespace daedalus::graph;

    // - Build a simple MLP block: x → Linear → Relu → Linear → Softmax -
    auto g = std::make_unique<Graph>("mlp_block");

    auto make_val = [&](const char* name, std::initializer_list<int64_t> dims,
                        core::DataType dt = core::DataType::Float32) -> Value* {
        auto* v = g->create_value(name);
        v->set_type({dt, dt, core::Shape(dims), core::Layout::Linear});
        return v;
    };

    // Values
    auto* x       = make_val("x",       {1, 512});
    auto* w1      = make_val("W1",      {512, 256});
    auto* b1      = make_val("b1",      {256});
    auto* mm1_out = make_val("mm1_out", {1, 256});
    auto* relu_out= make_val("relu_out",{1, 256});
    auto* w2      = make_val("W2",      {256, 10});
    auto* mm2_out = make_val("mm2_out", {1, 10});
    auto* out     = make_val("out",     {1, 10});

    g->add_input(x);
    g->add_input(w1);
    g->add_input(b1);
    g->add_input(w2);

    auto wire = [](Node* n, std::initializer_list<Value*> ins, Value* out_v) {
        for (auto* v : ins) { n->add_input(v); v->add_consumer(n); }
        n->add_output(out_v); out_v->set_producer(n);
    };

    auto* n_mm1   = g->create_node(OpCode::Gemm,    "gemm1");
    auto* n_relu  = g->create_node(OpCode::Relu,    "relu1");
    auto* n_mm2   = g->create_node(OpCode::Gemm,    "gemm2");
    auto* n_sm    = g->create_node(OpCode::Softmax, "softmax");

    wire(n_mm1,  {x, w1, b1}, mm1_out);
    wire(n_relu, {mm1_out},   relu_out);
    wire(n_mm2,  {relu_out, w2}, mm2_out);
    wire(n_sm,   {mm2_out},   out);

    g->add_output(out);

    // - Print -
    std::cout << g->debug_string() << "\n";

    auto topo_r = g->topological_order();
    if (!topo_r.is_ok()) { std::cerr << topo_r.status().message() << "\n"; return 1; }
    std::cout << "Topological order:\n";
    for (auto* n : topo_r.value())
        std::cout << "  " << to_string(n->op()) << " [" << n->name() << "]\n";

    return 0;
}
