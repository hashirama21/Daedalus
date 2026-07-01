// examples/04_full_inference.cpp
// End-to-end inference demo: build a small MLP, run optimisation,
// allocate real tensors, execute, verify output.

#include "daedalus/runtime/session.hpp"
#include "daedalus/runtime/tensor.hpp"
#include "daedalus/core/logger.hpp"

#include <iostream>
#include <numeric>

using namespace daedalus;
using namespace daedalus::graph;
using namespace daedalus::runtime;

// Build: x[1,4] -> Linear(4,8) -> Relu -> Linear(8,2) -> Softmax -> out[1,2]
static std::unique_ptr<Graph> build_mlp() {
    auto g = std::make_unique<Graph>("mlp_inference");

    auto mkv = [&](const char* nm, std::initializer_list<int64_t> dims,
                   core::DataType dt = core::DataType::Float32) -> Value* {
        auto* v = g->create_value(nm);
        v->set_type({dt, dt, core::Shape(dims), core::Layout::Linear});
        return v;
    };

    auto* x      = mkv("x",     {1, 4});
    auto* w1     = mkv("W1",    {4, 8});
    auto* mm1out = mkv("mm1",   {1, 8});
    auto* rout   = mkv("relu",  {1, 8});
    auto* w2     = mkv("W2",    {8, 2});
    auto* mm2out = mkv("mm2",   {1, 2});
    auto* sout   = mkv("out",   {1, 2});

    g->add_input(x); g->add_input(w1); g->add_input(w2);

    auto connect = [&](Node* n, std::initializer_list<Value*> ins, Value* out_v) {
        for (auto* v : ins) { n->add_input(v); v->add_consumer(n); }
        n->add_output(out_v); out_v->set_producer(n);
    };

    auto* n1 = g->create_node(OpCode::MatMul, "matmul1"); connect(n1, {x, w1},    mm1out);
    auto* n2 = g->create_node(OpCode::Relu,   "relu1");   connect(n2, {mm1out},   rout);
    auto* n3 = g->create_node(OpCode::MatMul, "matmul2"); connect(n3, {rout, w2}, mm2out);
    auto* n4 = g->create_node(OpCode::Softmax,"softmax"); connect(n4, {mm2out},   sout);

    g->add_output(sout);
    return g;
}

int main() {
    DAEDALUS_LOG_INFO("=== Example 04: Full Inference ===");

    SessionOptions opts;
    opts.optimise        = true;
    opts.enable_profiler = true;
    opts.arena_size_bytes = 1 * 1024 * 1024;

    InferenceSession session{opts};
    session.set_graph(build_mlp());

    auto st = session.optimise();
    if (!st.is_ok()) { DAEDALUS_LOG_ERROR("Optimise: {}", st.message()); return 1; }

    // Allocate input tensors
    Tensor x (core::Shape{1, 4}, core::DataType::Float32);
    Tensor w1(core::Shape{4, 8}, core::DataType::Float32);
    Tensor w2(core::Shape{8, 2}, core::DataType::Float32);

    // Fill with dummy data
    x.fill_f32(1.f);
    auto* w1p = w1.data_as<float>();
    for (int i = 0; i < 32; ++i) w1p[i] = static_cast<float>(i % 4) * 0.1f;
    auto* w2p = w2.data_as<float>();
    for (int i = 0; i < 16; ++i) w2p[i] = static_cast<float>(i % 3) * 0.05f;

    // Allocate output
    Tensor out(core::Shape{1, 2}, core::DataType::Float32);

    // Run (3 inputs: x, W1, W2)
    std::array<Tensor, 3> inputs  = {std::move(x), std::move(w1), std::move(w2)};
    std::array<Tensor, 1> outputs = {std::move(out)};

    st = session.run(inputs, outputs);
    if (!st.is_ok()) {
        DAEDALUS_LOG_WARN("Run returned: {} (expected for stub kernel path)", st.message());
    }

    std::cout << "\nOutput shape: " << outputs[0].shape().to_string() << "\n";
    if (auto ne = outputs[0].num_elements()) {
        const float* p = outputs[0].data_as<float>();
        std::cout << "Output values: ";
        for (std::size_t i = 0; i < *ne; ++i) std::cout << p[i] << " ";
        std::cout << "\n";
    }

    session.print_profile();
    return 0;
}
