#pragma once
// daedalus/runtime/session.hpp
// InferenceSession: top-level public API.
// Loads a model, runs the optimisation pipeline, and executes inference.

#include "daedalus/core/status.hpp"
#include "daedalus/cpu/backend.hpp"
#include "daedalus/graph/graph.hpp"
#include "daedalus/memory/arena.hpp"
#include "daedalus/memory/planner.hpp"
#include "daedalus/optimizer/pipeline.hpp"
#include "daedalus/profiler/profiler.hpp"
#include "daedalus/runtime/tensor.hpp"
#include "daedalus/scheduler/scheduler.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace daedalus::runtime {

// ---- SessionOptions ---------------------------------------------------------
struct SessionOptions {
    int          num_threads     = 1;
    bool         enable_profiler = false;
    bool         optimise        = true;
    core::Device target_device   = core::Device::CPU;
    // Arena is sized to the memory plan — this field is intentionally removed.
    // Use MemoryPlanner to see the actual allocation.
};

// ---- InferenceSession -------------------------------------------------------
class InferenceSession {
public:
    explicit InferenceSession(SessionOptions opts = {});
    ~InferenceSession() = default;

    InferenceSession(const InferenceSession&)            = delete;
    InferenceSession& operator=(const InferenceSession&) = delete;

    // ---- Load ---------------------------------------------------------------
    [[nodiscard]] core::Status load_onnx(const std::filesystem::path& path);

    // Inject a pre-built graph (useful for unit testing without a .onnx file).
    void set_graph(std::unique_ptr<graph::Graph> g);

    // ---- Optimise -----------------------------------------------------------
    [[nodiscard]] core::Status optimise();

    // ---- Run ----------------------------------------------------------------
    // inputs  : external Tensors in the order of graph.inputs()
    // outputs : pre-allocated Tensors in the order of graph.outputs()
    [[nodiscard]] core::Status run(std::span<Tensor> inputs, std::span<Tensor> outputs);

    // Convenience: single-input / single-output
    [[nodiscard]] core::Status run(Tensor& input, Tensor& output) {
        std::array<Tensor*, 1> ins  = {&input};
        std::array<Tensor*, 1> outs = {&output};
        auto in_span  = std::span<Tensor>(&input, 1);
        auto out_span = std::span<Tensor>(&output, 1);
        return run(in_span, out_span);
    }

    // ---- Introspection ------------------------------------------------------
    [[nodiscard]] const graph::Graph*      graph()    const noexcept { return graph_.get(); }
    [[nodiscard]] const profiler::Profiler& profiler() const noexcept { return profiler_; }
    void print_profile() const { profiler_.print_summary(); }

private:
    [[nodiscard]] core::Status prepare();
    [[nodiscard]] cpu::TensorBindings build_bindings(
        std::span<Tensor> inputs, std::span<Tensor> outputs);

    SessionOptions                   opts_;
    std::unique_ptr<graph::Graph>    graph_;
    memory::MemoryPlan               memory_plan_;
    scheduler::ExecutionPlan         exec_plan_;
    std::unique_ptr<memory::ArenaAllocator> arena_;
    cpu::CpuBackend                  cpu_backend_;
    profiler::Profiler               profiler_;
    bool                             prepared_ = false;
};

} // namespace daedalus::runtime
