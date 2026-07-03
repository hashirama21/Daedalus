// daedalus/runtime/session.cpp

#include "daedalus/runtime/session.hpp"
#include "daedalus/parser/onnx_parser.hpp"
#include "daedalus/analysis/shape_inference.hpp"
#include "daedalus/core/logger.hpp"
#include "daedalus/cpu/eval.hpp"
#include "daedalus/optimizer/passes/algebraic_simplification.hpp"
#include "daedalus/optimizer/passes/bn_fold.hpp"
#include "daedalus/optimizer/passes/constant_folding.hpp"
#include "daedalus/optimizer/passes/conv_bn_relu_fusion.hpp"
#include "daedalus/optimizer/passes/cse.hpp"
#include "daedalus/optimizer/passes/dead_node_elimination.hpp"
#include "daedalus/optimizer/passes/identity_elimination.hpp"

#include <algorithm>
#include <chrono>

namespace daedalus::runtime {

// Arena is not allocated in the constructor; it is created in prepare() once
// the memory plan knows the exact byte count.
InferenceSession::InferenceSession(SessionOptions opts)
    : opts_(std::move(opts))
{}

core::Status InferenceSession::load_onnx(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path))
        return core::Status::parse_error("File not found: " + path.string());
    DAEDALUS_LOG_INFO("[Session] Loading ONNX model: {}", path.string());
    parser::OnnxParser parser;
    DAEDALUS_ASSIGN_OR_RETURN(g, parser.parse_file(path));
    set_graph(std::move(g));
    return core::Status::make_ok();
}

void InferenceSession::set_graph(std::unique_ptr<graph::Graph> g) {
    graph_    = std::move(g);
    prepared_ = false;
    arena_.reset();
    cpu_backend_.reset();  // discard any per-node kernel cache from the old graph
}

core::Status InferenceSession::optimise() {
    prepared_ = false;  // any previous prepare() result is now stale
    if (!graph_) return core::Status::invalid_argument("No graph loaded");
    if (!opts_.optimise) {
        DAEDALUS_LOG_INFO("[Session] Optimisation disabled");
        return core::Status::make_ok();
    }

    DAEDALUS_LOG_INFO("[Session] Shape inference");
    analysis::ShapeInferenceEngine shape_engine;
    DAEDALUS_RETURN_IF_ERROR(shape_engine.infer(*graph_));

    DAEDALUS_LOG_INFO("[Session] Optimisation pipeline");
    // LayoutOptimization stays opt-in: transpose insertion is not
    // implemented yet, so the metadata rewrite would lie about the data.
    optimizer::PassPipeline pipeline("default");
    pipeline
        .add<optimizer::passes::ConstantFoldingPass>(
            optimizer::passes::ConstantFoldingPass::NodeEvaluator{&cpu::evaluate_node})
        .add<optimizer::passes::IdentityEliminationPass>()
        .add<optimizer::passes::AlgebraicSimplificationPass>()
        .add<optimizer::passes::CSEPass>()
        .add<optimizer::passes::ConvBnReluFusionPass>()
        .add<optimizer::passes::BatchNormFoldPass>()
        .add<optimizer::passes::DeadNodeEliminationPass>();

    DAEDALUS_ASSIGN_OR_RETURN(stats, pipeline.run_to_fixpoint(*graph_));

    DAEDALUS_LOG_INFO("[Session] Optimisation done: {} iterations, {} pass runs",
        stats.iterations, stats.passes.size());
    return core::Status::make_ok();
}

// Prepare (internal): memory plan → arena allocation → execution schedule.
core::Status InferenceSession::prepare() {
    if (prepared_) return core::Status::make_ok();
    if (!graph_)   return core::Status::invalid_argument("No graph loaded");

    // Constant values are bound directly to their data; a Constant without
    // data would silently feed zeros to downstream kernels.
    for (const auto& n : graph_->nodes()) {
        if (n->is_dead() || n->op() != graph::OpCode::Constant) continue;
        for (auto* v : n->outputs())
            if (!v->has_constant_data())
                return core::Status::invalid_argument(
                    "Constant value '" + v->name() + "' has no materialised data");
    }

    DAEDALUS_LOG_INFO("[Session] Memory planning");
    memory::MemoryPlanner planner;
    DAEDALUS_ASSIGN_OR_RETURN(mp, planner.plan(*graph_));
    memory_plan_ = std::move(mp);

    // Kernel scratch (e.g. Conv im2col) lives past the planned-tensor prefix.
    std::size_t scratch = 0;
    for (const auto& n : graph_->nodes()) {
        if (n->is_dead() || n->op() == graph::OpCode::Constant) continue;
        if (auto k = cpu::KernelRegistry::instance().create(n->op()))
            scratch = std::max(scratch, k->scratch_bytes(*n));
    }

    const std::size_t arena_bytes =
        std::max(memory_plan_.total_bytes + scratch, std::size_t{64});
    DAEDALUS_LOG_INFO("[Session] Arena: {} bytes ({} allocations, {} scratch)",
        arena_bytes, memory_plan_.allocations.size(), scratch);
    arena_ = std::make_unique<memory::ArenaAllocator>(arena_bytes);
    arena_->reserve_prefix(memory_plan_.total_bytes);

    DAEDALUS_LOG_INFO("[Session] Scheduling");
    scheduler::TopologicalScheduler sched;
    DAEDALUS_ASSIGN_OR_RETURN(ep, sched.schedule(*graph_));
    exec_plan_ = std::move(ep);

    prepared_ = true;
    DAEDALUS_LOG_INFO("[Session] Ready: {} execution steps", exec_plan_.steps.size());
    return core::Status::make_ok();
}

// Build the value_id → pointer map that the backend uses to dispatch each kernel.
// Intermediate tensors come from the arena; graph inputs/outputs are external
// pointers supplied by the caller (zero-copy).
cpu::TensorBindings InferenceSession::build_bindings(
    std::span<Tensor> inputs,
    std::span<Tensor> outputs)
{
    cpu::TensorBindings bindings;
    bindings.reserve(memory_plan_.allocations.size());

    // Place all planned values in the arena at their computed offsets.
    for (auto& alloc : memory_plan_.allocations) {
        if (alloc.size > 0)
            bindings[alloc.value_id] = arena_->at(alloc.offset);
    }

    // Constants (weights, folded scalars) are bound to their own storage.
    for (const auto& n : graph_->nodes()) {
        if (n->is_dead() || n->op() != graph::OpCode::Constant) continue;
        for (auto* v : n->outputs())
            if (v->has_constant_data())
                bindings[v->id()] = v->constant_data();
    }

    // Override graph inputs with the caller's pointers (no memcpy needed).
    const auto& graph_inputs = graph_->inputs();
    for (std::size_t i = 0; i < inputs.size() && i < graph_inputs.size(); ++i)
        bindings[graph_inputs[i]->id()] = inputs[i].data();

    // Override graph outputs with the caller's pre-allocated output buffers.
    const auto& graph_outputs = graph_->outputs();
    for (std::size_t i = 0; i < outputs.size() && i < graph_outputs.size(); ++i)
        bindings[graph_outputs[i]->id()] = outputs[i].data();

    return bindings;
}

core::Status InferenceSession::run(std::span<Tensor> inputs, std::span<Tensor> outputs) {
    if (!graph_) return core::Status::invalid_argument("No graph loaded");
    if (inputs.size() != graph_->inputs().size())
        return core::Status::invalid_argument(
            "run: expected " + std::to_string(graph_->inputs().size()) +
            " inputs, got " + std::to_string(inputs.size()));
    if (outputs.size() != graph_->outputs().size())
        return core::Status::invalid_argument(
            "run: expected " + std::to_string(graph_->outputs().size()) +
            " outputs, got " + std::to_string(outputs.size()));
    DAEDALUS_RETURN_IF_ERROR(prepare());

    if (opts_.enable_profiler) profiler_.reset();
    arena_->reset();

    auto bindings = build_bindings(inputs, outputs);

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    DAEDALUS_RETURN_IF_ERROR(
        cpu_backend_.execute(exec_plan_, *arena_, bindings, opts_.num_threads));
    auto elapsed_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();

    if (opts_.enable_profiler)
        profiler_.record("inference_total", elapsed_us);

    DAEDALUS_LOG_DEBUG("[Session] Inference: {:.3f} ms", elapsed_us / 1000.0);
    return core::Status::make_ok();
}

} // namespace daedalus::runtime
