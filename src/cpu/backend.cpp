// daedalus/cpu/backend.cpp

#include "daedalus/cpu/backend.hpp"
#include "daedalus/cpu/kernels/conv.hpp"
#include "daedalus/cpu/kernels/elementwise.hpp"
#include "daedalus/cpu/kernels/matmul.hpp"
#include "daedalus/cpu/kernels/pooling.hpp"
#include "daedalus/cpu/kernels/reduce.hpp"
#include "daedalus/cpu/kernels/softmax.hpp"
#include "daedalus/core/logger.hpp"

#include <mutex>

namespace daedalus::cpu {

// Kernels are registered exactly once regardless of how many CpuBackend
// instances are constructed (including concurrent construction).
CpuBackend::CpuBackend() {
    static std::once_flag registered;
    std::call_once(registered, [] {
        auto& reg = KernelRegistry::instance();

        reg.register_kernel(graph::OpCode::Add,     [] { return std::make_unique<kernels::AddKernel>(); });
        reg.register_kernel(graph::OpCode::Sub,     [] { return std::make_unique<kernels::AddKernel>(); });
        reg.register_kernel(graph::OpCode::Relu,    [] { return std::make_unique<kernels::ReluKernel>(); });
        reg.register_kernel(graph::OpCode::Relu6,   [] { return std::make_unique<kernels::ReluKernel>(); });
        reg.register_kernel(graph::OpCode::Sigmoid, [] { return std::make_unique<kernels::SigmoidKernel>(); });
        reg.register_kernel(graph::OpCode::Tanh,    [] { return std::make_unique<kernels::SigmoidKernel>(); });

        reg.register_kernel(graph::OpCode::MatMul,     [] { return std::make_unique<kernels::NaiveMatMulKernel>(); });
        reg.register_kernel(graph::OpCode::Gemm,       [] { return std::make_unique<kernels::NaiveMatMulKernel>(); });

        reg.register_kernel(graph::OpCode::Softmax,    [] { return std::make_unique<kernels::SoftmaxKernel>(); });
        reg.register_kernel(graph::OpCode::LogSoftmax, [] { return std::make_unique<kernels::SoftmaxKernel>(); });

        reg.register_kernel(graph::OpCode::Conv,    [] { return std::make_unique<kernels::Conv2dKernel>(); });

        reg.register_kernel(graph::OpCode::MaxPool,       [] { return std::make_unique<kernels::MaxPool2dKernel>(); });
        reg.register_kernel(graph::OpCode::AvgPool,       [] { return std::make_unique<kernels::AvgPool2dKernel>(); });
        reg.register_kernel(graph::OpCode::GlobalAvgPool, [] { return std::make_unique<kernels::GlobalAvgPoolKernel>(); });

        reg.register_kernel(graph::OpCode::ReduceSum,  [] { return std::make_unique<kernels::ReduceKernel>(kernels::ReduceOp::Sum,  "cpu::ReduceSum");  });
        reg.register_kernel(graph::OpCode::ReduceMean, [] { return std::make_unique<kernels::ReduceKernel>(kernels::ReduceOp::Mean, "cpu::ReduceMean"); });
        reg.register_kernel(graph::OpCode::ReduceMax,  [] { return std::make_unique<kernels::ReduceKernel>(kernels::ReduceOp::Max,  "cpu::ReduceMax");  });
        reg.register_kernel(graph::OpCode::ReduceMin,  [] { return std::make_unique<kernels::ReduceKernel>(kernels::ReduceOp::Min,  "cpu::ReduceMin");  });

        DAEDALUS_LOG_INFO("[CpuBackend] 19 kernels registered");
    });
}

core::Status CpuBackend::execute(
    const scheduler::ExecutionPlan& plan,
    memory::ArenaAllocator&         arena,
    const TensorBindings&           bindings,
    int                             num_threads)
{
    for (const auto& step : plan.steps) {
        auto status = run_node(*step.node, arena, bindings, num_threads);
        if (!status.is_ok()) {
            DAEDALUS_LOG_ERROR("[CpuBackend] Node {}/'{}' failed: {}",
                step.node->id(), to_string(step.node->op()), status.message());
            return status;
        }
    }
    return core::Status::make_ok();
}

core::Status CpuBackend::run_node(
    const graph::Node&      node,
    memory::ArenaAllocator& arena,
    const TensorBindings&   bindings,
    int                     num_threads)
{
    if (!prepared_kernels_.count(node.id())) {
        auto kernel = KernelRegistry::instance().create(node.op());
        if (!kernel)
            return core::Status::unsupported_op(
                "No CPU kernel for: " + std::string(to_string(node.op())));
        DAEDALUS_RETURN_IF_ERROR(kernel->prepare(node));
        prepared_kernels_[node.id()] = std::move(kernel);
    }

    std::vector<const void*> inputs;
    inputs.reserve(node.inputs().size());
    for (auto* v : node.inputs()) {
        auto it = bindings.find(v->id());
        if (it == bindings.end() || it->second == nullptr)
            return core::Status::internal(
                "No binding for input value " + std::to_string(v->id()) +
                " of node " + std::to_string(node.id()));
        inputs.push_back(it->second);
    }

    std::vector<void*> outputs;
    outputs.reserve(node.outputs().size());
    for (auto* v : node.outputs()) {
        auto it = bindings.find(v->id());
        if (it == bindings.end() || it->second == nullptr)
            return core::Status::internal(
                "No binding for output value " + std::to_string(v->id()) +
                " of node " + std::to_string(node.id()));
        outputs.push_back(it->second);
    }

    KernelContext ctx{
        .inputs      = inputs,
        .outputs     = outputs,
        .node        = &node,
        .arena       = &arena,
        .num_threads = num_threads,
    };

    DAEDALUS_LOG_TRACE("[CpuBackend] '{}' node {}", prepared_kernels_.at(node.id())->name(), node.id());
    return prepared_kernels_.at(node.id())->execute(ctx);
}

} // namespace daedalus::cpu
