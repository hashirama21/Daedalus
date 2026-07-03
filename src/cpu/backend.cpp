// daedalus/cpu/backend.cpp

#include "daedalus/cpu/backend.hpp"
#include "daedalus/cpu/kernels/conv.hpp"
#include "daedalus/cpu/kernels/elementwise.hpp"
#include "daedalus/cpu/kernels/matmul.hpp"
#include "daedalus/cpu/kernels/normalization.hpp"
#include "daedalus/cpu/kernels/pooling.hpp"
#include "daedalus/cpu/kernels/reduce.hpp"
#include "daedalus/cpu/kernels/shape_ops.hpp"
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
        std::size_t count = 0;
        auto add = [&reg, &count](graph::OpCode op, auto factory) {
            reg.register_kernel(op, std::move(factory));
            ++count;
        };

        add(graph::OpCode::Add,     [] { return std::make_unique<kernels::AddKernel>(); });
        add(graph::OpCode::Sub,     [] { return std::make_unique<kernels::SubKernel>(); });
        add(graph::OpCode::Mul,     [] { return std::make_unique<kernels::MulKernel>(); });
        add(graph::OpCode::Div,     [] { return std::make_unique<kernels::DivKernel>(); });
        add(graph::OpCode::Neg,     [] { return std::make_unique<kernels::NegKernel>(); });
        add(graph::OpCode::Abs,     [] { return std::make_unique<kernels::AbsKernel>(); });
        add(graph::OpCode::Sqrt,    [] { return std::make_unique<kernels::SqrtKernel>(); });
        add(graph::OpCode::Exp,     [] { return std::make_unique<kernels::ExpKernel>(); });
        add(graph::OpCode::Log,     [] { return std::make_unique<kernels::LogKernel>(); });

        add(graph::OpCode::Relu,      [] { return std::make_unique<kernels::ReluKernel>(); });
        add(graph::OpCode::Relu6,     [] { return std::make_unique<kernels::Relu6Kernel>(); });
        add(graph::OpCode::Sigmoid,   [] { return std::make_unique<kernels::SigmoidKernel>(); });
        add(graph::OpCode::Tanh,      [] { return std::make_unique<kernels::TanhKernel>(); });
        add(graph::OpCode::Gelu,      [] { return std::make_unique<kernels::GeluKernel>(); });
        add(graph::OpCode::Silu,      [] { return std::make_unique<kernels::SiluKernel>(); });
        add(graph::OpCode::HardSwish, [] { return std::make_unique<kernels::HardSwishKernel>(); });
        add(graph::OpCode::LeakyRelu, [] { return std::make_unique<kernels::LeakyReluKernel>(); });
        add(graph::OpCode::Prelu,     [] { return std::make_unique<kernels::PreluKernel>(); });

        add(graph::OpCode::MatMul,  [] { return std::make_unique<kernels::NaiveMatMulKernel>(); });
        add(graph::OpCode::Gemm,    [] { return std::make_unique<kernels::GemmKernel>(); });

        add(graph::OpCode::Softmax,    [] { return std::make_unique<kernels::SoftmaxKernel>(); });
        add(graph::OpCode::LogSoftmax, [] { return std::make_unique<kernels::LogSoftmaxKernel>(); });

        add(graph::OpCode::Conv,            [] { return std::make_unique<kernels::Conv2dKernel>(); });
        add(graph::OpCode::FusedConvBnRelu, [] { return std::make_unique<kernels::Conv2dKernel>(); });
        add(graph::OpCode::ConvTranspose,   [] { return std::make_unique<kernels::ConvTransposeKernel>(); });
        add(graph::OpCode::BatchNorm,       [] { return std::make_unique<kernels::BatchNormKernel>(); });
        add(graph::OpCode::LayerNorm,       [] { return std::make_unique<kernels::LayerNormKernel>(); });
        add(graph::OpCode::InstanceNorm,    [] { return std::make_unique<kernels::InstanceNormKernel>(); });
        add(graph::OpCode::GroupNorm,       [] { return std::make_unique<kernels::GroupNormKernel>(); });

        add(graph::OpCode::MaxPool,       [] { return std::make_unique<kernels::MaxPool2dKernel>(); });
        add(graph::OpCode::AvgPool,       [] { return std::make_unique<kernels::AvgPool2dKernel>(); });
        add(graph::OpCode::GlobalAvgPool, [] { return std::make_unique<kernels::GlobalAvgPoolKernel>(); });
        add(graph::OpCode::GlobalMaxPool, [] { return std::make_unique<kernels::GlobalMaxPoolKernel>(); });

        add(graph::OpCode::Reshape,   [] { return std::make_unique<kernels::CopyKernel>(); });
        add(graph::OpCode::Flatten,   [] { return std::make_unique<kernels::CopyKernel>(); });
        add(graph::OpCode::Squeeze,   [] { return std::make_unique<kernels::CopyKernel>(); });
        add(graph::OpCode::Unsqueeze, [] { return std::make_unique<kernels::CopyKernel>(); });
        add(graph::OpCode::Identity,  [] { return std::make_unique<kernels::CopyKernel>(); });
        add(graph::OpCode::Transpose, [] { return std::make_unique<kernels::TransposeKernel>(); });
        add(graph::OpCode::Concat,    [] { return std::make_unique<kernels::ConcatKernel>(); });
        add(graph::OpCode::Slice,     [] { return std::make_unique<kernels::SliceKernel>(); });
        add(graph::OpCode::Pad,       [] { return std::make_unique<kernels::PadKernel>(); });
        add(graph::OpCode::Gather,    [] { return std::make_unique<kernels::GatherKernel>(); });
        add(graph::OpCode::Split,     [] { return std::make_unique<kernels::SplitKernel>(); });

        add(graph::OpCode::ReduceSum,  [] { return std::make_unique<kernels::ReduceKernel>(kernels::ReduceOp::Sum,  "cpu::ReduceSum");  });
        add(graph::OpCode::ReduceMean, [] { return std::make_unique<kernels::ReduceKernel>(kernels::ReduceOp::Mean, "cpu::ReduceMean"); });
        add(graph::OpCode::ReduceMax,  [] { return std::make_unique<kernels::ReduceKernel>(kernels::ReduceOp::Max,  "cpu::ReduceMax");  });
        add(graph::OpCode::ReduceMin,  [] { return std::make_unique<kernels::ReduceKernel>(kernels::ReduceOp::Min,  "cpu::ReduceMin");  });

        DAEDALUS_LOG_INFO("[CpuBackend] {} kernels registered", count);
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
