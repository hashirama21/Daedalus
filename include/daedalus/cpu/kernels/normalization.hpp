#pragma once

// daedalus/cpu/kernels/normalization.hpp
// Inference-mode BatchNorm over channel-major layouts (NC, NCHW, ...):
//   y[n,c,*] = scale[c] * (x[n,c,*] - mean[c]) / sqrt(var[c] + eps) + bias[c]

#include "daedalus/cpu/kernel.hpp"

#include <cmath>

namespace daedalus::cpu::kernels {

class BatchNormKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::BatchNorm"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 5 || ctx.outputs.empty())
            return core::Status::invalid_argument(
                "BatchNorm: need x, scale, bias, mean, var and 1 output");
        const auto* node = ctx.node;
        if (!node || node->inputs().size() < 5 || node->outputs().empty())
            return core::Status::invalid_argument("BatchNorm: node arity mismatch");

        const auto& shape = node->input(0)->shape();
        if (!shape.fully_static())
            return core::Status::shape_error("BatchNorm: dynamic shape at runtime");
        if (shape.rank() < 2)
            return core::Status::shape_error("BatchNorm: rank < 2");
        if (node->output(0)->shape() != shape)
            return core::Status::shape_error("BatchNorm: input/output shape mismatch");

        const auto N = static_cast<std::size_t>(shape[0]);
        const auto C = static_cast<std::size_t>(shape[1]);
        std::size_t spatial = 1;
        for (std::size_t d = 2; d < shape.rank(); ++d)
            spatial *= static_cast<std::size_t>(shape[d]);

        const float eps =
            node->has_attr("epsilon") ? node->attr<float>("epsilon") : 1e-5f;

        const auto* x     = static_cast<const float*>(ctx.inputs[0]);
        const auto* scale = static_cast<const float*>(ctx.inputs[1]);
        const auto* bias  = static_cast<const float*>(ctx.inputs[2]);
        const auto* mean  = static_cast<const float*>(ctx.inputs[3]);
        const auto* var   = static_cast<const float*>(ctx.inputs[4]);
        auto*       y     = static_cast<float*>(ctx.outputs[0]);

        for (std::size_t n = 0; n < N; ++n) {
            for (std::size_t c = 0; c < C; ++c) {
                const float a = scale[c] / std::sqrt(var[c] + eps);
                const float b = bias[c] - mean[c] * a;
                const std::size_t base = (n * C + c) * spatial;
                for (std::size_t s = 0; s < spatial; ++s)
                    y[base + s] = a * x[base + s] + b;
            }
        }
        return core::Status::make_ok();
    }
};

} // namespace daedalus::cpu::kernels
