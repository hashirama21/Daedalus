#pragma once

// daedalus/cpu/kernels/softmax.hpp
// Numerically stable softmax: exp(x - max(x)) / sum(exp(x - max(x)))

#include "daedalus/cpu/kernel.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace daedalus::cpu::kernels {

class SoftmaxKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Softmax"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty())
            return core::Status::invalid_argument("Softmax: need 1 input, 1 output");

        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);

        auto ne_opt = ctx.node->output(0)->shape().num_elements();
        if (!ne_opt) return core::Status::shape_error("Softmax: dynamic shape");
        const std::size_t n = *ne_opt;

        // Axis is the last dimension by default.
        int64_t axis_size = ctx.node->output(0)->shape()[ctx.node->output(0)->shape().rank()-1];
        const std::size_t rows = n / static_cast<std::size_t>(axis_size);
        const std::size_t cols = static_cast<std::size_t>(axis_size);

        for (std::size_t r = 0; r < rows; ++r) {
            const float* row_in  = in  + r * cols;
            float*       row_out = out + r * cols;

            // Stable: subtract max
            float max_v = *std::max_element(row_in, row_in + cols);
            float sum   = 0.0f;
            for (std::size_t c = 0; c < cols; ++c) {
                row_out[c] = std::exp(row_in[c] - max_v);
                sum += row_out[c];
            }
            for (std::size_t c = 0; c < cols; ++c) row_out[c] /= sum;
        }
        return core::Status::make_ok();
    }
};

} // namespace daedalus::cpu::kernels
