#pragma once

// daedalus/cpu/kernels/softmax.hpp
// Numerically stable softmax / log-softmax. Only axis == last dimension
// is implemented; any other axis returns Unimplemented.

#include "daedalus/cpu/kernel.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace daedalus::cpu::kernels {

namespace detail {

struct SoftmaxDims {
    std::size_t rows = 0;
    std::size_t cols = 0;
};

inline core::Result<SoftmaxDims>
softmax_dims(const KernelContext& ctx, std::string_view op)
{
    if (ctx.inputs.empty() || ctx.outputs.empty())
        return core::Status::invalid_argument(std::string(op) + ": need 1 input, 1 output");
    if (!ctx.node || ctx.node->inputs().empty() || ctx.node->outputs().empty())
        return core::Status::invalid_argument(std::string(op) + ": node arity mismatch");

    const auto& shape = ctx.node->output(0)->shape();
    if (shape.rank() == 0)
        return core::Status::shape_error(std::string(op) + ": scalar input");
    if (ctx.node->input(0)->shape() != shape)
        return core::Status::shape_error(std::string(op) + ": input/output shape mismatch");

    auto ne = shape.num_elements();
    if (!ne) return core::Status::shape_error(std::string(op) + ": dynamic shape at runtime");

    // ONNX default axis is -1 (last dimension); anything else is unimplemented.
    const auto last_axis = static_cast<int64_t>(shape.rank()) - 1;
    if (ctx.node->has_attr("axis")) {
        const int64_t axis = ctx.node->attr<int64_t>("axis");
        if (axis != last_axis && axis != -1)
            return core::Status::unimplemented(
                std::string(op) + ": only axis == last dimension is supported, got axis=" +
                std::to_string(axis));
    }

    const auto cols = static_cast<std::size_t>(shape[shape.rank() - 1]);
    return SoftmaxDims{.rows = *ne / cols, .cols = cols};
}

} // namespace detail

template <bool kLog>
class SoftmaxKernelImpl final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override {
        return kLog ? "cpu::LogSoftmax" : "cpu::Softmax";
    }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        DAEDALUS_ASSIGN_OR_RETURN(dims, detail::softmax_dims(ctx, name()));

        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);

        for (std::size_t r = 0; r < dims.rows; ++r) {
            const float* row_in  = in  + r * dims.cols;
            float*       row_out = out + r * dims.cols;

            const float max_v = *std::max_element(row_in, row_in + dims.cols);
            float sum = 0.0f;
            for (std::size_t c = 0; c < dims.cols; ++c) {
                const float e = std::exp(row_in[c] - max_v);
                row_out[c] = kLog ? row_in[c] - max_v : e;
                sum += e;
            }
            if constexpr (kLog) {
                const float log_sum = std::log(sum);
                for (std::size_t c = 0; c < dims.cols; ++c) row_out[c] -= log_sum;
            } else {
                const float inv = 1.0f / sum;
                for (std::size_t c = 0; c < dims.cols; ++c) row_out[c] *= inv;
            }
        }
        return core::Status::make_ok();
    }
};

using SoftmaxKernel    = SoftmaxKernelImpl<false>;
using LogSoftmaxKernel = SoftmaxKernelImpl<true>;

} // namespace daedalus::cpu::kernels
