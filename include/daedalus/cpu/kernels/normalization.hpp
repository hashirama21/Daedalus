#pragma once

// daedalus/cpu/kernels/normalization.hpp
// Inference-mode BatchNorm over channel-major layouts (NC, NCHW, ...):
//   y[n,c,*] = scale[c] * (x[n,c,*] - mean[c]) / sqrt(var[c] + eps) + bias[c]

#include "daedalus/core/parallel.hpp"
#include "daedalus/cpu/kernel.hpp"

#include <algorithm>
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

        const std::size_t grain =
            std::max<std::size_t>(1, 16384 / std::max<std::size_t>(1, spatial));
        core::parallel_for(N * C, grain, ctx.num_threads,
            [&](std::size_t lo, std::size_t hi) {
                for (std::size_t nc = lo; nc < hi; ++nc) {
                    const std::size_t c = nc % C;
                    const float a = scale[c] / std::sqrt(var[c] + eps);
                    const float b = bias[c] - mean[c] * a;
                    const std::size_t base = nc * spatial;
                    for (std::size_t s = 0; s < spatial; ++s)
                        y[base + s] = a * x[base + s] + b;
                }
            });
        return core::Status::make_ok();
    }
};

// LayerNorm: normalise over dims [axis, rank) (ONNX default axis = -1):
//   y = (x - mean) / sqrt(var + eps) * scale + bias
// scale (and optional bias) span the normalised dims.

class LayerNormKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::LayerNorm"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 2 || ctx.outputs.empty())
            return core::Status::invalid_argument("LayerNorm: need x + scale, 1 output");
        const auto* node = ctx.node;
        if (!node || node->inputs().size() < 2 || node->outputs().empty())
            return core::Status::invalid_argument("LayerNorm: node arity mismatch");

        const auto& shape = node->input(0)->shape();
        if (!shape.fully_static())
            return core::Status::shape_error("LayerNorm: dynamic shape at runtime");
        if (node->output(0)->shape() != shape)
            return core::Status::shape_error("LayerNorm: input/output shape mismatch");

        const auto rank = static_cast<int64_t>(shape.rank());
        int64_t axis = node->has_attr("axis") ? node->attr<int64_t>("axis") : -1;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank)
            return core::Status::shape_error("LayerNorm: axis out of range");

        std::size_t rows = 1, cols = 1;
        for (int64_t d = 0; d < axis; ++d) rows *= static_cast<std::size_t>(shape[static_cast<std::size_t>(d)]);
        for (int64_t d = axis; d < rank; ++d) cols *= static_cast<std::size_t>(shape[static_cast<std::size_t>(d)]);
        if (cols == 0) return core::Status::shape_error("LayerNorm: empty normalised span");

        auto ne_scale = node->input(1)->shape().num_elements();
        if (!ne_scale || *ne_scale != cols)
            return core::Status::shape_error("LayerNorm: scale size != normalised span");

        const float eps =
            node->has_attr("epsilon") ? node->attr<float>("epsilon") : 1e-5f;

        const auto* x     = static_cast<const float*>(ctx.inputs[0]);
        const auto* scale = static_cast<const float*>(ctx.inputs[1]);
        const float* bias = nullptr;
        if (ctx.inputs.size() >= 3 && node->inputs().size() >= 3) {
            auto ne_bias = node->input(2)->shape().num_elements();
            if (!ne_bias || *ne_bias != cols)
                return core::Status::shape_error("LayerNorm: bias size != normalised span");
            bias = static_cast<const float*>(ctx.inputs[2]);
        }
        auto* y = static_cast<float*>(ctx.outputs[0]);

        const std::size_t grain =
            std::max<std::size_t>(1, 16384 / std::max<std::size_t>(1, cols));
        core::parallel_for(rows, grain, ctx.num_threads,
            [&](std::size_t lo, std::size_t hi) {
                for (std::size_t r = lo; r < hi; ++r) {
                    const float* row = x + r * cols;
                    float*       out = y + r * cols;

                    float mean = 0.0f;
                    for (std::size_t j = 0; j < cols; ++j) mean += row[j];
                    mean /= static_cast<float>(cols);

                    float var = 0.0f;
                    for (std::size_t j = 0; j < cols; ++j) {
                        const float d = row[j] - mean;
                        var += d * d;
                    }
                    var /= static_cast<float>(cols);

                    const float inv = 1.0f / std::sqrt(var + eps);
                    for (std::size_t j = 0; j < cols; ++j) {
                        const float norm = (row[j] - mean) * inv * scale[j];
                        out[j] = bias ? norm + bias[j] : norm;
                    }
                }
            });
        return core::Status::make_ok();
    }
};

// InstanceNorm: statistics per (n, c) over the spatial dims;
// scale/bias are per channel.

class InstanceNormKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::InstanceNorm"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 3 || ctx.outputs.empty())
            return core::Status::invalid_argument(
                "InstanceNorm: need x, scale, bias and 1 output");
        const auto* node = ctx.node;
        if (!node || node->inputs().size() < 3 || node->outputs().empty())
            return core::Status::invalid_argument("InstanceNorm: node arity mismatch");

        const auto& shape = node->input(0)->shape();
        if (!shape.fully_static())
            return core::Status::shape_error("InstanceNorm: dynamic shape at runtime");
        if (shape.rank() < 3)
            return core::Status::shape_error("InstanceNorm: rank < 3");
        if (node->output(0)->shape() != shape)
            return core::Status::shape_error("InstanceNorm: input/output shape mismatch");

        const auto N = static_cast<std::size_t>(shape[0]);
        const auto C = static_cast<std::size_t>(shape[1]);
        std::size_t spatial = 1;
        for (std::size_t d = 2; d < shape.rank(); ++d)
            spatial *= static_cast<std::size_t>(shape[d]);
        if (spatial == 0)
            return core::Status::shape_error("InstanceNorm: empty spatial span");

        const float eps =
            node->has_attr("epsilon") ? node->attr<float>("epsilon") : 1e-5f;

        const auto* x     = static_cast<const float*>(ctx.inputs[0]);
        const auto* scale = static_cast<const float*>(ctx.inputs[1]);
        const auto* bias  = static_cast<const float*>(ctx.inputs[2]);
        auto*       y     = static_cast<float*>(ctx.outputs[0]);

        const std::size_t grain =
            std::max<std::size_t>(1, 16384 / std::max<std::size_t>(1, spatial));
        core::parallel_for(N * C, grain, ctx.num_threads,
            [&](std::size_t lo, std::size_t hi) {
                for (std::size_t nc = lo; nc < hi; ++nc) {
                    const std::size_t c    = nc % C;
                    const std::size_t base = nc * spatial;

                    float mean = 0.0f;
                    for (std::size_t s = 0; s < spatial; ++s) mean += x[base + s];
                    mean /= static_cast<float>(spatial);

                    float var = 0.0f;
                    for (std::size_t s = 0; s < spatial; ++s) {
                        const float d = x[base + s] - mean;
                        var += d * d;
                    }
                    var /= static_cast<float>(spatial);

                    const float a = scale[c] / std::sqrt(var + eps);
                    const float b = bias[c] - mean * a;
                    for (std::size_t s = 0; s < spatial; ++s)
                        y[base + s] = a * x[base + s] + b;
                }
            });
        return core::Status::make_ok();
    }
};

// GroupNorm: statistics per (n, group) over C/G channels x spatial;
// scale/bias stay per channel. Requires the num_groups attribute.

class GroupNormKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::GroupNorm"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 3 || ctx.outputs.empty())
            return core::Status::invalid_argument(
                "GroupNorm: need x, scale, bias and 1 output");
        const auto* node = ctx.node;
        if (!node || node->inputs().size() < 3 || node->outputs().empty())
            return core::Status::invalid_argument("GroupNorm: node arity mismatch");
        if (!node->has_attr("num_groups"))
            return core::Status::invalid_argument("GroupNorm: missing 'num_groups' attribute");

        const auto& shape = node->input(0)->shape();
        if (!shape.fully_static())
            return core::Status::shape_error("GroupNorm: dynamic shape at runtime");
        if (shape.rank() < 3)
            return core::Status::shape_error("GroupNorm: rank < 3");
        if (node->output(0)->shape() != shape)
            return core::Status::shape_error("GroupNorm: input/output shape mismatch");

        const auto N = static_cast<std::size_t>(shape[0]);
        const auto C = static_cast<std::size_t>(shape[1]);
        std::size_t spatial = 1;
        for (std::size_t d = 2; d < shape.rank(); ++d)
            spatial *= static_cast<std::size_t>(shape[d]);

        const auto G = static_cast<std::size_t>(node->attr<int64_t>("num_groups"));
        if (G == 0 || C % G != 0)
            return core::Status::shape_error("GroupNorm: C not divisible by num_groups");
        const std::size_t cg   = C / G;
        const std::size_t span = cg * spatial;
        if (span == 0)
            return core::Status::shape_error("GroupNorm: empty group span");

        const float eps =
            node->has_attr("epsilon") ? node->attr<float>("epsilon") : 1e-5f;

        const auto* x     = static_cast<const float*>(ctx.inputs[0]);
        const auto* scale = static_cast<const float*>(ctx.inputs[1]);
        const auto* bias  = static_cast<const float*>(ctx.inputs[2]);
        auto*       y     = static_cast<float*>(ctx.outputs[0]);

        const std::size_t grain =
            std::max<std::size_t>(1, 16384 / std::max<std::size_t>(1, span));
        core::parallel_for(N * G, grain, ctx.num_threads,
            [&](std::size_t lo, std::size_t hi) {
                for (std::size_t ng = lo; ng < hi; ++ng) {
                    const std::size_t n = ng / G;
                    const std::size_t g = ng % G;
                    const std::size_t base = (n * C + g * cg) * spatial;

                    float mean = 0.0f;
                    for (std::size_t s = 0; s < span; ++s) mean += x[base + s];
                    mean /= static_cast<float>(span);

                    float var = 0.0f;
                    for (std::size_t s = 0; s < span; ++s) {
                        const float d = x[base + s] - mean;
                        var += d * d;
                    }
                    var /= static_cast<float>(span);

                    const float inv = 1.0f / std::sqrt(var + eps);
                    for (std::size_t ci = 0; ci < cg; ++ci) {
                        const std::size_t c = g * cg + ci;
                        const float a = scale[c] * inv;
                        const float b = bias[c] - mean * a;
                        float* row = y + base + ci * spatial;
                        const float* src = x + base + ci * spatial;
                        for (std::size_t s = 0; s < spatial; ++s)
                            row[s] = a * src[s] + b;
                    }
                }
            });
        return core::Status::make_ok();
    }
};

} // namespace daedalus::cpu::kernels
