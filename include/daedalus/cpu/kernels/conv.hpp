#pragma once
// daedalus/cpu/kernels/conv.hpp
// CPU Conv2D kernel - two strategies:
//   1. im2col + GEMM  (general, works for any kernel size)
//   2. Direct         (simple loops, good for 1x1 or small input)
// Strategy is selected in prepare() based on kernel dimensions.

#include "daedalus/core/parallel.hpp"
#include "daedalus/cpu/kernel.hpp"
#include "daedalus/core/logger.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace daedalus::cpu::kernels {

// ---- im2col -----------------------------------------------------------------
// Unfolds input patches into columns so Conv becomes a single GEMM.
static void im2col(
    const float* input,   // [N, C_in, H, W]
    float*       col,     // [C_in * kH * kW, out_H * out_W]
    int N, int C, int H, int W,
    int kH, int kW, int pad_h, int pad_w, int stride_h, int stride_w)
{
    const int out_H = (H + 2 * pad_h - kH) / stride_h + 1;
    const int out_W = (W + 2 * pad_w - kW) / stride_w + 1;

    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            for (int kh = 0; kh < kH; ++kh) {
                for (int kw = 0; kw < kW; ++kw) {
                    for (int oh = 0; oh < out_H; ++oh) {
                        for (int ow = 0; ow < out_W; ++ow) {
                            int ih = oh * stride_h - pad_h + kh;
                            int iw = ow * stride_w - pad_w + kw;
                            int col_row = (c * kH + kh) * kW + kw;
                            int col_col = oh * out_W + ow;
                            float val = 0.f;
                            if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                                val = input[((n * C + c) * H + ih) * W + iw];
                            col[col_row * (out_H * out_W) + col_col] = val;
                        }
                    }
                }
            }
        }
    }
}

// Tiny GEMM: C[m,n] += A[m,k] * B[k,n]
static void sgemm(const float* A, const float* B, float* C, int M, int K, int N) {
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) {
            float a = A[m * K + k];
            for (int n = 0; n < N; ++n)
                C[m * N + n] += a * B[k * N + n];
        }
}

// ---- Conv2dKernel -----------------------------------------------------------
class Conv2dKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Conv2d"; }

    [[nodiscard]] core::Status prepare(const graph::Node& node) override {
        // Read attributes
        if (node.has_attr("strides")) {
            auto s = node.attr<std::vector<int64_t>>("strides");
            if (s.size() >= 2) { stride_h_ = static_cast<int>(s[0]); stride_w_ = static_cast<int>(s[1]); }
        }
        if (node.has_attr("pads")) {
            auto p = node.attr<std::vector<int64_t>>("pads");
            if (p.size() >= 2) { pad_h_ = static_cast<int>(p[0]); pad_w_ = static_cast<int>(p[1]); }
        }
        return core::Status::make_ok();
    }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 2)
            return core::Status::invalid_argument("Conv2d: need input + weight");

        // Fused/folded BN carries scale, bias, mean, var as the last four
        // inputs (appended by BatchNormFold / ConvBnReluFusion).
        const bool fused_relu = ctx.node->op() == graph::OpCode::FusedConvBnRelu;
        const bool has_bn = fused_relu || ctx.node->has_attr("has_folded_bn");
        if (has_bn && ctx.inputs.size() < 6)
            return core::Status::invalid_argument("Conv2d: BN parameter inputs missing");
        const std::size_t data_inputs = ctx.inputs.size() - (has_bn ? 4 : 0);

        const auto* input  = static_cast<const float*>(ctx.inputs[0]);
        const auto* weight = static_cast<const float*>(ctx.inputs[1]);
        auto*       output = static_cast<float*>(ctx.outputs[0]);

        const auto& in_shape  = ctx.node->input(0)->shape();
        const auto& wt_shape  = ctx.node->input(1)->shape();
        const auto& out_shape = ctx.node->output(0)->shape();

        if (in_shape.rank() < 4 || wt_shape.rank() < 4 || out_shape.rank() < 4)
            return core::Status::shape_error("Conv2d: expected 4D tensors");

        int N    = static_cast<int>(in_shape[0]);
        int C_in = static_cast<int>(in_shape[1]);
        int H    = static_cast<int>(in_shape[2]);
        int W    = static_cast<int>(in_shape[3]);

        int C_out = static_cast<int>(wt_shape[0]);
        int kH    = static_cast<int>(wt_shape[2]);
        int kW    = static_cast<int>(wt_shape[3]);

        int out_H = static_cast<int>(out_shape[2]);
        int out_W = static_cast<int>(out_shape[3]);

        // Allocate im2col buffer from scratch space
        const std::size_t col_size = static_cast<std::size_t>(C_in * kH * kW * out_H * out_W);
        auto* col = ctx.arena->allocate_typed<float>(col_size);
        if (!col) return core::Status::out_of_memory("Conv2d: im2col buffer");

        // Zero output
        auto ne = out_shape.num_elements();
        if (ne) std::memset(output, 0, *ne * sizeof(float));

        // im2col + GEMM per batch; the GEMM parallelises over output channels
        // (disjoint output rows), im2col stays serial (shared col buffer).
        const std::size_t gemm_k = static_cast<std::size_t>(C_in * kH * kW);
        const std::size_t gemm_n = static_cast<std::size_t>(out_H * out_W);
        const std::size_t row_grain =
            std::max<std::size_t>(1, 32768 / std::max<std::size_t>(1, gemm_k * gemm_n));
        for (int n = 0; n < N; ++n) {
            std::memset(col, 0, col_size * sizeof(float));
            im2col(input + n * C_in * H * W, col, 1, C_in, H, W,
                   kH, kW, pad_h_, pad_w_, stride_h_, stride_w_);
            // weight: [C_out, C_in*kH*kW], col: [C_in*kH*kW, out_H*out_W]
            // output[n]: [C_out, out_H*out_W]
            float* out_n = output + n * C_out * out_H * out_W;
            core::parallel_for(static_cast<std::size_t>(C_out), row_grain, ctx.num_threads,
                [&](std::size_t c0, std::size_t c1) {
                    sgemm(weight + c0 * gemm_k, col, out_n + c0 * gemm_n,
                          static_cast<int>(c1 - c0), static_cast<int>(gemm_k),
                          static_cast<int>(gemm_n));
                });
        }

        // Add bias if present
        if (data_inputs >= 3 && ctx.inputs[2]) {
            const auto* bias = static_cast<const float*>(ctx.inputs[2]);
            for (int n = 0; n < N; ++n)
                for (int c = 0; c < C_out; ++c)
                    for (int i = 0; i < out_H * out_W; ++i)
                        output[((n * C_out + c) * out_H * out_W) + i] += bias[c]; // NOLINT
        }

        if (has_bn) {
            const std::size_t base = ctx.inputs.size() - 4;
            const auto* bn_scale = static_cast<const float*>(ctx.inputs[base]);
            const auto* bn_bias  = static_cast<const float*>(ctx.inputs[base + 1]);
            const auto* bn_mean  = static_cast<const float*>(ctx.inputs[base + 2]);
            const auto* bn_var   = static_cast<const float*>(ctx.inputs[base + 3]);
            const float eps = ctx.node->has_attr("bn_epsilon")
                                  ? ctx.node->attr<float>("bn_epsilon") : 1e-5f;

            for (int c = 0; c < C_out; ++c) {
                const float a = bn_scale[c] / std::sqrt(bn_var[c] + eps);
                const float b = bn_bias[c] - bn_mean[c] * a;
                for (int n = 0; n < N; ++n) {
                    float* p = output + (n * C_out + c) * out_H * out_W;
                    for (int i = 0; i < out_H * out_W; ++i) {
                        const float v = a * p[i] + b;
                        p[i] = fused_relu ? std::max(0.0f, v) : v;
                    }
                }
            }
        }

        return core::Status::make_ok();
    }

    [[nodiscard]] std::size_t scratch_bytes(const graph::Node& node) const override {
        if (node.inputs().size() < 2 || node.outputs().empty()) return 0;
        const auto& in  = node.input(0)->shape();
        const auto& wt  = node.input(1)->shape();
        const auto& out = node.output(0)->shape();
        if (in.rank() < 4 || wt.rank() < 4 || out.rank() < 4) return 0;
        if (!in.fully_static() || !wt.fully_static() || !out.fully_static()) return 0;
        return static_cast<std::size_t>(in[1] * wt[2] * wt[3] * out[2] * out[3]) * sizeof(float);
    }

    [[nodiscard]] double estimated_flops(const graph::Node& node) const override {
        const auto& in = node.input(0)->shape();
        const auto& wt = node.input(1)->shape();
        const auto& out= node.output(0)->shape();
        if (in.rank()<4||wt.rank()<4||out.rank()<4) return 0.0;
        // 2 * N * C_out * C_in * kH * kW * out_H * out_W
        return 2.0 * in[0] * wt[0] * wt[1] * wt[2] * wt[3] * out[2] * out[3];
    }

private:
    int stride_h_ = 1, stride_w_ = 1;
    int pad_h_    = 0, pad_w_    = 0;
};

// ---- ConvTransposeKernel ----------------------------------------------------
// NCHW deconvolution: out[(ih*s - p + kh), (iw*s - p + kw)] += x * w.
// Weight layout is the ONNX one: [C_in, C_out, kH, kW].
// groups/dilations other than 1 return Unimplemented.

class ConvTransposeKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::ConvTranspose"; }

    [[nodiscard]] core::Status prepare(const graph::Node& node) override {
        if (node.has_attr("strides")) {
            auto s = node.attr<std::vector<int64_t>>("strides");
            if (s.size() >= 2) { stride_h_ = static_cast<int>(s[0]); stride_w_ = static_cast<int>(s[1]); }
        }
        if (node.has_attr("pads")) {
            auto p = node.attr<std::vector<int64_t>>("pads");
            if (p.size() >= 2) { pad_h_ = static_cast<int>(p[0]); pad_w_ = static_cast<int>(p[1]); }
        }
        if (node.has_attr("group") && node.attr<int64_t>("group") != 1)
            return core::Status::unimplemented("ConvTranspose: group != 1 not supported");
        if (node.has_attr("dilations")) {
            for (int64_t d : node.attr<std::vector<int64_t>>("dilations"))
                if (d != 1)
                    return core::Status::unimplemented(
                        "ConvTranspose: dilations != 1 not supported");
        }
        return core::Status::make_ok();
    }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 2 || ctx.outputs.empty())
            return core::Status::invalid_argument("ConvTranspose: need input + weight");
        const auto* node = ctx.node;
        if (!node || node->inputs().size() < 2 || node->outputs().empty())
            return core::Status::invalid_argument("ConvTranspose: node arity mismatch");

        const auto& is = node->input(0)->shape();
        const auto& ws = node->input(1)->shape();
        const auto& os = node->output(0)->shape();
        if (is.rank() < 4 || ws.rank() < 4 || os.rank() < 4)
            return core::Status::shape_error("ConvTranspose: expected 4D tensors");
        if (!is.fully_static() || !ws.fully_static() || !os.fully_static())
            return core::Status::shape_error("ConvTranspose: dynamic shape at runtime");

        const int N     = static_cast<int>(is[0]);
        const int C_in  = static_cast<int>(is[1]);
        const int H     = static_cast<int>(is[2]);
        const int W     = static_cast<int>(is[3]);
        const int C_out = static_cast<int>(ws[1]);
        const int kH    = static_cast<int>(ws[2]);
        const int kW    = static_cast<int>(ws[3]);
        const int oH    = static_cast<int>(os[2]);
        const int oW    = static_cast<int>(os[3]);

        if (static_cast<int>(ws[0]) != C_in)
            return core::Status::shape_error("ConvTranspose: weight C_in mismatch");
        if (oH != (H - 1) * stride_h_ - 2 * pad_h_ + kH ||
            oW != (W - 1) * stride_w_ - 2 * pad_w_ + kW)
            return core::Status::shape_error(
                "ConvTranspose: output shape " + os.to_string() +
                " does not match strides/pads");

        const auto* x = static_cast<const float*>(ctx.inputs[0]);
        const auto* w = static_cast<const float*>(ctx.inputs[1]);
        auto*       y = static_cast<float*>(ctx.outputs[0]);

        auto ne = os.num_elements();
        std::memset(y, 0, *ne * sizeof(float));

        const std::size_t work_per_channel =
            static_cast<std::size_t>(C_in) * H * W * kH * kW;
        const std::size_t grain =
            std::max<std::size_t>(1, 32768 / std::max<std::size_t>(1, work_per_channel));

        for (int n = 0; n < N; ++n) {
            const float* x_n = x + static_cast<std::size_t>(n) * C_in * H * W;
            float*       y_n = y + static_cast<std::size_t>(n) * C_out * oH * oW;
            core::parallel_for(static_cast<std::size_t>(C_out), grain, ctx.num_threads,
                [&](std::size_t c0, std::size_t c1) {
                    for (std::size_t co = c0; co < c1; ++co) {
                        float* out_c = y_n + co * oH * oW;
                        for (int ci = 0; ci < C_in; ++ci) {
                            const float* x_c = x_n + static_cast<std::size_t>(ci) * H * W;
                            const float* w_c =
                                w + (static_cast<std::size_t>(ci) * C_out + co) * kH * kW;
                            for (int ih = 0; ih < H; ++ih) {
                                for (int iw = 0; iw < W; ++iw) {
                                    const float v = x_c[ih * W + iw];
                                    if (v == 0.0f) continue;
                                    for (int kh = 0; kh < kH; ++kh) {
                                        const int oh = ih * stride_h_ - pad_h_ + kh;
                                        if (oh < 0 || oh >= oH) continue;
                                        for (int kw = 0; kw < kW; ++kw) {
                                            const int ow = iw * stride_w_ - pad_w_ + kw;
                                            if (ow < 0 || ow >= oW) continue;
                                            out_c[oh * oW + ow] += v * w_c[kh * kW + kw];
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
        }

        if (ctx.inputs.size() >= 3 && node->inputs().size() >= 3 && ctx.inputs[2]) {
            const auto* bias = static_cast<const float*>(ctx.inputs[2]);
            for (int n = 0; n < N; ++n)
                for (int c = 0; c < C_out; ++c)
                    for (int i = 0; i < oH * oW; ++i)
                        y[((n * C_out + c) * oH * oW) + i] += bias[c];
        }
        return core::Status::make_ok();
    }

private:
    int stride_h_ = 1, stride_w_ = 1;
    int pad_h_    = 0, pad_w_    = 0;
};

} // namespace daedalus::cpu::kernels
