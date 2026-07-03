#pragma once

// daedalus/cpu/kernels/elementwise.hpp
// Reference (scalar) + SIMD-accelerated elementwise kernels.
// Binary ops support ONNX multidirectional broadcasting via a precomputed
// BroadcastPlan; incompatible shapes fail with ShapeError.

#include "daedalus/core/parallel.hpp"
#include "daedalus/cpu/kernel.hpp"
#include "daedalus/cpu/kernels/broadcast.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <string>

#ifdef DAEDALUS_HAVE_AVX2
#  include <immintrin.h>
#endif

namespace daedalus::cpu::kernels {

inline constexpr std::size_t kElementwiseGrain = 16 * 1024;

namespace detail {

inline core::Result<std::size_t>
elementwise_size(const KernelContext& ctx, std::size_t arity, std::string_view op)
{
    if (ctx.inputs.size() < arity || ctx.outputs.empty())
        return core::Status::invalid_argument(
            std::string(op) + ": expected " + std::to_string(arity) + " inputs, 1 output");
    if (!ctx.node || ctx.node->inputs().size() < arity || ctx.node->outputs().empty())
        return core::Status::invalid_argument(
            std::string(op) + ": node arity does not match kernel arity");

    const auto& out_shape = ctx.node->output(0)->shape();
    auto ne = out_shape.num_elements();
    if (!ne) return core::Status::shape_error(std::string(op) + ": dynamic shape at runtime");

    for (std::size_t i = 0; i < arity; ++i) {
        const auto& in_shape = ctx.node->input(i)->shape();
        if (in_shape != out_shape)
            return core::Status::shape_error(
                std::string(op) + ": input " + std::to_string(i) + " shape " +
                in_shape.to_string() + " != output shape " + out_shape.to_string() +
                " (broadcasting not supported yet)");
    }
    return *ne;
}

#ifdef DAEDALUS_HAVE_AVX2
template <typename Op>
concept HasAvx2Binary = requires(__m256 v) { { Op::apply(v, v) } -> std::same_as<__m256>; };
template <typename Op>
concept HasAvx2Unary = requires(__m256 v) { { Op::apply(v) } -> std::same_as<__m256>; };
#endif

} // namespace detail

template <typename Op>
class BinaryElementwiseKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return Op::kName; }

    [[nodiscard]] core::Status prepare(const graph::Node& node) override {
        return build_plan(node);
    }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 2 || ctx.outputs.empty())
            return core::Status::invalid_argument(
                std::string(Op::kName) + ": expected 2 inputs, 1 output");
        if (!ctx.node || ctx.node->inputs().size() < 2 || ctx.node->outputs().empty())
            return core::Status::invalid_argument(
                std::string(Op::kName) + ": node arity does not match kernel arity");

        const auto& node      = *ctx.node;
        const auto& out_shape = node.output(0)->shape();
        auto ne = out_shape.num_elements();
        if (!ne)
            return core::Status::shape_error(
                std::string(Op::kName) + ": dynamic shape at runtime");

        const auto* a   = static_cast<const float*>(ctx.inputs[0]);
        const auto* b   = static_cast<const float*>(ctx.inputs[1]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);

        if (node.input(0)->shape() == out_shape && node.input(1)->shape() == out_shape) {
            core::parallel_for(*ne, kElementwiseGrain, ctx.num_threads,
                [a, b, out](std::size_t lo, std::size_t hi) {
                    apply_span(a + lo, 1, b + lo, 1, out + lo, hi - lo);
                });
            return core::Status::make_ok();
        }

        if (plan_.empty())
            DAEDALUS_RETURN_IF_ERROR(build_plan(node));

        plan_.for_each_span(
            [a, b, out](std::size_t oo, std::size_t oa, std::size_t ob,
                        std::size_t n, std::size_t sa, std::size_t sb) {
                apply_span(a + oa, sa, b + ob, sb, out + oo, n);
            });
        return core::Status::make_ok();
    }

private:
    [[nodiscard]] core::Status build_plan(const graph::Node& node) {
        if (node.inputs().size() < 2 || node.outputs().empty())
            return core::Status::invalid_argument(
                std::string(Op::kName) + ": node arity does not match kernel arity");
        const auto& sa = node.input(0)->shape();
        const auto& sb = node.input(1)->shape();
        const auto& so = node.output(0)->shape();
        if (sa == so && sb == so) return core::Status::make_ok();  // contiguous fast path
        DAEDALUS_ASSIGN_OR_RETURN(plan, BroadcastPlan::make(sa, sb, so, Op::kName));
        plan_ = std::move(plan);
        return core::Status::make_ok();
    }

    static void apply_span(const float* a, std::size_t sa,
                           const float* b, std::size_t sb,
                           float* out, std::size_t n)
    {
        std::size_t i = 0;
        if (sa == 1 && sb == 1) {
#ifdef DAEDALUS_HAVE_AVX2
            if constexpr (detail::HasAvx2Binary<Op>) {
                for (const std::size_t simd_n = n & ~std::size_t{7}; i < simd_n; i += 8)
                    _mm256_storeu_ps(out + i,
                        Op::apply(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
            }
#endif
            for (; i < n; ++i) out[i] = Op::apply(a[i], b[i]);
        } else if (sa == 1 && sb == 0) {
            const float s = *b;
#ifdef DAEDALUS_HAVE_AVX2
            if constexpr (detail::HasAvx2Binary<Op>) {
                const __m256 vs = _mm256_set1_ps(s);
                for (const std::size_t simd_n = n & ~std::size_t{7}; i < simd_n; i += 8)
                    _mm256_storeu_ps(out + i, Op::apply(_mm256_loadu_ps(a + i), vs));
            }
#endif
            for (; i < n; ++i) out[i] = Op::apply(a[i], s);
        } else if (sa == 0 && sb == 1) {
            const float s = *a;
#ifdef DAEDALUS_HAVE_AVX2
            if constexpr (detail::HasAvx2Binary<Op>) {
                const __m256 vs = _mm256_set1_ps(s);
                for (const std::size_t simd_n = n & ~std::size_t{7}; i < simd_n; i += 8)
                    _mm256_storeu_ps(out + i, Op::apply(vs, _mm256_loadu_ps(b + i)));
            }
#endif
            for (; i < n; ++i) out[i] = Op::apply(s, b[i]);
        } else {
            for (; i < n; ++i) out[i] = Op::apply(a[i * sa], b[i * sb]);
        }
    }

    BroadcastPlan plan_;
};

template <typename Op>
class UnaryElementwiseKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return Op::kName; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        DAEDALUS_ASSIGN_OR_RETURN(n, detail::elementwise_size(ctx, 1, Op::kName));

        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);

        core::parallel_for(n, kElementwiseGrain, ctx.num_threads,
            [in, out](std::size_t lo, std::size_t hi) { apply_range(in, out, lo, hi); });
        return core::Status::make_ok();
    }

private:
    static void apply_range(const float* in, float* out, std::size_t i, std::size_t end) {
#ifdef DAEDALUS_HAVE_AVX2
        if constexpr (detail::HasAvx2Unary<Op>) {
            for (const std::size_t simd_end = i + ((end - i) & ~std::size_t{7});
                 i < simd_end; i += 8) {
                _mm256_storeu_ps(out + i, Op::apply(_mm256_loadu_ps(in + i)));
            }
        }
#endif
        for (; i < end; ++i) out[i] = Op::apply(in[i]);
    }
};

struct AddOp {
    static constexpr std::string_view kName = "cpu::Add";
    static float apply(float a, float b) noexcept { return a + b; }
#ifdef DAEDALUS_HAVE_AVX2
    static __m256 apply(__m256 a, __m256 b) noexcept { return _mm256_add_ps(a, b); }
#endif
};

struct SubOp {
    static constexpr std::string_view kName = "cpu::Sub";
    static float apply(float a, float b) noexcept { return a - b; }
#ifdef DAEDALUS_HAVE_AVX2
    static __m256 apply(__m256 a, __m256 b) noexcept { return _mm256_sub_ps(a, b); }
#endif
};

struct MulOp {
    static constexpr std::string_view kName = "cpu::Mul";
    static float apply(float a, float b) noexcept { return a * b; }
#ifdef DAEDALUS_HAVE_AVX2
    static __m256 apply(__m256 a, __m256 b) noexcept { return _mm256_mul_ps(a, b); }
#endif
};

struct DivOp {
    static constexpr std::string_view kName = "cpu::Div";
    static float apply(float a, float b) noexcept { return a / b; }
#ifdef DAEDALUS_HAVE_AVX2
    static __m256 apply(__m256 a, __m256 b) noexcept { return _mm256_div_ps(a, b); }
#endif
};

struct ReluOp {
    static constexpr std::string_view kName = "cpu::Relu";
    static float apply(float x) noexcept { return std::max(0.0f, x); }
#ifdef DAEDALUS_HAVE_AVX2
    static __m256 apply(__m256 v) noexcept { return _mm256_max_ps(v, _mm256_setzero_ps()); }
#endif
};

struct Relu6Op {
    static constexpr std::string_view kName = "cpu::Relu6";
    static float apply(float x) noexcept { return std::clamp(x, 0.0f, 6.0f); }
#ifdef DAEDALUS_HAVE_AVX2
    static __m256 apply(__m256 v) noexcept {
        return _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(6.0f));
    }
#endif
};

struct SigmoidOp {
    static constexpr std::string_view kName = "cpu::Sigmoid";
    static float apply(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
};

struct TanhOp {
    static constexpr std::string_view kName = "cpu::Tanh";
    static float apply(float x) noexcept { return std::tanh(x); }
};

struct NegOp {
    static constexpr std::string_view kName = "cpu::Neg";
    static float apply(float x) noexcept { return -x; }
};

struct AbsOp {
    static constexpr std::string_view kName = "cpu::Abs";
    static float apply(float x) noexcept { return std::abs(x); }
};

struct SqrtOp {
    static constexpr std::string_view kName = "cpu::Sqrt";
    static float apply(float x) noexcept { return std::sqrt(x); }
#ifdef DAEDALUS_HAVE_AVX2
    static __m256 apply(__m256 v) noexcept { return _mm256_sqrt_ps(v); }
#endif
};

struct ExpOp {
    static constexpr std::string_view kName = "cpu::Exp";
    static float apply(float x) noexcept { return std::exp(x); }
};

struct LogOp {
    static constexpr std::string_view kName = "cpu::Log";
    static float apply(float x) noexcept { return std::log(x); }
};

struct GeluOp {
    static constexpr std::string_view kName = "cpu::Gelu";
    static float apply(float x) noexcept {
        return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475f));
    }
};

struct SiluOp {
    static constexpr std::string_view kName = "cpu::Silu";
    static float apply(float x) noexcept { return x / (1.0f + std::exp(-x)); }
};

struct HardSwishOp {
    static constexpr std::string_view kName = "cpu::HardSwish";
    static float apply(float x) noexcept {
        return x * std::clamp(x / 6.0f + 0.5f, 0.0f, 1.0f);
    }
};

// ONNX PRelu: slope broadcasts unidirectionally into x ([C,1,1] for NCHW).
struct PreluOp {
    static constexpr std::string_view kName = "cpu::Prelu";
    static float apply(float x, float slope) noexcept { return x < 0.0f ? slope * x : x; }
};

using AddKernel       = BinaryElementwiseKernel<AddOp>;
using SubKernel       = BinaryElementwiseKernel<SubOp>;
using MulKernel       = BinaryElementwiseKernel<MulOp>;
using DivKernel       = BinaryElementwiseKernel<DivOp>;
using PreluKernel     = BinaryElementwiseKernel<PreluOp>;
using ReluKernel      = UnaryElementwiseKernel<ReluOp>;
using Relu6Kernel     = UnaryElementwiseKernel<Relu6Op>;
using SigmoidKernel   = UnaryElementwiseKernel<SigmoidOp>;
using TanhKernel      = UnaryElementwiseKernel<TanhOp>;
using NegKernel       = UnaryElementwiseKernel<NegOp>;
using AbsKernel       = UnaryElementwiseKernel<AbsOp>;
using SqrtKernel      = UnaryElementwiseKernel<SqrtOp>;
using ExpKernel       = UnaryElementwiseKernel<ExpOp>;
using LogKernel       = UnaryElementwiseKernel<LogOp>;
using GeluKernel      = UnaryElementwiseKernel<GeluOp>;
using SiluKernel      = UnaryElementwiseKernel<SiluOp>;
using HardSwishKernel = UnaryElementwiseKernel<HardSwishOp>;

// LeakyRelu carries its slope as a node attribute (default 0.01).
class LeakyReluKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::LeakyRelu"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        DAEDALUS_ASSIGN_OR_RETURN(n, detail::elementwise_size(ctx, 1, name()));
        const float alpha = ctx.node->has_attr("alpha")
                                ? ctx.node->attr<float>("alpha") : 0.01f;

        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);
        core::parallel_for(n, kElementwiseGrain, ctx.num_threads,
            [in, out, alpha](std::size_t lo, std::size_t hi) {
                for (std::size_t i = lo; i < hi; ++i)
                    out[i] = in[i] < 0.0f ? alpha * in[i] : in[i];
            });
        return core::Status::make_ok();
    }
};

} // namespace daedalus::cpu::kernels
