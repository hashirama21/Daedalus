#pragma once

// daedalus/cpu/kernels/elementwise.hpp
// Reference (scalar) + SIMD-accelerated elementwise kernels.
// Broadcasting is not implemented: shape mismatches fail with ShapeError.

#include "daedalus/cpu/kernel.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <string>

#ifdef DAEDALUS_HAVE_AVX2
#  include <immintrin.h>
#endif

namespace daedalus::cpu::kernels {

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

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        DAEDALUS_ASSIGN_OR_RETURN(n, detail::elementwise_size(ctx, 2, Op::kName));

        const auto* a   = static_cast<const float*>(ctx.inputs[0]);
        const auto* b   = static_cast<const float*>(ctx.inputs[1]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);

        std::size_t i = 0;
#ifdef DAEDALUS_HAVE_AVX2
        if constexpr (detail::HasAvx2Binary<Op>) {
            for (const std::size_t simd_n = n & ~std::size_t{7}; i < simd_n; i += 8) {
                _mm256_storeu_ps(out + i,
                    Op::apply(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
            }
        }
#endif
        for (; i < n; ++i) out[i] = Op::apply(a[i], b[i]);
        return core::Status::make_ok();
    }
};

template <typename Op>
class UnaryElementwiseKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return Op::kName; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        DAEDALUS_ASSIGN_OR_RETURN(n, detail::elementwise_size(ctx, 1, Op::kName));

        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);

        std::size_t i = 0;
#ifdef DAEDALUS_HAVE_AVX2
        if constexpr (detail::HasAvx2Unary<Op>) {
            for (const std::size_t simd_n = n & ~std::size_t{7}; i < simd_n; i += 8) {
                _mm256_storeu_ps(out + i, Op::apply(_mm256_loadu_ps(in + i)));
            }
        }
#endif
        for (; i < n; ++i) out[i] = Op::apply(in[i]);
        return core::Status::make_ok();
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

using AddKernel     = BinaryElementwiseKernel<AddOp>;
using SubKernel     = BinaryElementwiseKernel<SubOp>;
using MulKernel     = BinaryElementwiseKernel<MulOp>;
using DivKernel     = BinaryElementwiseKernel<DivOp>;
using ReluKernel    = UnaryElementwiseKernel<ReluOp>;
using Relu6Kernel   = UnaryElementwiseKernel<Relu6Op>;
using SigmoidKernel = UnaryElementwiseKernel<SigmoidOp>;
using TanhKernel    = UnaryElementwiseKernel<TanhOp>;
using NegKernel     = UnaryElementwiseKernel<NegOp>;
using AbsKernel     = UnaryElementwiseKernel<AbsOp>;
using SqrtKernel    = UnaryElementwiseKernel<SqrtOp>;
using ExpKernel     = UnaryElementwiseKernel<ExpOp>;
using LogKernel     = UnaryElementwiseKernel<LogOp>;

} // namespace daedalus::cpu::kernels
