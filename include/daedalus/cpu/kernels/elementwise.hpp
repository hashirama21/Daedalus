#pragma once

// daedalus/cpu/kernels/elementwise.hpp
// Reference (scalar) + SIMD-accelerated elementwise kernels.

#include "daedalus/cpu/kernel.hpp"
#include "daedalus/core/logger.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#ifdef DAEDALUS_HAVE_AVX2
#  include <immintrin.h>
#endif

namespace daedalus::cpu::kernels {

// - AddKernel -

class AddKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Add"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 2 || ctx.outputs.empty()) {
            return core::Status::invalid_argument("Add requires 2 inputs and 1 output");
        }

        const auto* a   = static_cast<const float*>(ctx.inputs[0]);
        const auto* b   = static_cast<const float*>(ctx.inputs[1]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);

        // Determine element count from node shape (simplified: use first output shape).
        auto ne_opt = ctx.node->output(0)->shape().num_elements();
        if (!ne_opt) return core::Status::shape_error("Add: dynamic shape at runtime");
        const std::size_t n = *ne_opt;

#ifdef DAEDALUS_HAVE_AVX2
        // SIMD path: process 8 floats per iteration.
        const std::size_t simd_n = n & ~7ULL;
        for (std::size_t i = 0; i < simd_n; i += 8) {
            __m256 va = _mm256_loadu_ps(a + i);
            __m256 vb = _mm256_loadu_ps(b + i);
            _mm256_storeu_ps(out + i, _mm256_add_ps(va, vb));
        }
        for (std::size_t i = simd_n; i < n; ++i) out[i] = a[i] + b[i];
#else
        for (std::size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
#endif
        return core::Status::make_ok();
    }
};

// - ReluKernel -

class ReluKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Relu"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty()) {
            return core::Status::invalid_argument("Relu requires 1 input and 1 output");
        }

        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);
        auto ne_opt = ctx.node->output(0)->shape().num_elements();
        if (!ne_opt) return core::Status::shape_error("Relu: dynamic shape");
        const std::size_t n = *ne_opt;

#ifdef DAEDALUS_HAVE_AVX2
        const __m256 zero = _mm256_setzero_ps();
        const std::size_t simd_n = n & ~7ULL;
        for (std::size_t i = 0; i < simd_n; i += 8) {
            __m256 v = _mm256_loadu_ps(in + i);
            _mm256_storeu_ps(out + i, _mm256_max_ps(v, zero));
        }
        for (std::size_t i = simd_n; i < n; ++i) out[i] = std::max(0.0f, in[i]);
#else
        for (std::size_t i = 0; i < n; ++i) out[i] = std::max(0.0f, in[i]);
#endif
        return core::Status::make_ok();
    }
};

// - SigmoidKernel -

class SigmoidKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Sigmoid"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);
        auto ne_opt = ctx.node->output(0)->shape().num_elements();
        if (!ne_opt) return core::Status::shape_error("Sigmoid: dynamic shape");

        for (std::size_t i = 0, n = *ne_opt; i < n; ++i) {
            out[i] = 1.0f / (1.0f + std::exp(-in[i]));
        }
        return core::Status::make_ok();
    }
};

} // namespace daedalus::cpu::kernels
