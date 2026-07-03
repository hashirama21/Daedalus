#pragma once

// daedalus/cpu/kernels/matmul.hpp
// Cache-blocked GEMM kernels. MatMul supports rank >= 2 with NumPy-style
// broadcasting of the batch dimensions; 1-D operands return Unimplemented.
// Future: BLIS micro-kernel or OpenBLAS.

#include "daedalus/core/parallel.hpp"
#include "daedalus/cpu/kernel.hpp"
#include "daedalus/cpu/kernels/broadcast.hpp"

#include <algorithm>
#include <cstring>
#include <span>
#include <string>

namespace daedalus::cpu::kernels {

namespace detail {

// Cache-blocked C += A[M,K] · B[K,N] (C must be pre-initialised).
inline void gemm_accumulate(const float* A, const float* B, float* C,
                            std::size_t M, std::size_t K, std::size_t N)
{
    constexpr std::size_t kTile = 32;  // tuned for L1 cache
    for (std::size_t ii = 0; ii < M; ii += kTile) {
        for (std::size_t kk = 0; kk < K; kk += kTile) {
            for (std::size_t jj = 0; jj < N; jj += kTile) {
                const std::size_t i_end = std::min(ii + kTile, M);
                const std::size_t k_end = std::min(kk + kTile, K);
                const std::size_t j_end = std::min(jj + kTile, N);
                for (std::size_t i = ii; i < i_end; ++i)
                    for (std::size_t k = kk; k < k_end; ++k) {
                        const float a_ik = A[i * K + k];
                        for (std::size_t j = jj; j < j_end; ++j)
                            C[i * N + j] += a_ik * B[k * N + j];
                    }
            }
        }
    }
}

} // namespace detail

// - NaiveMatMulKernel -
// C = A * B for A:[..., M, K], B:[..., K, N], C:[batch-broadcast..., M, N].
// The batch dimensions iterate through a BroadcastPlan whose element unit
// is one matrix; each batch entry runs the cache-blocked GEMM.

class NaiveMatMulKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::NaiveMatMul"; }

    [[nodiscard]] core::Status prepare(const graph::Node& node) override {
        return build_plan(node);
    }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 2 || ctx.outputs.empty())
            return core::Status::invalid_argument("MatMul: need 2 inputs, 1 output");
        if (!ctx.node || ctx.node->inputs().size() < 2 || ctx.node->outputs().empty())
            return core::Status::invalid_argument("MatMul: node arity mismatch");

        if (plan_.empty())
            DAEDALUS_RETURN_IF_ERROR(build_plan(*ctx.node));

        const auto* A = static_cast<const float*>(ctx.inputs[0]);
        const auto* B = static_cast<const float*>(ctx.inputs[1]);
        auto*       C = static_cast<float*>(ctx.outputs[0]);

        const std::size_t mat_a = M_ * K_;
        const std::size_t mat_b = K_ * N_;
        const std::size_t mat_c = M_ * N_;

        std::memset(C, 0, plan_.total * mat_c * sizeof(float));
        const std::size_t row_grain =
            std::max<std::size_t>(1, 32768 / std::max<std::size_t>(1, K_ * N_));
        const int num_threads = ctx.num_threads;
        plan_.for_each_span(
            [&](std::size_t oo, std::size_t oa, std::size_t ob,
                std::size_t count, std::size_t sa, std::size_t sb) {
                for (std::size_t j = 0; j < count; ++j) {
                    const float* Aj = A + (oa + j * sa) * mat_a;
                    const float* Bj = B + (ob + j * sb) * mat_b;
                    float*       Cj = C + (oo + j) * mat_c;
                    core::parallel_for(M_, row_grain, num_threads,
                        [&](std::size_t r0, std::size_t r1) {
                            detail::gemm_accumulate(Aj + r0 * K_, Bj, Cj + r0 * N_,
                                                    r1 - r0, K_, N_);
                        });
                }
            });
        return core::Status::make_ok();
    }

    [[nodiscard]] double estimated_flops(const graph::Node& node) const override {
        const auto& shA = node.input(0)->shape();
        const auto& shC = node.output(0)->shape();
        if (shA.rank() < 2 || shC.rank() < 2) return 0.0;
        auto out_elems = shC.num_elements();
        if (!out_elems) return 0.0;
        // 2 FLOPs per MAC: 2 * (batches * M * N) * K
        return 2.0 * static_cast<double>(*out_elems) *
               static_cast<double>(shA[shA.rank() - 1]);
    }

private:
    [[nodiscard]] core::Status build_plan(const graph::Node& node) {
        if (node.inputs().size() < 2 || node.outputs().empty())
            return core::Status::invalid_argument("MatMul: node arity mismatch");

        const auto& shA = node.input(0)->shape();
        const auto& shB = node.input(1)->shape();
        const auto& shC = node.output(0)->shape();
        if (shA.rank() < 2 || shB.rank() < 2)
            return core::Status::unimplemented(
                "MatMul: 1-D operands not implemented, got " +
                shA.to_string() + " x " + shB.to_string());
        if (!shA.fully_static() || !shB.fully_static() || !shC.fully_static())
            return core::Status::shape_error("MatMul: dynamic shape at runtime");
        if (shA[shA.rank() - 1] != shB[shB.rank() - 2])
            return core::Status::shape_error(
                "MatMul: inner dimensions do not match: " + shA.to_string() +
                " x " + shB.to_string());

        M_ = static_cast<std::size_t>(shA[shA.rank() - 2]);
        K_ = static_cast<std::size_t>(shA[shA.rank() - 1]);
        N_ = static_cast<std::size_t>(shB[shB.rank() - 1]);

        const std::size_t batch_rank = std::max(shA.rank(), shB.rank()) - 2;
        if (shC.rank() != batch_rank + 2 ||
            static_cast<std::size_t>(shC[shC.rank() - 2]) != M_ ||
            static_cast<std::size_t>(shC[shC.rank() - 1]) != N_)
            return core::Status::shape_error(
                "MatMul: output shape " + shC.to_string() + " does not match " +
                shA.to_string() + " x " + shB.to_string());

        const core::Shape a_batch(std::span(shA.dims()).first(shA.rank() - 2));
        const core::Shape b_batch(std::span(shB.dims()).first(shB.rank() - 2));
        const core::Shape c_batch(std::span(shC.dims()).first(batch_rank));

        DAEDALUS_ASSIGN_OR_RETURN(plan,
            BroadcastPlan::make(a_batch, b_batch, c_batch, "MatMul"));
        plan_ = std::move(plan);
        return core::Status::make_ok();
    }

    BroadcastPlan plan_;
    std::size_t   M_ = 0, K_ = 0, N_ = 0;
};

// - GemmKernel -
// ONNX Gemm: Y = alpha * op(A) * op(B) + beta * C
//   op(X) = X^T when transA/transB == 1.
//   C is optional and broadcast row-wise: scalar, [N], [1,N] or [M,N].

class GemmKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Gemm"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 2 || ctx.outputs.empty())
            return core::Status::invalid_argument("Gemm: need at least 2 inputs, 1 output");
        if (!ctx.node || ctx.node->inputs().size() < 2 || ctx.node->outputs().empty())
            return core::Status::invalid_argument("Gemm: node arity mismatch");

        const auto& node = *ctx.node;
        const float alpha  = attr_or(node, "alpha", 1.0f);
        const float beta   = attr_or(node, "beta", 1.0f);
        const bool  transA = attr_or(node, "transA", int64_t{0}) != 0;
        const bool  transB = attr_or(node, "transB", int64_t{0}) != 0;

        const auto& shA = node.input(0)->shape();
        const auto& shB = node.input(1)->shape();
        const auto& shY = node.output(0)->shape();
        if (shA.rank() != 2 || shB.rank() != 2)
            return core::Status::shape_error(
                "Gemm: A and B must be 2-D, got " + shA.to_string() + " x " + shB.to_string());
        if (!shA.fully_static() || !shB.fully_static() || !shY.fully_static())
            return core::Status::shape_error("Gemm: dynamic shape at runtime");

        const auto M  = static_cast<std::size_t>(transA ? shA[1] : shA[0]);
        const auto K  = static_cast<std::size_t>(transA ? shA[0] : shA[1]);
        const auto Kb = static_cast<std::size_t>(transB ? shB[1] : shB[0]);
        const auto N  = static_cast<std::size_t>(transB ? shB[0] : shB[1]);
        if (K != Kb)
            return core::Status::shape_error(
                "Gemm: inner dimensions do not match after transposes: " +
                shA.to_string() + " x " + shB.to_string());
        if (shY.rank() != 2 ||
            static_cast<std::size_t>(shY[0]) != M || static_cast<std::size_t>(shY[1]) != N)
            return core::Status::shape_error(
                "Gemm: output shape " + shY.to_string() + " != [" +
                std::to_string(M) + ", " + std::to_string(N) + "]");

        const auto* A = static_cast<const float*>(ctx.inputs[0]);
        const auto* B = static_cast<const float*>(ctx.inputs[1]);
        auto*       Y = static_cast<float*>(ctx.outputs[0]);

        std::memset(Y, 0, M * N * sizeof(float));
        if (ctx.inputs.size() >= 3 && node.inputs().size() >= 3 && beta != 0.0f) {
            DAEDALUS_RETURN_IF_ERROR(
                add_bias(static_cast<const float*>(ctx.inputs[2]),
                         node.input(2)->shape(), beta, Y, M, N));
        }

        if (!transA && !transB) {
            if (alpha == 1.0f) {
                const std::size_t row_grain =
                    std::max<std::size_t>(1, 32768 / std::max<std::size_t>(1, K * N));
                core::parallel_for(M, row_grain, ctx.num_threads,
                    [&](std::size_t r0, std::size_t r1) {
                        detail::gemm_accumulate(A + r0 * K, B, Y + r0 * N, r1 - r0, K, N);
                    });
            } else {
                for (std::size_t i = 0; i < M; ++i)
                    for (std::size_t k = 0; k < K; ++k) {
                        const float a_ik = alpha * A[i * K + k];
                        for (std::size_t j = 0; j < N; ++j)
                            Y[i * N + j] += a_ik * B[k * N + j];
                    }
            }
        } else {
            const auto lda = static_cast<std::size_t>(shA[1]);
            const auto ldb = static_cast<std::size_t>(shB[1]);
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t k = 0; k < K; ++k) {
                    const float a_ik = alpha * (transA ? A[k * lda + i] : A[i * lda + k]);
                    for (std::size_t j = 0; j < N; ++j)
                        Y[i * N + j] += a_ik * (transB ? B[j * ldb + k] : B[k * ldb + j]);
                }
        }
        return core::Status::make_ok();
    }

    [[nodiscard]] double estimated_flops(const graph::Node& node) const override {
        const auto& shY = node.output(0)->shape();
        const auto& shA = node.input(0)->shape();
        if (shY.rank() != 2 || shA.rank() != 2) return 0.0;
        const bool transA = attr_or(node, "transA", int64_t{0}) != 0;
        const int64_t K = transA ? shA[0] : shA[1];
        return 2.0 * static_cast<double>(shY[0]) * static_cast<double>(K) *
               static_cast<double>(shY[1]);
    }

private:
    template <typename T>
    [[nodiscard]] static T attr_or(const graph::Node& node, const std::string& key, T fallback) {
        if (!node.has_attr(key)) return fallback;
        const auto& attr = node.attrs().at(key);
        return attr.template is<T>() ? attr.template get<T>() : fallback;
    }

    // Y = beta * C with unidirectional broadcast (scalar, [N], [1,N], [M,N]).
    [[nodiscard]] static core::Status add_bias(
        const float* C, const core::Shape& shC, float beta,
        float* Y, std::size_t M, std::size_t N)
    {
        auto ne = shC.num_elements();
        if (!ne) return core::Status::shape_error("Gemm: dynamic bias shape");

        if (*ne == 1) {
            const float v = beta * C[0];
            for (std::size_t i = 0; i < M * N; ++i) Y[i] = v;
        } else if (*ne == N) {
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t j = 0; j < N; ++j) Y[i * N + j] = beta * C[j];
        } else if (*ne == M * N) {
            for (std::size_t i = 0; i < M * N; ++i) Y[i] = beta * C[i];
        } else {
            return core::Status::shape_error(
                "Gemm: bias shape " + shC.to_string() + " cannot broadcast to [" +
                std::to_string(M) + ", " + std::to_string(N) + "]");
        }
        return core::Status::make_ok();
    }
};

} // namespace daedalus::cpu::kernels
