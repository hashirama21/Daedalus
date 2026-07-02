#pragma once

// daedalus/cpu/kernels/matmul.hpp
// Cache-blocked GEMM kernels. 2-D operands only: batched MatMul returns
// Unimplemented. Future: BLIS micro-kernel or OpenBLAS.

#include "daedalus/cpu/kernel.hpp"

#include <algorithm>
#include <cstring>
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
// C = A * B  where A:[M,K], B:[K,N], C:[M,N]

class NaiveMatMulKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::NaiveMatMul"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 2 || ctx.outputs.empty())
            return core::Status::invalid_argument("MatMul: need 2 inputs, 1 output");
        if (!ctx.node || ctx.node->inputs().size() < 2 || ctx.node->outputs().empty())
            return core::Status::invalid_argument("MatMul: node arity mismatch");

        const auto& shA = ctx.node->input(0)->shape();
        const auto& shB = ctx.node->input(1)->shape();
        const auto& shC = ctx.node->output(0)->shape();
        if (shA.rank() != 2 || shB.rank() != 2)
            return core::Status::unimplemented(
                "MatMul: only 2-D operands are supported (batched MatMul not implemented), got " +
                shA.to_string() + " x " + shB.to_string());
        if (!shA.fully_static() || !shB.fully_static() || !shC.fully_static())
            return core::Status::shape_error("MatMul: dynamic shape at runtime");
        if (shA[1] != shB[0])
            return core::Status::shape_error(
                "MatMul: inner dimensions do not match: " + shA.to_string() +
                " x " + shB.to_string());
        if (shC.rank() != 2 || shC[0] != shA[0] || shC[1] != shB[1])
            return core::Status::shape_error(
                "MatMul: output shape " + shC.to_string() + " != [" +
                std::to_string(shA[0]) + ", " + std::to_string(shB[1]) + "]");

        const auto* A = static_cast<const float*>(ctx.inputs[0]);
        const auto* B = static_cast<const float*>(ctx.inputs[1]);
        auto*       C = static_cast<float*>(ctx.outputs[0]);

        const auto M = static_cast<std::size_t>(shA[0]);
        const auto K = static_cast<std::size_t>(shA[1]);
        const auto N = static_cast<std::size_t>(shB[1]);

        std::memset(C, 0, M * N * sizeof(float));
        detail::gemm_accumulate(A, B, C, M, K, N);
        return core::Status::make_ok();
    }

    [[nodiscard]] double estimated_flops(const graph::Node& node) const override {
        const auto& shA = node.input(0)->shape();
        const auto& shB = node.input(1)->shape();
        if (shA.rank() != 2 || shB.rank() != 2) return 0.0;
        return 2.0 * static_cast<double>(shA[0]) * static_cast<double>(shA[1]) *
               static_cast<double>(shB[1]);  // 2 FLOPs per MAC
    }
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
                detail::gemm_accumulate(A, B, Y, M, K, N);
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
