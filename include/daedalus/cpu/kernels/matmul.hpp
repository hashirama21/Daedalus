#pragma once

// daedalus/cpu/kernels/matmul.hpp
// Naive + cache-blocked GEMM for the CPU backend.
// Future: replace inner loop with BLIS micro-kernel or use OpenBLAS.

#include "daedalus/cpu/kernel.hpp"

#include <cassert>
#include <cstring>

namespace daedalus::cpu::kernels {

// - NaiveMatMulKernel -
// C = A * B  where A:[M,K], B:[K,N], C:[M,N]

class NaiveMatMulKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::NaiveMatMul"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 2 || ctx.outputs.empty())
            return core::Status::invalid_argument("MatMul: need 2 inputs, 1 output");

        const auto* A   = static_cast<const float*>(ctx.inputs[0]);
        const auto* B   = static_cast<const float*>(ctx.inputs[1]);
        auto*       C   = static_cast<float*>(ctx.outputs[0]);

        const auto& shA = ctx.node->input(0)->shape();
        const auto& shB = ctx.node->input(1)->shape();
        if (shA.rank() < 2 || shB.rank() < 2)
            return core::Status::shape_error("MatMul: rank < 2");

        const std::size_t M = static_cast<std::size_t>(shA[shA.rank()-2]);
        const std::size_t K = static_cast<std::size_t>(shA[shA.rank()-1]);
        const std::size_t N = static_cast<std::size_t>(shB[shB.rank()-1]);

        std::memset(C, 0, M * N * sizeof(float));

        // Cache-blocked GEMM (tile size tuned for L1 cache)
        constexpr std::size_t TILE = 32;
        for (std::size_t ii = 0; ii < M; ii += TILE) {
            for (std::size_t kk = 0; kk < K; kk += TILE) {
                for (std::size_t jj = 0; jj < N; jj += TILE) {
                    const std::size_t i_end = std::min(ii + TILE, M);
                    const std::size_t k_end = std::min(kk + TILE, K);
                    const std::size_t j_end = std::min(jj + TILE, N);
                    for (std::size_t i = ii; i < i_end; ++i)
                        for (std::size_t k = kk; k < k_end; ++k) {
                            const float a_ik = A[i * K + k];
                            for (std::size_t j = jj; j < j_end; ++j)
                                C[i * N + j] += a_ik * B[k * N + j];
                        }
                }
            }
        }
        return core::Status::make_ok();
    }

    [[nodiscard]] double estimated_flops(const graph::Node& node) const override {
        const auto& shA = node.input(0)->shape();
        const auto& shB = node.input(1)->shape();
        if (shA.rank() < 2 || shB.rank() < 2) return 0.0;
        auto M = shA[shA.rank()-2], K = shA[shA.rank()-1], N = shB[shB.rank()-1];
        return static_cast<double>(2 * M * K * N);  // 2 FLOPs per MAC
    }
};

} // namespace daedalus::cpu::kernels
