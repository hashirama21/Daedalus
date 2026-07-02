#pragma once

// daedalus/cpu/kernel.hpp
// Abstract kernel interface for the CPU backend.
// Each operator has one or more kernel implementations; the backend selects
// the best one at runtime (direct, Winograd, GEMM, etc.).

#include "daedalus/core/status.hpp"
#include "daedalus/graph/node.hpp"
#include "daedalus/memory/arena.hpp"

#include <span>
#include <string_view>

namespace daedalus::cpu {

// - KernelContext -

struct KernelContext {
    std::span<const void* const> inputs;
    std::span<void* const>       outputs;
    const graph::Node*           node   = nullptr;
    memory::ArenaAllocator*      arena  = nullptr;  // scratch space
    int                          num_threads = 1;
};

// - IKernel -

class IKernel {
public:
    virtual ~IKernel() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

    // Called once before inference to validate shapes and pre-compute constants.
    [[nodiscard]] virtual core::Status prepare(const graph::Node& node) { return core::Status::make_ok(); }

    // Called every inference pass - must be allocation-free.
    [[nodiscard]] virtual core::Status execute(const KernelContext& ctx) = 0;

    // Arena scratch bytes needed by execute(); sized into the arena beyond
    // the planned-tensor prefix.
    [[nodiscard]] virtual std::size_t scratch_bytes(const graph::Node&) const { return 0; }

    // Estimated FLOPs for kernel selection heuristics.
    [[nodiscard]] virtual double estimated_flops(const graph::Node& node) const { return 0.0; }
};

} // namespace daedalus::cpu
