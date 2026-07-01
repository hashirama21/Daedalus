#pragma once

// daedalus/cpu/backend.hpp
// CPU backend: maps OpCodes to kernel implementations.
// TensorBindings maps ValueId → raw pointer (arena or external buffer).

#include "daedalus/core/status.hpp"
#include "daedalus/cpu/kernel.hpp"
#include "daedalus/graph/operator.hpp"
#include "daedalus/memory/arena.hpp"
#include "daedalus/scheduler/scheduler.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace daedalus::cpu {

// Map: value_id → raw pointer (input or output buffer in the arena)
using TensorBindings = std::unordered_map<graph::ValueId, void*>;

// ── KernelRegistry ─────────────────────────────────────────────────────────
class KernelRegistry {
public:
    using Factory = std::function<std::unique_ptr<IKernel>()>;

    static KernelRegistry& instance() {
        static KernelRegistry reg;
        return reg;
    }

    void register_kernel(graph::OpCode op, Factory f) {
        std::unique_lock lock(mutex_);
        factories_[op] = std::move(f);
    }

    [[nodiscard]] std::unique_ptr<IKernel> create(graph::OpCode op) const {
        std::shared_lock lock(mutex_);
        auto it = factories_.find(op);
        return it != factories_.end() ? it->second() : nullptr;
    }

    [[nodiscard]] bool has(graph::OpCode op) const {
        std::shared_lock lock(mutex_);
        return factories_.count(op) > 0;
    }

private:
    KernelRegistry() = default;

    mutable std::shared_mutex                        mutex_;
    std::unordered_map<graph::OpCode, Factory>       factories_;
};

// ── KernelRegistrar ────────────────────────────────────────────────────────
template <typename K>
struct KernelRegistrar {
    explicit KernelRegistrar(graph::OpCode op) {
        KernelRegistry::instance().register_kernel(op, [] { return std::make_unique<K>(); });
    }
};

#define DAEDALUS_REGISTER_CPU_KERNEL(OpCode, KernelClass) \
    static ::daedalus::cpu::KernelRegistrar<KernelClass> _reg_##KernelClass{OpCode}

// ── CpuBackend ─────────────────────────────────────────────────────────────
class CpuBackend {
public:
    CpuBackend();

    // Clear per-session kernel cache (call when the graph changes).
    void reset() { prepared_kernels_.clear(); }

    [[nodiscard]] core::Status execute(
        const scheduler::ExecutionPlan& plan,
        memory::ArenaAllocator&          arena,
        const TensorBindings&            bindings,
        int                              num_threads = 1);

private:
    [[nodiscard]] core::Status run_node(
        const graph::Node&      node,
        memory::ArenaAllocator& arena,
        const TensorBindings&   bindings,
        int                     num_threads);

    std::unordered_map<graph::NodeId, std::unique_ptr<IKernel>> prepared_kernels_;
};

} // namespace daedalus::cpu
