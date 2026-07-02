#pragma once

// daedalus/cpu/eval.hpp
// Compile-time evaluation of a single node through the registered CPU
// kernels. Injected into ConstantFoldingPass so the optimizer module keeps
// no dependency on the CPU backend.

#include "daedalus/cpu/backend.hpp"
#include "daedalus/memory/arena.hpp"

#include <algorithm>
#include <span>
#include <string>

namespace daedalus::cpu {

inline core::Status evaluate_node(const graph::Node& node,
                                  std::span<const void* const> inputs,
                                  std::span<void* const> outputs)
{
    static const CpuBackend registrar;  // guarantees kernel registration
    auto kernel = KernelRegistry::instance().create(node.op());
    if (!kernel)
        return core::Status::unsupported_op(
            "No CPU kernel for: " + std::string(to_string(node.op())));
    DAEDALUS_RETURN_IF_ERROR(kernel->prepare(node));

    memory::ArenaAllocator arena(std::max<std::size_t>(kernel->scratch_bytes(node), 64));
    const KernelContext ctx{
        .inputs      = inputs,
        .outputs     = outputs,
        .node        = &node,
        .arena       = &arena,
        .num_threads = 1,
    };
    return kernel->execute(ctx);
}

} // namespace daedalus::cpu
