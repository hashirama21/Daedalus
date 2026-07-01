#pragma once

// daedalus/memory/planner.hpp
// Assigns buffer offsets to tensors, maximising reuse via lifetime analysis.
//
// Algorithm:
//   1. Lifetime analysis  → [first_use, last_use] per Value
//   2. Interval graph colouring (O(n log n)) → buffer slot per Value
//   3. Offset packing → contiguous cache-aligned arena layout

#include "daedalus/core/status.hpp"
#include "daedalus/core/types.hpp"
#include "daedalus/graph/graph.hpp"

#include <cstddef>
#include <limits>
#include <unordered_map>
#include <vector>

namespace daedalus::memory {

struct Lifetime {
    // UINT32_MAX means "not yet assigned" (produced values only).
    // Graph inputs are always 0 (live from the very first step).
    uint32_t first_use = std::numeric_limits<uint32_t>::max();
    uint32_t last_use  = 0;

    [[nodiscard]] bool overlaps(const Lifetime& other) const noexcept {
        return first_use <= other.last_use && other.first_use <= last_use;
    }
};

struct BufferAllocation {
    graph::ValueId value_id = graph::kInvalidValueId;
    std::size_t    offset   = 0;   // byte offset within the arena
    std::size_t    size     = 0;   // bytes required
    uint32_t       slot     = 0;   // colour assigned by graph-colouring
};

struct MemoryPlan {
    std::vector<BufferAllocation>                    allocations;
    std::unordered_map<graph::ValueId, std::size_t>  value_to_offset;
    std::size_t total_bytes = 0;

    [[nodiscard]] std::size_t offset_of(graph::ValueId id) const {
        return value_to_offset.at(id);
    }
};

class MemoryPlanner {
public:
    [[nodiscard]] core::Result<MemoryPlan>
    plan(const graph::Graph& graph,
         core::DataType      default_dtype = core::DataType::Float32);

private:
    std::unordered_map<graph::ValueId, Lifetime>
    compute_lifetimes(const graph::Graph&              graph,
                      const std::vector<graph::Node*>& topo_order) const;

    // O(n log n) interval graph colouring via sorted-sweep + min-heap.
    std::unordered_map<graph::ValueId, uint32_t>
    colour(const std::unordered_map<graph::ValueId, Lifetime>& lifetimes) const;

    MemoryPlan
    assign_offsets(const graph::Graph&                              graph,
                   const std::unordered_map<graph::ValueId, uint32_t>& colours,
                   core::DataType                                    dtype) const;
};

} // namespace daedalus::memory
