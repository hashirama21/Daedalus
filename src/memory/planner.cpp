// daedalus/memory/planner.cpp

#include "daedalus/memory/planner.hpp"
#include "daedalus/core/logger.hpp"

#include <algorithm>
#include <limits>
#include <queue>
#include <ranges>
#include <vector>

namespace daedalus::memory {

// Step 1: Lifetime analysis
// For each Value, record [first_use, last_use] in topological step indices.
// Graph inputs have no producer node — their first_use is 0 (always pre-loaded).
// Values produced at step k have first_use == k; last_use is the highest step
// at which they are consumed.

std::unordered_map<graph::ValueId, Lifetime>
MemoryPlanner::compute_lifetimes(
    const graph::Graph&              graph,
    const std::vector<graph::Node*>& topo_order) const
{
    std::unordered_map<graph::ValueId, Lifetime> lifetimes;
    lifetimes.reserve(graph.num_values());

    // Values backed by constant data (weights, folded scalars) are bound
    // directly to their storage and never receive an arena slot.
    for (uint32_t step = 0; step < static_cast<uint32_t>(topo_order.size()); ++step) {
        auto* node = topo_order[step];
        for (auto* v : node->inputs()) {
            if (v->has_constant_data()) continue;
            lifetimes[v->id()].last_use = std::max(lifetimes[v->id()].last_use, step);
        }
        for (auto* v : node->outputs()) {
            if (v->has_constant_data()) continue;
            // std::min: first visit sets first_use; later visits (same value,
            // different node) are impossible in SSA but safe to handle.
            lifetimes[v->id()].first_use =
                std::min(lifetimes[v->id()].first_use, step);
            lifetimes[v->id()].last_use  = step;
        }
    }

    // Graph outputs must stay alive past the last computation step.
    const uint32_t end = static_cast<uint32_t>(topo_order.size());
    for (auto* v : graph.outputs())
        if (!v->has_constant_data())
            lifetimes[v->id()].last_use = end;

    // Values with no producer (graph inputs) are live from step 0.
    for (auto& [id, lt] : lifetimes) {
        if (lt.first_use == std::numeric_limits<uint32_t>::max())
            lt.first_use = 0;
    }

    return lifetimes;
}

// Step 2: O(n log n) interval graph colouring
// Sort intervals by first_use, then sweep with a min-heap of finished slots.
// Each slot can be reused by the next interval that starts after the slot's
// last_use.  Heap key = last_use so we can efficiently find the slot that
// finished earliest.

std::unordered_map<graph::ValueId, uint32_t>
MemoryPlanner::colour(
    const std::unordered_map<graph::ValueId, Lifetime>& lifetimes) const
{
    // Sort by first_use for a deterministic, reproducible assignment.
    std::vector<std::pair<graph::ValueId, Lifetime>> sorted(
        lifetimes.begin(), lifetimes.end());
    std::ranges::sort(sorted, {}, [](const auto& p) { return p.second.first_use; });

    std::unordered_map<graph::ValueId, uint32_t> colours;
    colours.reserve(sorted.size());

    // Min-heap: (last_use_of_freed_interval, freed_colour).
    // Top = slot that became free earliest = best candidate for reuse.
    using Slot = std::pair<uint32_t, uint32_t>;
    std::priority_queue<Slot, std::vector<Slot>, std::greater<Slot>> free_slots;

    // Active intervals: (last_use, colour) ordered so we can free finished ones.
    std::priority_queue<Slot, std::vector<Slot>, std::greater<Slot>> active;

    uint32_t next_colour = 0;

    for (auto& [id, lt] : sorted) {
        // Retire any interval that ended strictly before this one starts.
        while (!active.empty() && active.top().first < lt.first_use) {
            free_slots.push(active.top());
            active.pop();
        }

        uint32_t c;
        if (!free_slots.empty()) {
            c = free_slots.top().second;
            free_slots.pop();
        } else {
            c = next_colour++;
        }
        colours[id] = c;
        active.push({lt.last_use, c});
    }

    DAEDALUS_LOG_DEBUG("[MemoryPlanner] {} colours (buffer slots)", next_colour);
    return colours;
}

// Step 3: Offset assignment
// For each slot, compute the maximum tensor size across all values sharing it,
// then pack slots sequentially with 64-byte alignment.

MemoryPlan
MemoryPlanner::assign_offsets(
    const graph::Graph&                              graph,
    const std::unordered_map<graph::ValueId, uint32_t>& colours,
    core::DataType                                   dtype) const
{
    constexpr std::size_t kAlign    = 64;
    const     std::size_t elem_size = core::size_of(dtype);

    // Determine maximum tensor size required per slot.
    std::unordered_map<uint32_t, std::size_t> slot_sizes;
    for (auto& [id, slot] : colours) {
        auto* v = graph.find_value(id);
        if (!v) continue;
        auto ne = v->shape().num_elements();
        if (!ne) continue;  // dynamic shape — skip (will use external pointer)
        slot_sizes[slot] = std::max(slot_sizes[slot], *ne * elem_size);
    }

    // Sort slots so packing order is deterministic.
    std::vector<std::pair<uint32_t, std::size_t>> slot_list(
        slot_sizes.begin(), slot_sizes.end());
    std::ranges::sort(slot_list, {}, [](const auto& p) { return p.first; });

    std::unordered_map<uint32_t, std::size_t> slot_offsets;
    std::size_t current = 0;
    for (auto& [slot, size] : slot_list) {
        slot_offsets[slot] = current;
        current += (size + kAlign - 1) & ~(kAlign - 1);  // align up
    }

    MemoryPlan plan;
    plan.total_bytes = current;
    plan.allocations.reserve(colours.size());

    for (auto& [id, slot] : colours) {
        auto* v = graph.find_value(id);
        if (!v) continue;
        auto     ne     = v->shape().num_elements();
        std::size_t bytes  = ne ? (*ne * elem_size) : 0;
        std::size_t offset = slot_offsets.count(slot) ? slot_offsets.at(slot) : 0;

        plan.allocations.push_back({id, offset, bytes, slot});
        plan.value_to_offset[id] = offset;
    }

    return plan;
}

core::Result<MemoryPlan>
MemoryPlanner::plan(const graph::Graph& graph, core::DataType dtype)
{
    DAEDALUS_LOG_INFO("[MemoryPlanner] Planning graph '{}'", graph.name());

    DAEDALUS_ASSIGN_OR_RETURN(topo, graph.topological_order());

    auto lifetimes = compute_lifetimes(graph, topo);
    auto colours   = colour(lifetimes);
    auto mp        = assign_offsets(graph, colours, dtype);

    DAEDALUS_LOG_INFO("[MemoryPlanner] {} bytes total, {} allocations",
        mp.total_bytes, mp.allocations.size());
    return mp;
}

} // namespace daedalus::memory
