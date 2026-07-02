// daedalus/scheduler/scheduler.cpp

#include "daedalus/scheduler/scheduler.hpp"
#include "daedalus/core/logger.hpp"

namespace daedalus::scheduler {

// Constant nodes carry pre-materialised data and are bound directly by the
// runtime; they never appear as execution steps.

core::Result<ExecutionPlan>
TopologicalScheduler::schedule(graph::Graph& graph) {
    DAEDALUS_ASSIGN_OR_RETURN(topo, graph.topological_order());

    ExecutionPlan plan;
    plan.num_streams = 1;
    plan.steps.reserve(topo.size());

    for (uint32_t i = 0; auto* node : topo) {
        if (node->op() == graph::OpCode::Constant) continue;
        node->set_schedule_order(i++);
        plan.steps.push_back({node, 0, false});
    }

    DAEDALUS_LOG_INFO("[Scheduler] Topological plan: {} steps", plan.steps.size());
    return plan;
}

// Assigns stream = critical_path_depth % num_streams (level scheduling).
core::Result<ExecutionPlan>
ParallelScheduler::schedule(graph::Graph& graph) {
    DAEDALUS_ASSIGN_OR_RETURN(topo, graph.topological_order());

    std::unordered_map<graph::Node*, uint32_t> levels;
    levels.reserve(topo.size());
    for (auto* node : topo) {
        uint32_t max_dep = 0;
        for (auto* inp : node->inputs()) {
            if (auto* prod = inp->producer())
                max_dep = std::max(max_dep, levels[prod] + 1);
        }
        levels[node] = max_dep;
    }

    ExecutionPlan plan;
    plan.num_streams = num_streams_;
    plan.steps.reserve(topo.size());

    for (uint32_t i = 0; auto* node : topo) {
        if (node->op() == graph::OpCode::Constant) continue;
        node->set_schedule_order(i++);
        uint32_t stream = levels[node] % num_streams_;
        plan.steps.push_back({node, stream, stream != 0});
    }

    DAEDALUS_LOG_INFO("[Scheduler] Parallel plan: {} steps, {} streams",
        plan.steps.size(), num_streams_);
    return plan;
}

} // namespace daedalus::scheduler
