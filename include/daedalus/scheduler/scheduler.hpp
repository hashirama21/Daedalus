#pragma once

// daedalus/scheduler/scheduler.hpp
// Determines the execution order of nodes in the graph.
// Strategy pattern - multiple scheduling policies can be plugged in.

#include "daedalus/core/status.hpp"
#include "daedalus/graph/graph.hpp"

#include <vector>
#include <string_view>

namespace daedalus::scheduler {

// - ExecutionPlan -

struct ExecutionStep {
    graph::Node* node;
    uint32_t     stream_id = 0;    // CUDA stream or CPU thread pool slot
    bool         async     = false;
};

struct ExecutionPlan {
    std::vector<ExecutionStep> steps;
    uint32_t                   num_streams = 1;
};

// - IScheduler (Strategy interface) -

class IScheduler {
public:
    virtual ~IScheduler() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

    [[nodiscard]] virtual core::Result<ExecutionPlan>
    schedule(graph::Graph& graph) = 0;
};

// - TopologicalScheduler -
// Simple single-stream topological-sort scheduler.

class TopologicalScheduler final : public IScheduler {
public:
    [[nodiscard]] std::string_view name() const noexcept override {
        return "TopologicalScheduler";
    }

    [[nodiscard]] core::Result<ExecutionPlan>
    schedule(graph::Graph& graph) override;
};

// - ParallelScheduler -
// Assigns independent nodes to different streams for parallel execution.

class ParallelScheduler final : public IScheduler {
public:
    explicit ParallelScheduler(uint32_t num_streams = 4)
        : num_streams_(num_streams) {}

    [[nodiscard]] std::string_view name() const noexcept override {
        return "ParallelScheduler";
    }

    [[nodiscard]] core::Result<ExecutionPlan>
    schedule(graph::Graph& graph) override;

private:
    uint32_t num_streams_;
};

} // namespace daedalus::scheduler
