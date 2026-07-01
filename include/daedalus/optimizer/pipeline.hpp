#pragma once

// daedalus/optimizer/pipeline.hpp
// Orchestrates an ordered sequence of optimisation passes.
// Passes are run in registration order; the pipeline can loop until fixpoint.

#include "daedalus/core/logger.hpp"
#include "daedalus/core/status.hpp"
#include "daedalus/graph/graph.hpp"
#include "daedalus/optimizer/pass.hpp"

#include <memory>
#include <vector>
#include <string>
#include <chrono>

namespace daedalus::optimizer {

// - PipelineStats -

struct PipelineStats {
    struct PassStat {
        std::string name;
        bool        changed       = false;
        unsigned    nodes_removed = 0;
        unsigned    nodes_fused   = 0;
        double      elapsed_ms    = 0.0;
    };
    std::vector<PassStat> passes;
    unsigned iterations = 0;
};

// - PassPipeline -

class PassPipeline {
public:
    explicit PassPipeline(std::string name = "default")
        : name_(std::move(name)) {}

    // - Registration -

    template <typename P, typename... Args>
    PassPipeline& add(Args&&... args) {
        passes_.push_back(std::make_unique<P>(std::forward<Args>(args)...));
        return *this;
    }

    PassPipeline& add(std::unique_ptr<Pass> pass) {
        passes_.push_back(std::move(pass));
        return *this;
    }

    // - Execution -

    // Run all passes once.
    [[nodiscard]] core::Result<PipelineStats>
    run_once(graph::Graph& graph) {
        PipelineStats stats;
        stats.iterations = 1;

        for (auto& pass : passes_) {
            DAEDALUS_LOG_DEBUG("Running pass: {}", pass->name());
            auto t0 = std::chrono::steady_clock::now();

            auto result = pass->run(graph);
            if (!result.is_ok()) return result.status();

            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            const auto& pr = result.value();
            stats.passes.push_back({
                std::string(pass->name()),
                pr.changed,
                pr.nodes_removed,
                pr.nodes_fused,
                ms
            });

            if (pr.changed) {
                DAEDALUS_LOG_DEBUG("  Pass {} made changes ({} nodes removed, {} fused, {:.2f}ms)",
                    pass->name(), pr.nodes_removed, pr.nodes_fused, ms);
            }
        }

        graph.compact();
        return stats;
    }

    // Run until no pass makes changes (fixpoint) or max_iterations reached.
    [[nodiscard]] core::Result<PipelineStats>
    run_to_fixpoint(graph::Graph& graph, unsigned max_iterations = 10) {
        PipelineStats total;

        for (unsigned iter = 0; iter < max_iterations; ++iter) {
            auto res = run_once(graph);
            if (!res.is_ok()) return res.status();

            ++total.iterations;
            bool any_changed = false;
            for (auto& s : res.value().passes) {
                any_changed = any_changed || s.changed;
                total.passes.push_back(s);
            }

            if (!any_changed) break;
        }

        return total;
    }

    [[nodiscard]] std::string_view name()         const noexcept { return name_; }
    [[nodiscard]] std::size_t      num_passes()   const noexcept { return passes_.size(); }

private:
    std::string                          name_;
    std::vector<std::unique_ptr<Pass>>   passes_;
};

} // namespace daedalus::optimizer
