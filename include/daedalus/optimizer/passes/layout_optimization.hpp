#pragma once

// daedalus/optimizer/passes/layout_optimization.hpp
// Rewrites layout metadata (e.g., NCHW → NHWC) on spatial ops.
// Opt-in pass, NOT in the default session pipeline: it does not yet insert
// the Transpose nodes needed to make the data match the metadata.

#include "daedalus/optimizer/pass.hpp"
#include "daedalus/core/logger.hpp"
#include "daedalus/core/types.hpp"

namespace daedalus::optimizer::passes {

class LayoutOptimizationPass final : public Pass {
public:
    explicit LayoutOptimizationPass(core::Layout target_layout = core::Layout::NHWC)
        : Pass("LayoutOptimization", PassKind::Layout)
        , target_layout_(target_layout) {}

    [[nodiscard]] core::Result<PassResult> run(graph::Graph& graph) override {
        PassResult result;

        for (auto& node : graph.nodes()) {
            if (node->is_dead()) continue;
            // Only Conv and related spatial ops care about layout.
            if (node->op() != graph::OpCode::Conv &&
                node->op() != graph::OpCode::MaxPool &&
                node->op() != graph::OpCode::AvgPool) continue;

            for (auto* v : node->outputs()) {
                if (v->type().layout == target_layout_) continue;
                DAEDALUS_LOG_DEBUG(
                    "[LayoutOpt] Value {} layout {} → {} (node {})",
                    v->id(),
                    to_string(v->type().layout),
                    to_string(target_layout_),
                    node->id());
                // TODO Ch.5: Insert Transpose nodes and update layout metadata.
                // For now, mark the value's layout as the target (metadata only).
                v->type().layout = target_layout_;
                result.changed = true;
            }
        }
        return result;
    }

private:
    core::Layout target_layout_;
};

} // namespace daedalus::optimizer::passes
