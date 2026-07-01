#pragma once
// daedalus/optimizer/passes/identity_elimination.hpp
// Removes Identity nodes by bypassing them via the graph mutation API.

#include "daedalus/optimizer/pass.hpp"
#include "daedalus/core/logger.hpp"

namespace daedalus::optimizer::passes {

class IdentityEliminationPass final : public Pass {
public:
    IdentityEliminationPass() : Pass("IdentityElimination", PassKind::Eliminate) {}

    [[nodiscard]] core::Result<PassResult> run(graph::Graph& graph) override {
        PassResult result;
        for (auto& node : graph.nodes()) {
            if (node->is_dead()) continue;
            if (node->op() != graph::OpCode::Identity) continue;
            if (node->inputs().size() != 1 || node->outputs().size() != 1) continue;

            DAEDALUS_LOG_DEBUG("[IdentityElimination] Bypassing Identity node {}", node->id());
            graph.bypass_node(node.get(), 0, 0);
            ++result.nodes_removed;
            result.changed = true;
        }
        return result;
    }
};

} // namespace daedalus::optimizer::passes
