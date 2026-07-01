#pragma once

// daedalus/optimizer/passes/dead_node_elimination.hpp
// Removes nodes whose outputs are never consumed by any live output.

#include "daedalus/optimizer/pass.hpp"

#include <unordered_set>

namespace daedalus::optimizer::passes {

class DeadNodeEliminationPass final : public Pass {
public:
    DeadNodeEliminationPass() : Pass("DeadNodeElimination", PassKind::Eliminate) {}

    [[nodiscard]] core::Result<PassResult> run(graph::Graph& graph) override {
        PassResult result;

        std::unordered_set<graph::Value*> live;
        for (auto* v : graph.outputs()) mark_live(v, live);

        for (auto& node : graph.nodes()) {
            if (node->is_dead()) continue;
            if (node->op() == graph::OpCode::Input ||
                node->op() == graph::OpCode::Constant) continue;

            bool any_live = false;
            for (auto* out : node->outputs()) {
                if (live.count(out)) { any_live = true; break; }
            }
            if (!any_live) {
                node->mark_dead();
                ++result.nodes_removed;
                result.changed = true;
            }
        }
        return result;
    }

private:
    void mark_live(graph::Value* v, std::unordered_set<graph::Value*>& live) const {
        if (live.count(v)) return;
        live.insert(v);
        if (auto* prod = v->producer()) {
            for (auto* inp : prod->inputs()) mark_live(inp, live);
        }
    }
};

} // namespace daedalus::optimizer::passes
