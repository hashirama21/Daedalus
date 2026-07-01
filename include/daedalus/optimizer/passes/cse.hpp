#pragma once
// daedalus/optimizer/passes/cse.hpp
// Common Subexpression Elimination.
// Two nodes are equivalent when:
//   - same OpCode
//   - same inputs (same Value pointers, same order)
//   - same attributes
// The second occurrence is replaced by the first.

#include "daedalus/optimizer/pass.hpp"
#include "daedalus/core/logger.hpp"

#include <map>
#include <sstream>

namespace daedalus::optimizer::passes {

class CSEPass final : public Pass {
public:
    CSEPass() : Pass("CSE", PassKind::Eliminate) {}

    [[nodiscard]] core::Result<PassResult> run(graph::Graph& graph) override {
        PassResult result;

        // Map: canonical_key -> first Node that produced equivalent output
        std::map<std::string, graph::Node*> seen;

        DAEDALUS_ASSIGN_OR_RETURN(topo, graph.topological_order());
        for (auto* node : topo) {
            if (node->is_dead()) continue;
            // Skip side-effect nodes
            if (node->op() == graph::OpCode::Input  ||
                node->op() == graph::OpCode::Output ||
                node->op() == graph::OpCode::Constant) continue;
            if (node->outputs().size() != 1) continue; // only single-output for now

            std::string key = make_key(*node);
            auto it = seen.find(key);
            if (it == seen.end()) {
                seen[key] = node;
            } else {
                // Replace this node's output with the first node's output
                DAEDALUS_LOG_DEBUG("[CSE] Node {}({}) duplicates {}({})",
                    node->id(), to_string(node->op()),
                    it->second->id(), to_string(it->second->op()));
                graph.replace_all_uses(node->output(0), it->second->output(0));
                node->mark_dead();
                ++result.nodes_removed;
                result.changed = true;
            }
        }
        return result;
    }

private:
    static std::string make_key(const graph::Node& node) {
        std::ostringstream oss;
        oss << to_string(node.op()) << "|";
        for (auto* v : node.inputs()) oss << v->id() << ",";
        oss << "|";
        // Include attribute hash (simplified: just concat key/value pairs)
        for (auto& [k, attr] : node.attrs()) {
            oss << k << "=";
            std::visit([&](auto&& v) {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_arithmetic_v<T>) oss << v;
                else if constexpr (std::is_same_v<T, std::string>) oss << v;
            }, attr.raw());
            oss << ";";
        }
        return oss.str();
    }
};

} // namespace daedalus::optimizer::passes
