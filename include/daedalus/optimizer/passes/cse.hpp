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

#include <algorithm>
#include <bit>
#include <map>
#include <string>
#include <vector>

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
    // Attribute keys are sorted (unordered_map iteration order is not
    // deterministic) and floats are serialised bit-exactly via bit_cast.
    static std::string make_key(const graph::Node& node) {
        std::string key{to_string(node.op())};
        key += '|';
        for (auto* v : node.inputs()) { key += std::to_string(v->id()); key += ','; }
        key += '|';

        std::vector<const std::pair<const std::string, graph::Attribute>*> attrs;
        attrs.reserve(node.attrs().size());
        for (const auto& kv : node.attrs()) attrs.push_back(&kv);
        std::ranges::sort(attrs, {}, [](const auto* kv) -> const std::string& {
            return kv->first;
        });

        for (const auto* kv : attrs) {
            key += kv->first;
            key += '=';
            append_value(key, kv->second.raw());
            key += ';';
        }
        return key;
    }

    static void append_value(std::string& out, const graph::AttributeValue& value) {
        std::visit([&out](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, float>) {
                out += 'f'; out += std::to_string(std::bit_cast<uint32_t>(v));
            } else if constexpr (std::is_same_v<T, double>) {
                out += 'd'; out += std::to_string(std::bit_cast<uint64_t>(v));
            } else if constexpr (std::is_same_v<T, int64_t>) {
                out += 'i'; out += std::to_string(v);
            } else if constexpr (std::is_same_v<T, bool>) {
                out += v ? "b1" : "b0";
            } else if constexpr (std::is_same_v<T, std::string>) {
                out += 's'; out += v;
            } else if constexpr (std::is_same_v<T, std::vector<int64_t>>) {
                out += 'I';
                for (auto e : v) { out += std::to_string(e); out += ','; }
            } else if constexpr (std::is_same_v<T, std::vector<float>>) {
                out += 'F';
                for (auto e : v) { out += std::to_string(std::bit_cast<uint32_t>(e)); out += ','; }
            }
        }, value);
    }
};

} // namespace daedalus::optimizer::passes
