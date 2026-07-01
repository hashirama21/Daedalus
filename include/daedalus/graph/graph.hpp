#pragma once

// daedalus/graph/graph.hpp
// The SSA computation graph — owns all Nodes and Values.

#include "daedalus/core/status.hpp"
#include "daedalus/graph/node.hpp"
#include "daedalus/graph/value.hpp"

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace daedalus::graph {

class Graph {
public:
    explicit Graph(std::string name = "main") : name_(std::move(name)) {}

    Graph(const Graph&)            = delete;
    Graph& operator=(const Graph&) = delete;
    Graph(Graph&&)                 = default;
    Graph& operator=(Graph&&)      = default;

    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    void set_name(std::string n) { name_ = std::move(n); }

    // ── Value factory ─────────────────────────────────────────────────────────
    Value* create_value(std::string name = {}) {
        auto id = next_value_id_++;
        auto v  = std::make_unique<Value>(id, std::move(name));
        auto* p = v.get();
        values_[id] = std::move(v);
        return p;
    }

    // ── Node factory ──────────────────────────────────────────────────────────
    Node* create_node(OpCode op, std::string name = {}) {
        auto id = next_node_id_++;
        auto n  = std::make_unique<Node>(id, op, std::move(name));
        auto* p = n.get();
        nodes_.push_back(std::move(n));
        node_index_[id] = p;
        return p;
    }

    // ── Graph I/O ─────────────────────────────────────────────────────────────
    void add_input (Value* v) { inputs_.push_back(v); }
    void add_output(Value* v) { v->mark_as_output(); outputs_.push_back(v); }

    [[nodiscard]] const std::vector<Value*>& inputs()  const noexcept { return inputs_; }
    [[nodiscard]] const std::vector<Value*>& outputs() const noexcept { return outputs_; }

    // Swap `old_v` for `new_v` in the graph output list, updating is_output flags.
    void replace_output(Value* old_v, Value* new_v) {
        for (auto*& v : outputs_) {
            if (v == old_v) {
                old_v->mark_as_output(false);
                new_v->mark_as_output(true);
                v = new_v;
            }
        }
    }

    // ── Node / Value access ───────────────────────────────────────────────────
    [[nodiscard]] const std::vector<std::unique_ptr<Node>>& nodes() const noexcept { return nodes_; }
    [[nodiscard]]       std::vector<std::unique_ptr<Node>>& nodes()       noexcept { return nodes_; }

    [[nodiscard]] Node*  find_node (NodeId  id) const noexcept {
        auto it = node_index_.find(id); return it != node_index_.end() ? it->second : nullptr;
    }
    [[nodiscard]] Value* find_value(ValueId id) const noexcept {
        auto it = values_.find(id); return it != values_.end() ? it->second.get() : nullptr;
    }

    // ── Graph mutation API ────────────────────────────────────────────────────

    // Redirect every use of `old_val` as an input to `new_val`.
    // Preserves consumer lists on both values.
    void replace_all_uses(Value* old_val, Value* new_val) {
        // Copy to avoid modifying while iterating
        auto consumers_snap = old_val->consumers();
        for (auto* consumer : consumers_snap)
            consumer->replace_input(old_val, new_val);
        // replace_input already called remove_consumer; also update graph outputs
        replace_output(old_val, new_val);
    }

    // Mark `node` dead and redirect consumers of output[output_idx] to input[input_idx].
    void bypass_node(Node* node,
                     std::size_t input_idx  = 0,
                     std::size_t output_idx = 0)
    {
        if (input_idx  >= node->inputs().size())  return;
        if (output_idx >= node->outputs().size()) return;
        replace_all_uses(node->output(output_idx), node->input(input_idx));
        node->mark_dead();
    }

    // ── Traversal ─────────────────────────────────────────────────────────────
    void for_each_node_postorder(std::function<void(Node*)> fn) const;

    // Returns nodes in topological order, or an error if the graph has a cycle.
    [[nodiscard]] core::Result<std::vector<Node*>> topological_order() const;

    // ── Compaction ────────────────────────────────────────────────────────────
    // Removes dead nodes and orphaned Values not reachable from any live node,
    // graph input, or graph output (e.g. internal values after a fusion pass).
    void compact();

    // ── Stats ─────────────────────────────────────────────────────────────────
    [[nodiscard]] std::size_t num_nodes()  const noexcept { return nodes_.size(); }
    [[nodiscard]] std::size_t num_values() const noexcept { return values_.size(); }

    [[nodiscard]] std::string debug_string() const;

private:
    std::string name_;
    NodeId  next_node_id_  = 0;
    ValueId next_value_id_ = 0;

    std::vector<std::unique_ptr<Node>>               nodes_;
    std::unordered_map<NodeId,  Node*>               node_index_;
    std::unordered_map<ValueId, std::unique_ptr<Value>> values_;

    std::vector<Value*> inputs_;
    std::vector<Value*> outputs_;
};

} // namespace daedalus::graph
