// daedalus/graph/graph.cpp

#include "daedalus/graph/graph.hpp"

#include <algorithm>
#include <sstream>
#include <unordered_set>

namespace daedalus::graph {

// Topological sort (Kahn's algorithm)
// Returns an error if the graph has a cycle (output.size() < active node count).

core::Result<std::vector<Node*>> Graph::topological_order() const {
    std::unordered_map<Node*, std::size_t> in_degree;
    for (auto& n : nodes_) {
        if (!n->is_dead()) in_degree[n.get()] = 0;
    }
    for (auto& n : nodes_) {
        if (n->is_dead()) continue;
        for (auto* out : n->outputs()) {
            for (auto* consumer : out->consumers()) {
                if (!consumer->is_dead()) ++in_degree[consumer];
            }
        }
    }

    std::vector<Node*> queue;
    queue.reserve(in_degree.size());
    for (auto& [node, deg] : in_degree) {
        if (deg == 0) queue.push_back(node);
    }

    std::vector<Node*> order;
    order.reserve(in_degree.size());
    while (!queue.empty()) {
        auto* n = queue.back();
        queue.pop_back();
        order.push_back(n);
        for (auto* out : n->outputs()) {
            for (auto* consumer : out->consumers()) {
                if (consumer->is_dead()) continue;
                if (--in_degree[consumer] == 0) queue.push_back(consumer);
            }
        }
    }

    if (order.size() != in_degree.size()) {
        return core::Status::internal(
            "Graph '" + name_ + "' contains a cycle — topological sort failed");
    }
    return order;
}

void Graph::for_each_node_postorder(std::function<void(Node*)> fn) const {
    std::unordered_set<Node*> visited;
    std::function<void(Node*)> dfs = [&](Node* n) {
        if (!visited.insert(n).second) return;
        for (auto* inp : n->inputs())
            if (inp->producer()) dfs(inp->producer());
        fn(n);
    };
    for (auto* out : outputs_)
        if (out->producer()) dfs(out->producer());
}

// Phase 1: remove dead nodes and rebuild the index.
// Phase 2: remove Values unreachable from any live node, graph input, or output
//          (e.g. intermediate values left dangling after a fusion pass).

void Graph::compact() {
    // Detach dead nodes from producer/consumer lists before destroying them,
    // otherwise surviving Values keep dangling Node pointers.
    for (auto& n : nodes_) {
        if (!n->is_dead()) continue;
        for (auto* v : n->inputs())  v->remove_consumer(n.get());
        for (auto* v : n->outputs())
            if (v->producer() == n.get()) v->set_producer(nullptr);
    }

    auto it = std::remove_if(nodes_.begin(), nodes_.end(),
        [](const std::unique_ptr<Node>& n) { return n->is_dead(); });
    nodes_.erase(it, nodes_.end());

    node_index_.clear();
    for (auto& n : nodes_) node_index_[n->id()] = n.get();

    std::unordered_set<ValueId> keep;
    keep.reserve(values_.size());
    for (auto* v : inputs_)  keep.insert(v->id());
    for (auto* v : outputs_) keep.insert(v->id());
    for (auto& n : nodes_) {
        for (auto* v : n->inputs())  keep.insert(v->id());
        for (auto* v : n->outputs()) keep.insert(v->id());
    }
    std::erase_if(values_, [&](const auto& kv) { return !keep.contains(kv.first); });
}

std::string Graph::debug_string() const {
    std::ostringstream oss;
    oss << "Graph[" << name_ << "] ("
        << num_nodes() << " nodes, " << num_values() << " values)\n";
    oss << "Inputs:";
    for (auto* v : inputs_) oss << " " << v->debug_string();
    oss << "\nOutputs:";
    for (auto* v : outputs_) oss << " " << v->debug_string();
    oss << "\nNodes:\n";
    for (auto& n : nodes_)
        if (!n->is_dead()) oss << "  " << n->debug_string() << "\n";
    return oss.str();
}

} // namespace daedalus::graph
