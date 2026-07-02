#pragma once
// daedalus/optimizer/passes/constant_folding.hpp
// Evaluates at compile-time nodes whose ALL inputs are known constants.
// Supports scalar arithmetic: Add, Sub, Mul, Div, Neg, Abs, Sqrt, Exp, Log.
// Tensor constant folding (e.g. large weight initializers) is deferred to Ch.4.

#include "daedalus/optimizer/pass.hpp"
#include "daedalus/core/logger.hpp"

#include <cmath>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace daedalus::optimizer::passes {

class ConstantFoldingPass final : public Pass {
public:
    ConstantFoldingPass() : Pass("ConstantFolding", PassKind::Simplify) {}

    [[nodiscard]] core::Result<PassResult> run(graph::Graph& graph) override {
        PassResult result;

        // Collect all compile-time scalar constants
        std::unordered_map<graph::ValueId, float> const_scalars;
        for (auto& node : graph.nodes()) {
            if (node->op() != graph::OpCode::Constant) continue;
            if (node->has_attr("scalar_f32"))
                const_scalars[node->output(0)->id()] = node->attr<float>("scalar_f32");
        }

        DAEDALUS_ASSIGN_OR_RETURN(topo, graph.topological_order());
        for (auto* node : topo) {
            if (node->is_dead()) continue;
            if (node->op() == graph::OpCode::Constant) continue;
            if (node->op() == graph::OpCode::Input)    continue;
            if (node->outputs().size() != 1) continue;

            // Check all inputs are scalar constants
            bool all_const = true;
            std::vector<float> input_vals;
            for (auto* inp : node->inputs()) {
                auto it = const_scalars.find(inp->id());
                if (it == const_scalars.end()) { all_const = false; break; }
                input_vals.push_back(it->second);
            }
            if (!all_const || input_vals.empty()) continue;

            // Evaluate
            std::optional<float> folded;
            switch (node->op()) {
                case graph::OpCode::Add: if (input_vals.size()>=2) folded = input_vals[0] + input_vals[1]; break;
                case graph::OpCode::Sub: if (input_vals.size()>=2) folded = input_vals[0] - input_vals[1]; break;
                case graph::OpCode::Mul: if (input_vals.size()>=2) folded = input_vals[0] * input_vals[1]; break;
                case graph::OpCode::Div: if (input_vals.size()>=2 && input_vals[1]!=0.f) folded = input_vals[0] / input_vals[1]; break;
                case graph::OpCode::Neg:  if (input_vals.size()>=1) folded = -input_vals[0]; break;
                case graph::OpCode::Abs:  if (input_vals.size()>=1) folded = std::abs(input_vals[0]); break;
                case graph::OpCode::Sqrt: if (input_vals.size()>=1) folded = std::sqrt(input_vals[0]); break;
                case graph::OpCode::Exp:  if (input_vals.size()>=1) folded = std::exp(input_vals[0]); break;
                case graph::OpCode::Log:  if (input_vals.size()>=1 && input_vals[0]>0.f) folded = std::log(input_vals[0]); break;
                default: break;
            }

            if (!folded) continue;

            DAEDALUS_LOG_DEBUG("[ConstantFolding] Node {}({}) -> {}", node->id(), to_string(node->op()), *folded);

            // Create a replacement Constant node
            auto* const_node = graph.create_node(graph::OpCode::Constant,
                "const_fold_" + std::to_string(node->id()));
            const_node->set_attr("scalar_f32", *folded);

            auto* const_out = graph.create_value("cf_" + std::to_string(node->id()));
            const_out->set_type(node->output(0)->type());
            const_out->set_producer(const_node);
            const_node->add_output(const_out);

            std::vector<std::byte> bytes(sizeof(float));
            std::memcpy(bytes.data(), &*folded, sizeof(float));
            const_out->set_constant_data(std::move(bytes));

            graph.replace_all_uses(node->output(0), const_out);
            node->mark_dead();

            const_scalars[const_out->id()] = *folded;
            ++result.nodes_removed;
            result.changed = true;
        }
        return result;
    }
};

} // namespace daedalus::optimizer::passes
