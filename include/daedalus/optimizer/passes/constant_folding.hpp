#pragma once
// daedalus/optimizer/passes/constant_folding.hpp
// Evaluates at compile time nodes whose inputs are all known constants.
//
// With an injected NodeEvaluator (e.g. cpu::evaluate_node) any node with a
// registered kernel is folded over full tensors. Without one, the pass falls
// back to scalar arithmetic (Add, Sub, Mul, Div, Neg, Abs, Sqrt, Exp, Log)
// so the optimizer module keeps no backend dependency.

#include "daedalus/optimizer/pass.hpp"
#include "daedalus/core/logger.hpp"

#include <cmath>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace daedalus::optimizer::passes {

class ConstantFoldingPass final : public Pass {
public:
    using NodeEvaluator = std::function<core::Status(
        const graph::Node&, std::span<const void* const>, std::span<void* const>)>;

    // Folded outputs above this size are kept as computation (memory guard).
    static constexpr std::size_t kMaxFoldedElements = 1u << 20;

    ConstantFoldingPass() : Pass("ConstantFolding", PassKind::Simplify) {}
    explicit ConstantFoldingPass(NodeEvaluator eval)
        : Pass("ConstantFolding", PassKind::Simplify), eval_(std::move(eval)) {}

    [[nodiscard]] core::Result<PassResult> run(graph::Graph& graph) override {
        return eval_ ? run_tensor_folding(graph) : run_scalar_folding(graph);
    }

private:
    // - Tensor folding via the injected evaluator -

    [[nodiscard]] core::Result<PassResult> run_tensor_folding(graph::Graph& graph) {
        PassResult result;
        DAEDALUS_ASSIGN_OR_RETURN(topo, graph.topological_order());

        for (auto* node : topo) {
            if (node->is_dead()) continue;
            if (node->op() == graph::OpCode::Constant ||
                node->op() == graph::OpCode::Input ||
                node->op() == graph::OpCode::Output) continue;
            if (node->outputs().size() != 1 || node->inputs().empty()) continue;

            auto* out_val = node->output(0);
            if (out_val->dtype() != core::DataType::Float32) continue;
            auto ne = out_val->shape().num_elements();
            if (!ne || *ne == 0 || *ne > kMaxFoldedElements) continue;

            bool all_const = true;
            std::vector<const void*> ins;
            ins.reserve(node->inputs().size());
            for (auto* v : node->inputs()) {
                if (!v->has_constant_data()) { all_const = false; break; }
                ins.push_back(v->constant_data());
            }
            if (!all_const) continue;

            std::vector<std::byte> data(*ne * core::size_of(out_val->dtype()));
            void* outp = data.data();
            auto st = eval_(*node, ins, std::span<void* const>(&outp, 1));
            if (!st.is_ok()) {
                DAEDALUS_LOG_DEBUG("[ConstantFolding] Node {}({}) not folded: {}",
                    node->id(), to_string(node->op()), st.message());
                continue;
            }

            DAEDALUS_LOG_DEBUG("[ConstantFolding] Folded node {}({}) -> {} elements",
                node->id(), to_string(node->op()), *ne);
            replace_with_constant(graph, node, std::move(data), *ne);
            ++result.nodes_removed;
            result.changed = true;
        }
        return result;
    }

    // - Scalar fallback (no evaluator injected) -

    [[nodiscard]] core::Result<PassResult> run_scalar_folding(graph::Graph& graph) {
        PassResult result;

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

            bool all_const = true;
            std::vector<float> input_vals;
            for (auto* inp : node->inputs()) {
                auto it = const_scalars.find(inp->id());
                if (it == const_scalars.end()) { all_const = false; break; }
                input_vals.push_back(it->second);
            }
            if (!all_const || input_vals.empty()) continue;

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

            DAEDALUS_LOG_DEBUG("[ConstantFolding] Node {}({}) -> {}",
                node->id(), to_string(node->op()), *folded);

            std::vector<std::byte> bytes(sizeof(float));
            std::memcpy(bytes.data(), &*folded, sizeof(float));
            auto* cval = replace_with_constant(graph, node, std::move(bytes), 1);
            const_scalars[cval->id()] = *folded;
            ++result.nodes_removed;
            result.changed = true;
        }
        return result;
    }

    // Replaces node's single output with a materialised Constant.
    static graph::Value* replace_with_constant(graph::Graph& graph, graph::Node* node,
                                               std::vector<std::byte> data,
                                               std::size_t num_elements)
    {
        auto* cnode = graph.create_node(graph::OpCode::Constant,
            "const_fold_" + std::to_string(node->id()));
        auto* cval = graph.create_value("cf_" + std::to_string(node->id()));
        cval->set_type(node->output(0)->type());

        if (num_elements == 1 && data.size() == sizeof(float)) {
            float f = 0.0f;
            std::memcpy(&f, data.data(), sizeof(float));
            cnode->set_attr("scalar_f32", f);
        }
        cval->set_constant_data(std::move(data));
        cval->set_producer(cnode);
        cnode->add_output(cval);

        graph.replace_all_uses(node->output(0), cval);
        node->mark_dead();
        return cval;
    }

    NodeEvaluator eval_;
};

} // namespace daedalus::optimizer::passes
